"""Human hand -> dexterous robot hand joints by vector retargeting.

For each frame we solve

    min_q  sum_k  w_k || s * v_k^human - v_k^robot(q) ||^2  +  lambda || q - q_prev ||^2      s.t. q in limits

where each v_k is a vector between two hand keypoints (wrist -> fingertips, thumb tip -> fingertips, wrist ->
middle joints), the human ones expressed in the human palm frame and the robot ones in the robot hand's base
frame (aligned to the same convention by ``base``). Same formulation as dex-retargeting / AnyTeleop (Qin et al.,
RSS 2023); thumb-to-finger vectors get extra weight when they are short so pinches close.

The robot hand is a kinematic tree: from a URDF (``urdf:`` + ``keypoints:``) or written in YAML (``joints:``):

    joints:
      - {name: index_mcp, parent: base, xyz: [0.025, 0.09, 0], rpy: [0, 0, 0], axis: [-1, 0, 0], limit: [0, 1.6]}
      - {name: index_dip, parent: index_pip, xyz: [0, 0.025, 0], axis: [-1, 0, 0], mimic: {joint: index_pip, multiplier: 0.8}}
    keypoints:                                     # MANO keypoint name -> the joint frame it rides on + offset
      index_tip: {joint: index_dip, xyz: [0, 0.022, 0]}

``rpy`` is URDF's fixed-axis roll-pitch-yaw (R = Rz(yaw) Ry(pitch) Rx(roll)).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from rlcap.hand import model as H
from rlcap.retarget.common import apply, mat_to_pose, smooth, transform_from_cfg
from rlcap.retarget.gripper import RetargetResult, world_transform
from rlcap.tracking.schema import HandTrack

DEFAULT_VECTORS = (
    [("wrist", f"{f}_tip", 1.0) for f in ("thumb", "index", "middle", "ring", "pinky")]
    + [("thumb_tip", f"{f}_tip", 1.0) for f in ("index", "middle", "ring", "pinky")]
    + [("wrist", f"{f}_pip", 0.5) for f in ("index", "middle", "ring", "pinky")]
    + [("wrist", "thumb_ip", 0.5)]
)


def _rpy(rpy) -> np.ndarray:
    return Rot.from_euler("xyz", rpy).as_matrix()          # extrinsic xyz == URDF Rz Ry Rx


def _axis_angle(axis: np.ndarray, q: float) -> np.ndarray:
    return Rot.from_rotvec(axis * q).as_matrix()


class HandModel:
    """A kinematic tree of revolute (and fixed) joints with keypoints attached to joint frames."""

    def __init__(self, joints: list[dict], keypoints: dict[str, dict], base: dict | None = None):
        self.joints = []
        for j in joints:
            ax = np.asarray(j.get("axis", [0, 0, 1]), float)
            self.joints.append({
                "name": j["name"], "parent": j.get("parent", "base"),
                "T0": _T(_rpy(j.get("rpy", [0, 0, 0])), j.get("xyz", [0, 0, 0])),
                "axis": ax / max(np.linalg.norm(ax), 1e-12), "type": j.get("type", "revolute"),
                "limit": j.get("limit", [-np.pi, np.pi]), "mimic": j.get("mimic"),
            })
        names = [j["name"] for j in self.joints]
        order, placed = [], {"base"}
        pending = list(self.joints)
        while pending:                                     # topological order
            nxt = [j for j in pending if j["parent"] in placed]
            if not nxt:
                raise ValueError(f"joints with unknown parents: {[(j['name'], j['parent']) for j in pending]}")
            for j in nxt:
                order.append(j)
                placed.add(j["name"])
                pending.remove(j)
        self.joints = order
        self.active = [j["name"] for j in self.joints if j["type"] != "fixed" and not j["mimic"]]
        self.lo = np.array([self._j(n)["limit"][0] for n in self.active], float)
        self.hi = np.array([self._j(n)["limit"][1] for n in self.active], float)
        self.keypoints = {k: (v["joint"], np.asarray(v.get("xyz", [0, 0, 0]), float)) for k, v in keypoints.items()}
        for k, (jn, _) in self.keypoints.items():
            if jn != "base" and jn not in names:
                raise ValueError(f"keypoint {k} rides on unknown joint {jn}")
        self.T_base = transform_from_cfg(base)              # robot base -> palm convention

    def _j(self, name):
        return next(j for j in self.joints if j["name"] == name)

    def joint_values(self, q: np.ndarray) -> dict[str, float]:
        v = dict(zip(self.active, q))
        for j in self.joints:
            if j["mimic"]:
                m = j["mimic"]
                v[j["name"]] = m.get("multiplier", 1.0) * v[m["joint"]] + m.get("offset", 0.0)
            elif j["type"] == "fixed":
                v[j["name"]] = 0.0
        return v

    def frames(self, q: np.ndarray) -> dict[str, np.ndarray]:
        v = self.joint_values(q)
        F = {"base": self.T_base.copy()}
        for j in self.joints:
            R = _axis_angle(j["axis"], v[j["name"]]) if j["type"] != "fixed" else np.eye(3)
            F[j["name"]] = F[j["parent"]] @ j["T0"] @ _T(R, [0, 0, 0])
        return F

    def fk(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """MANO keypoint name -> position in the palm convention frame."""
        F = self.frames(q)
        out = {"wrist": self.T_base[:3, 3].copy()}
        for k, (jn, off) in self.keypoints.items():
            out[k] = F[jn][:3, :3] @ off + F[jn][:3, 3]
        return out

    @classmethod
    def from_urdf(cls, path: str | Path, keypoints: dict, base: dict | None = None, root: str | None = None):
        """Revolute / continuous / fixed / prismatic-free URDF -> HandModel (links become joint frames)."""
        tree = ET.parse(path).getroot()
        child_of = {}
        joints = []
        for j in tree.findall("joint"):
            typ = j.get("type")
            parent, child = j.find("parent").get("link"), j.find("child").get("link")
            o = j.find("origin")
            xyz = [float(x) for x in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(x) for x in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            ax = j.find("axis")
            axis = [float(x) for x in ax.get("xyz").split()] if ax is not None else [1, 0, 0]
            lim = j.find("limit")
            limit = [float(lim.get("lower", -np.pi)), float(lim.get("upper", np.pi))] if lim is not None and \
                typ == "revolute" else [-np.pi, np.pi]
            mim = j.find("mimic")
            joints.append({"name": child, "parent_link": parent, "xyz": xyz, "rpy": rpy, "axis": axis,
                           "limit": limit, "type": "fixed" if typ == "fixed" else "revolute",
                           "_joint": j.get("name"), "_mimic": mim})
            child_of[child] = parent
        roots = {j["parent_link"] for j in joints} - set(child_of)
        root = root or next(iter(roots))
        by_joint = {j["_joint"]: j["name"] for j in joints}
        for j in joints:
            j["parent"] = "base" if j["parent_link"] == root else j["parent_link"]
            if j["_mimic"] is not None:
                m = j["_mimic"]
                j["mimic"] = {"joint": by_joint[m.get("joint")], "multiplier": float(m.get("multiplier", 1)),
                              "offset": float(m.get("offset", 0))}
        kp = {k: {"joint": ("base" if v["link"] == root else v["link"]), "xyz": v.get("xyz", [0, 0, 0])}
              for k, v in keypoints.items()}
        return cls(joints, kp, base)


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


class DexRetargeter:
    def __init__(self, name: str = "dex_hand", hands: dict | None = None, joints: list | None = None,
                 keypoints: dict | None = None, urdf: str | None = None, base: dict | None = None,
                 vectors: list | None = None, scale: float = 1.0, reg: float = 1e-5, pinch_boost: float = 4.0,
                 pinch_dist_m: float = 0.03, frame: dict | None = None, smoothing: dict | None = None,
                 min_conf: float = 0.3, q_init: list | None = None, **_):
        self.name = name
        self.hands = hands or {"main": "right"}
        if urdf:
            self.model = HandModel.from_urdf(urdf, keypoints or {}, base)
        else:
            self.model = HandModel(joints or [], keypoints or {}, base)
        vecs = vectors or DEFAULT_VECTORS
        idx = {n: i for i, n in enumerate(H.NAMES)}
        have = set(self.model.keypoints) | {"wrist"}
        self.vectors = [(a, b, float(w)) for a, b, w in (v if len(v) == 3 else (*v, 1.0) for v in vecs)
                        if a in have and b in have]
        if not self.vectors:
            raise ValueError("no retargeting vector has both ends on the robot hand: add keypoints")
        self.vi = [(idx[a], idx[b]) for a, b, _ in self.vectors]
        self.scale, self.reg, self.pinch_boost, self.pinch_dist = scale, reg, pinch_boost, pinch_dist_m
        self.frame, self.min_conf = frame or {}, min_conf
        self.smoothing = {"enabled": True, "min_cutoff": 2.0, "beta": 0.5, **(smoothing or {})}
        q0 = np.asarray(q_init, float) if q_init is not None else np.zeros(len(self.model.active))
        self.q0 = np.clip(q0, self.model.lo, self.model.hi)

    def robot_vectors(self, q: np.ndarray) -> np.ndarray:
        p = self.model.fk(q)
        return np.stack([p[b] - p[a] for a, b, _ in self.vectors])

    def solve(self, kp_palm: np.ndarray, q_prev: np.ndarray) -> tuple[np.ndarray, float]:
        """One frame: human keypoints in the palm frame (21, 3) -> joint values, RMS vector error (m)."""
        target = np.stack([kp_palm[b] - kp_palm[a] for a, b in self.vi]) * self.scale
        w = np.array([wt for _, _, wt in self.vectors])
        for k, (a, b, _) in enumerate(self.vectors):
            if a == "thumb_tip" and np.linalg.norm(target[k]) < self.pinch_dist:
                w[k] *= self.pinch_boost
        sw = np.sqrt(w)[:, None]
        sr = np.sqrt(self.reg)

        def res(q):
            return np.concatenate([(sw * (self.robot_vectors(q) - target)).ravel(), sr * (q - q_prev)])

        # start strictly inside the box: TRF stalls (gtol at step 0) when started exactly on a bound
        eps = 1e-4 * (self.model.hi - self.model.lo)
        x0 = np.clip(q_prev, self.model.lo + eps, self.model.hi - eps)
        sol = least_squares(res, x0, bounds=(self.model.lo, self.model.hi),
                            method="trf", x_scale="jac", max_nfev=200, xtol=1e-6, ftol=1e-8)
        err = np.sqrt(np.mean(np.sum((self.robot_vectors(sol.x) - target) ** 2, -1)))
        return sol.x, float(err)

    def __call__(self, track: HandTrack) -> RetargetResult:
        Tw = world_transform(track, self.frame)
        res = RetargetResult(track.fps, self.name, meta={"T_world_src": Tw.tolist(), "source": track.source,
                                                         "vectors": [v[:2] for v in self.vectors]})
        for g, side in self.hands.items():
            kp_w = apply(Tw, track.hand(side))
            valid = track.visible(side, self.min_conf)
            P = H.palm_frame(np.nan_to_num(kp_w), side)
            q_prev = self.q0.copy()
            Q = np.zeros((track.T, len(self.model.active)))
            err = np.full(track.T, np.nan)
            for t in range(track.T):
                if valid[t]:
                    Pinv = np.linalg.inv(P[t])
                    kp = apply(Pinv, kp_w[t])
                    if side == "left":          # mirror into the right-hand convention of the robot model
                        kp[:, 0] *= -1
                    q_prev, err[t] = self.solve(kp, q_prev)
                Q[t] = q_prev
            if self.smoothing["enabled"]:
                Q = np.clip(smooth(Q, track.fps, self.smoothing["min_cutoff"], self.smoothing["beta"]),
                            self.model.lo, self.model.hi)
            wrist = P.copy()
            res.joints[g] = {"q": Q, "names": list(self.model.active), "valid": valid, "error_m": err,
                             "wrist_pose": mat_to_pose(wrist), "side": side}
        return res
