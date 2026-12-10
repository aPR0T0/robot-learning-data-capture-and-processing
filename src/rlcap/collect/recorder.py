"""Flash recorder: ALOHA-style bimanual leader -> follower teleop, recorded at a fixed rate.

What makes it fast:
  * cameras run on their own threads; the control loop takes the newest frame and never waits on USB
  * one deadline-scheduled loop (sleep, then spin the last ``spin_s``) holds 50 Hz with sub-ms jitter
  * buffers are preallocated; JPEG encoding + HDF5 writing happen on a background thread, so the next episode
    starts the moment the last one ends (``record_session``) instead of after a multi-second save
  * timing stats (achieved Hz, jitter, overruns, camera frame age) are saved with every episode

    rec = FlashRecorder.from_config("aloha")          # configs/collect/aloha.yaml
    rec.record_session(n=50, seconds=20, out="data/cups", task="put the cup on the plate")
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from rlcap import config as C
from rlcap.collect.episode import write_episode
from rlcap.collect.hardware import make_arm, make_camera


class FlashRecorder:
    def __init__(self, arms: dict, cameras: dict, fps: float = 50.0, image_size: list | None = None,
                 compress: bool = True, jpeg_quality: int = 90, spin_s: float = 0.0015,
                 gripper_map: dict | None = None, **_):
        self.arm_names = list(arms)
        self.leaders = {a: make_arm(s["leader"], "leader") for a, s in arms.items()}
        self.followers = {a: make_arm(s["follower"], "follower") for a, s in arms.items()}
        self.cameras = {c: make_camera(c, s) for c, s in cameras.items()}
        self.fps, self.dt = float(fps), 1.0 / float(fps)
        self.image_size = tuple(image_size) if image_size else None   # (W, H) to resize to, or native
        self.compress, self.jpeg_quality, self.spin_s = compress, jpeg_quality, spin_s
        # leader gripper [0, 1] -> follower gripper [lo, hi] (ALOHA: the follower opens wider than the leader)
        self.gripper_map = {a: (gripper_map or {}).get(a, [0.0, 1.0]) for a in self.arm_names}
        self._writers: list[threading.Thread] = []

    @classmethod
    def from_config(cls, name: str | dict = "aloha", overrides: list[str] | dict | None = None) -> FlashRecorder:
        return cls(**C.load(name, "collect", overrides))

    # ---------------------------------------------------------------------------------------- loop
    def command(self) -> tuple[np.ndarray, np.ndarray]:
        """Read leaders, command followers. Returns (action 7*A, follower qpos 7*A)."""
        act, qpos = [], []
        for a in self.arm_names:
            q = self.leaders[a].read()
            cmd = q.copy()
            lo, hi = self.gripper_map[a]
            cmd[6] = lo + q[6] * (hi - lo)
            self.followers[a].write(cmd)
            act.append(cmd)
            qpos.append(self.followers[a].read())
        return np.concatenate(act), np.concatenate(qpos)

    def _frame(self, cam) -> np.ndarray:
        return self._resize(cam.latest()[0])

    def _resize(self, f: np.ndarray) -> np.ndarray:
        if self.image_size and (f.shape[1], f.shape[0]) != self.image_size:
            from PIL import Image

            f = np.asarray(Image.fromarray(f).resize(self.image_size))
        return f

    def record(self, seconds: float, stop: threading.Event | None = None) -> dict:
        """Record one episode in memory (blocking for ``seconds``)."""
        T = int(round(seconds * self.fps))
        D = 7 * len(self.arm_names)
        qpos, qvel, eff, act = (np.zeros((T, D), np.float32) for _ in range(4))
        stamps = np.zeros(T)
        f0 = {c: self._frame(cam) for c, cam in self.cameras.items()}
        imgs = {c: np.zeros((T,) + f0[c].shape, np.uint8) for c in self.cameras}
        age = np.zeros((T, max(len(self.cameras), 1)))
        overruns = 0
        t_start = time.perf_counter()
        n = T
        for k in range(T):
            if stop is not None and stop.is_set():
                n = k
                break
            deadline = t_start + k * self.dt
            now = time.perf_counter()
            if deadline - now > self.spin_s:
                time.sleep(deadline - now - self.spin_s)
            while time.perf_counter() < deadline:
                pass
            t = time.perf_counter()
            if t - deadline > 0.5 * self.dt:
                overruns += 1
            a, q = self.command()
            act[k], qpos[k] = a, q
            eff[k] = np.concatenate([self.followers[x].effort() for x in self.arm_names])
            for ci, (c, cam) in enumerate(self.cameras.items()):
                f, ts = cam.latest()
                imgs[c][k] = self._resize(f)
                age[k, ci] = t - ts
            stamps[k] = t - t_start
        qpos, act, eff, stamps = qpos[:n], act[:n], eff[:n], stamps[:n]
        qvel = np.gradient(qpos, stamps, axis=0).astype(np.float32) if n > 1 else np.zeros_like(qpos)
        dts = np.diff(stamps)
        stats = {"frames": int(n), "target_hz": self.fps,
                 "achieved_hz": float(1 / dts.mean()) if n > 1 else 0.0,
                 "jitter_ms_p99": float(np.percentile(np.abs(dts - self.dt), 99) * 1e3) if n > 1 else 0.0,
                 "overruns": int(overruns), "camera_age_ms_mean": float(age[:n].mean() * 1e3) if n else 0.0}
        return {"qpos": qpos, "qvel": qvel, "effort": eff, "action": act, "timestamps": stamps,
                "images": {c: v[:n] for c, v in imgs.items()}, "arm_names": self.arm_names, "stats": stats}

    # ---------------------------------------------------------------------------------------- saving
    def save_async(self, data: dict, path: Path, task: str) -> threading.Thread:
        def run():
            p = write_episode(path, data, self.fps, task, self.compress, self.jpeg_quality)
            p.with_suffix(".json").write_text(json.dumps({"task": task, **data["stats"]}, indent=1))

        th = threading.Thread(target=run, daemon=False)
        th.start()
        self._writers.append(th)
        return th

    def record_session(self, n: int, seconds: float, out: str | Path, task: str = "", reset_s: float = 0.0,
                       start_index: int | None = None, on_episode=None) -> list[Path]:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        i0 = start_index if start_index is not None else len(list(out.glob("episode_*.hdf5"))) + \
            len(list(out.glob("episode_*.npz")))
        paths = []
        for i in range(i0, i0 + n):
            data = self.record(seconds)
            p = out / f"episode_{i}.hdf5"
            self.save_async(data, p, task)
            paths.append(p)
            if on_episode:
                on_episode(i, data["stats"])
            if reset_s:
                time.sleep(reset_s)
        self.wait()
        return [p if p.exists() else p.with_suffix(".npz") for p in paths]

    def wait(self) -> None:
        for th in self._writers:
            th.join()
        self._writers.clear()

    def close(self) -> None:
        self.wait()
        for d in (self.leaders, self.followers, self.cameras):
            for x in d.values():
                x.close()
