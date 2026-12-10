"""Retargeters: a HandTrack in, a RetargetResult out (gripper TCP poses + widths, or dexterous hand joints).

    rt = make_retargeter("aloha_gripper")          # configs/retarget/aloha_gripper.yaml
    result = rt(track)
"""

from __future__ import annotations

from rlcap import config as C
from rlcap.retarget.dex import DexRetargeter, HandModel
from rlcap.retarget.gripper import GripperRetargeter, RetargetResult

TYPES = {"gripper": GripperRetargeter, "dex": DexRetargeter}


def make_retargeter(name_or_cfg: str | dict, overrides: list[str] | dict | None = None, **kw):
    cfg = {**C.load(name_or_cfg, "retarget", overrides), **kw}   # keyword arguments replace whole values
    typ = cfg.pop("type")
    if typ not in TYPES:
        raise KeyError(f"unknown retargeter type {typ!r}; one of {sorted(TYPES)}")
    if typ == "dex" and cfg.get("urdf") and not str(cfg["urdf"]).startswith("/"):
        # relative URDF paths resolve next to the config
        try:
            base = C.find(name_or_cfg, "retarget").parent if isinstance(name_or_cfg, str) else None
            if base is not None and (base / cfg["urdf"]).exists():
                cfg["urdf"] = str(base / cfg["urdf"])
        except FileNotFoundError:
            pass
    return TYPES[typ](**cfg)


__all__ = ["DexRetargeter", "GripperRetargeter", "HandModel", "RetargetResult", "make_retargeter"]
