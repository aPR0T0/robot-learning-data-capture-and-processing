"""YAML configs with ``_base_`` inheritance and ``a.b.c=value`` command-line overrides.

A config is referenced by a path (``configs/tracking/nanobanana3.yaml``) or a short name inside a group
(``tracking/nanobanana3`` or just ``nanobanana3`` when the group is known). Values given on the command line are
parsed as YAML, so ``fps=50``, ``hands=[left,right]`` and ``api.key=null`` all do what they look like.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

_PKG = Path(__file__).resolve().parent
CONFIG_DIRS = [_PKG.parents[1] / "configs", _PKG / "_configs"]


def find(name: str | Path, group: str | None = None) -> Path:
    """Resolve a config name or path to a file."""
    p = Path(name)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    stem = str(name).removesuffix(".yaml")
    cands = [stem] if "/" in stem or group is None else [f"{group}/{stem}", stem]
    for d in CONFIG_DIRS:
        for c in cands:
            f = d / f"{c}.yaml"
            if f.exists():
                return f
    avail = sorted(str(f.relative_to(d).with_suffix("")) for d in CONFIG_DIRS if d.exists()
                   for f in d.rglob("*.yaml") if group is None or f.parent.name == group)
    raise FileNotFoundError(f"no config {name!r} (group {group!r}); available: {avail}")


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load(name: str | Path | dict, group: str | None = None, overrides: list[str] | dict | None = None) -> dict:
    """Load a config (a name, a path or an already-built dict), resolve ``_base_`` and apply overrides."""
    if isinstance(name, dict):
        cfg = copy.deepcopy(name)
        base_dir = None
    else:
        f = find(name, group)
        cfg = yaml.safe_load(f.read_text()) or {}
        base_dir = f.parent
    base = cfg.pop("_base_", None)
    if base is not None:
        bp = (base_dir / base) if base_dir is not None and (base_dir / base).exists() else base
        cfg = merge(load(bp, group), cfg)
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return cfg


def apply_overrides(cfg: dict, overrides: list[str] | dict) -> dict:
    cfg = copy.deepcopy(cfg)
    items = overrides.items() if isinstance(overrides, dict) else (_split(o) for o in overrides)
    for key, val in items:
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = val
    return cfg


def _split(o: str) -> tuple[str, Any]:
    if "=" not in o:
        raise ValueError(f"override {o!r} is not key=value")
    k, v = o.split("=", 1)
    return k.strip(), yaml.safe_load(v)
