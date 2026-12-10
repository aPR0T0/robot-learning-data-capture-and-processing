"""rlcap command line. Every config value can be overridden with trailing ``key=value`` pairs.

    rlcap collect  --config aloha --episodes 50 --seconds 20 --out data/cups --task "put the cup on the plate"
    rlcap track    pick.mp4 --tracker comic46 --out runs/pick/track.npz
    rlcap retarget runs/pick/track.npz --robot dex5 --out runs/pick/retarget.npz
    rlcap demo     pick.mp4 --tracker nanobanana3 --robot aloha_gripper --out runs/pick   [--task ...]
    rlcap aloha2vlab data/cups/episode_0.hdf5 --out runs/cups0
    rlcap lerobot  data/cups --repo-id me/cups --root datasets/cups
    rlcap list
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _split_overrides(rest: list[str]) -> list[str]:
    bad = [r for r in rest if "=" not in r]
    if bad:
        raise SystemExit(f"unexpected arguments {bad} (overrides are key=value)")
    return rest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rlcap", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="record ALOHA-style teleop episodes")
    c.add_argument("--config", default="aloha")
    c.add_argument("--episodes", type=int, default=1)
    c.add_argument("--seconds", type=float, default=20.0)
    c.add_argument("--out", default="data/aloha")
    c.add_argument("--task", default="")
    c.add_argument("--reset-s", type=float, default=0.0, help="pause between episodes")

    t = sub.add_parser("track", help="video -> hand tracks (track.npz)")
    t.add_argument("video")
    t.add_argument("--tracker", default="nanobanana3")
    t.add_argument("--out", required=True)
    t.add_argument("--fps", type=float)

    r = sub.add_parser("retarget", help="hand tracks -> robot actions (retarget.npz)")
    r.add_argument("track")
    r.add_argument("--robot", default="aloha_gripper")
    r.add_argument("--out", required=True)

    d = sub.add_parser("demo", help="human video -> robot-learning demo (rig.yaml + bundle/)")
    d.add_argument("video")
    d.add_argument("--tracker", default="nanobanana3")
    d.add_argument("--robot", default="aloha_gripper")
    d.add_argument("--out", required=True)
    d.add_argument("--task", default="")
    d.add_argument("--fps", type=float)
    d.add_argument("--max-frames", type=int)

    a = sub.add_parser("aloha2vlab", help="ALOHA episode -> robot-learning rig (vlab does the FK)")
    a.add_argument("episode")
    a.add_argument("--out", required=True)
    a.add_argument("--task")

    lr = sub.add_parser("lerobot", help="ALOHA episodes -> LeRobot dataset")
    lr.add_argument("folder")
    lr.add_argument("--repo-id", required=True)
    lr.add_argument("--root", required=True)
    lr.add_argument("--task")
    lr.add_argument("--push", action="store_true")

    sub.add_parser("list", help="list configs and trackers")

    args, rest = p.parse_known_args(argv)
    ov = _split_overrides(rest)

    if args.cmd == "collect":
        from rlcap.collect import FlashRecorder

        rec = FlashRecorder.from_config(args.config, ov)
        try:
            paths = rec.record_session(args.episodes, args.seconds, args.out, args.task, args.reset_s,
                                       on_episode=lambda i, s: print(f"episode {i}: {json.dumps(s)}", flush=True))
        finally:
            rec.close()
        print("\n".join(map(str, paths)))
    elif args.cmd == "track":
        from rlcap.tracking import make_tracker

        tr = make_tracker(args.tracker, ov).track(args.video, args.fps)
        print(tr.save(args.out), f"{tr.T} frames, hands {tr.hands}, source {tr.source}")
    elif args.cmd == "retarget":
        from rlcap.api import save_retarget
        from rlcap.retarget import make_retargeter
        from rlcap.tracking import HandTrack

        res = make_retargeter(args.robot, ov)(HandTrack.load(args.track))
        print(save_retarget(res, args.out))
    elif args.cmd == "demo":
        from rlcap.api import human_video_to_demo

        tov = [o.split(".", 1)[1] for o in ov if o.startswith("tracker.")]
        rov = [o.split(".", 1)[1] for o in ov if o.startswith("robot.")]
        out = human_video_to_demo(args.video, args.out, args.tracker, args.robot, args.task, tov, rov, args.fps,
                                  max_frames=args.max_frames)
        print((out / "summary.json").read_text())
        if (out / "rig.yaml").exists():
            print(f"robot-learning: vlab run demo_real2sim demo.impl=data/generic_demo demo.spec={(out / 'rig.yaml').resolve()}")
    elif args.cmd == "aloha2vlab":
        from rlcap.api import aloha_episode_to_demo

        out = aloha_episode_to_demo(args.episode, args.out, task=args.task)
        print(f"robot-learning: vlab run demo_real2sim demo.impl=data/generic_demo demo.spec={(out / 'rig.yaml').resolve()}")
    elif args.cmd == "lerobot":
        from rlcap.export.lerobot import episodes_to_lerobot

        eps = sorted(Path(args.folder).glob("episode_*.hdf5"), key=lambda q: int(q.stem.split("_")[1]))
        print(episodes_to_lerobot(eps, args.repo_id, args.root, args.task, push=args.push))
    elif args.cmd == "list":
        from rlcap import config as C
        from rlcap.tracking import available

        for d in C.CONFIG_DIRS:
            if d.exists():
                for f in sorted(d.rglob("*.yaml")):
                    print(f.relative_to(d).with_suffix(""))
        print("tracker types:", ", ".join(available()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
