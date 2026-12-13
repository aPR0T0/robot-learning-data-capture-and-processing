"""Fine-tune MobileNetV4-Conv-Small (timm, ImageNet-1k pretrained) as a hand-in-frame binary classifier.

Train on the train split of every --data root (COCO-WholeBody, optionally EPIC-KITCHENS VISOR) and report on
each root's held-out val split separately. The checkpoint is the last epoch: no selection on the val sets.

    python train.py --data ~/data/hands,~/data/visor --out runs/mnv4s --epochs 12
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

MODEL = "mobilenetv4_conv_small.e2400_r224_in1k"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class HandSet(Dataset):
    def __init__(self, roots: list[Path], split: str, tf):
        self.items = []
        for root in roots:
            with open(root / f"{split}.csv") as f:
                self.items += [(root / row["path"], int(row["hand"])) for row in csv.DictReader(f)]
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def eval_tf(size):
    # Whole frame, squashed to a square: a hand at the frame edge must stay in view (no center crop).
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


def train_tf(size):
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.6, 1.7)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.3, 0.05),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(x.to(dev, non_blocking=True)).float().squeeze(1)
        probs.append(torch.sigmoid(logit).cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def metrics(p, y, thr=0.5):
    pred = p >= thr
    tp, tn = int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    fp, fn = int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    order = np.argsort(-p)
    ys = y[order]
    tpr = np.cumsum(ys) / max(ys.sum(), 1)
    fpr = np.cumsum(1 - ys) / max((1 - ys).sum(), 1)
    auc = float(np.trapezoid(np.r_[0, tpr], np.r_[0, fpr]))
    rec, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return {
        "accuracy": (tp + tn) / len(y), "balanced_accuracy": (rec + spec) / 2, "precision": prec, "recall": rec,
        "specificity": spec, "f1": 2 * prec * rec / max(prec + rec, 1e-9), "roc_auc": auc,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "n": int(len(y)), "threshold": thr,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/hands", help="comma-separated dataset roots")
    ap.add_argument("--out", default="runs/mnv4s")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    roots, dev = [Path(r).expanduser() for r in a.data.split(",")], "cuda"
    torch.backends.cudnn.benchmark = True

    tr = HandSet(roots, "train", train_tf(a.size))
    vals = {r.name: HandSet([r], "val", eval_tf(a.size)) for r in roots}
    pos = sum(y for _, y in tr.items)
    pos_weight = torch.tensor((len(tr) - pos) / max(pos, 1), device=dev)  # balance the two classes
    print(f"train {len(tr)} ({pos} hand); " + ", ".join(
        f"val/{k} {len(v)} ({sum(y for _, y in v.items)} hand)" for k, v in vals.items()), flush=True)
    tl = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=True)
    vls = {k: DataLoader(v, a.bs, num_workers=a.workers, pin_memory=True) for k, v in vals.items()}

    model = timm.create_model(MODEL, pretrained=True, num_classes=1).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)

    hist = []
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in tl:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.float().to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(x).float().squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        m = {"epoch": ep + 1, "train_loss": round(tot / len(tl), 4), "secs": round(time.time() - t0, 1)}
        for k, vl in vls.items():
            m[k] = metrics(*predict(model, vl, dev))
        hist.append(m)
        print(json.dumps({k: ({kk: round(vv, 4) for kk, vv in v.items() if kk in ("accuracy", "balanced_accuracy",
              "roc_auc")} if isinstance(v, dict) else v) for k, v in m.items()}), flush=True)
        torch.save({"model": MODEL, "size": a.size, "state_dict": model.state_dict()}, out / "model.pt")

    final = {k: v for k, v in hist[-1].items()}
    final["params_M"] = sum(t.numel() for t in model.parameters()) / 1e6
    (out / "metrics.json").write_text(json.dumps({"final": final, "history": hist}, indent=2))
    print("FINAL", json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
