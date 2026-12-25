"""Train the phone / QR / bank card detector (D-FINE-S, Apache-2.0) on COCO phones plus fake items pasted into real footage.
  torchrun --nproc_per_node 4 train_items.py --steps 6000        (data/ is made by --prepare)"""
import argparse, glob, json, os, random, time
import cv2, numpy as np, torch
W, H = 1280, 800; NAMES = ["phone", "qr", "card"]; ROOT = "data/coco"


def prepare():
    from concurrent.futures import ThreadPoolExecutor
    import urllib.request
    out = {}
    for split in ("train2017", "val2017"):
        j = json.load(open(f"{ROOT}/x/annotations/instances_{split}.json")); an = {}
        for a in j["annotations"]: an.setdefault(a["image_id"], []).append(a)
        im = {i["id"]: i for i in j["images"]}; look = {75, 84, 73, 72, 74, 76, 78}      # remote, book, laptop, tv, mouse, keyboard, microwave
        pos = [i for i, a in an.items() if any(x["category_id"] == 77 for x in a)]; neg = [i for i, a in an.items() if not any(x["category_id"] == 77 for x in a) and any(x["category_id"] in look for x in a)]
        random.Random(0).shuffle(neg)
        for i in pos + neg[:2500 if split[0] == "t" else 150]:
            ph = [x for x in an[i] if x["category_id"] == 77]
            out[i] = dict(url=im[i]["coco_url"], split=split, crowd=any(x["iscrowd"] for x in ph), boxes=[x["bbox"] for x in ph], seg=[x["segmentation"] for x in ph if not x["iscrowd"]])
    os.makedirs(f"{ROOT}/im", exist_ok=True)
    def get(i):
        p = f"{ROOT}/im/{i}.jpg"
        for _ in range(3):
            if os.path.exists(p) and os.path.getsize(p) > 1000: return True
            try: urllib.request.urlretrieve(out[i]["url"], p)
            except Exception: time.sleep(.5)
        return False
    with ThreadPoolExecutor(64) as ex: ok = list(ex.map(get, out))
    out = {i: v for (i, v), k in zip(out.items(), ok) if k and not v["crowd"]}; json.dump(out, open(f"{ROOT}/set.json", "w")); print(len(out), "images", sum(bool(v["boxes"]) for v in out.values()), "with phones")


class Data(torch.utils.data.IterableDataset):
    def __init__(self, split, seed):
        s = json.load(open(f"{ROOT}/set.json")); s = [(i, v) for i, v in s.items() if v["split"].startswith(split)]
        self.pos, self.neg = [x for x in s if x[1]["boxes"]], [x for x in s if not x[1]["boxes"]]; self.seed = seed; self.split = split
        self.bg = json.load(open("data/backgrounds.json"))[split]
        self.cut = [x for x in self.pos if any(len(g) == 1 and b[2] * b[3] > 4000 for g, b in zip(x[1]["seg"], x[1]["boxes"]) if g)]

    def cutout(self, r):                       # a phone cut out of a photo -> BGRA
        i, v = r.choice(self.cut); im = cv2.imread(f"{ROOT}/im/{i}.jpg"); k = r.choice([k for k, b in enumerate(v["boxes"]) if b[2] * b[3] > 4000 and k < len(v["seg"]) and len(v["seg"][k]) == 1])
        m = np.zeros(im.shape[:2], np.uint8); cv2.fillPoly(m, [np.int32(v["seg"][k][0]).reshape(-1, 2)], 255); x, y, w, h = map(int, v["boxes"][k]); return np.dstack([im, m])[y:y + h + 1, x:x + w + 1]

    def sample(self, r):
        import synth
        u = r.random(); boxes = []
        if u < .5:
            im = cv2.imread(r.choice(self.bg)); im = im[:, :im.shape[1] // 2] if r.random() < .5 else im[:, im.shape[1] // 2:]
            s = r.uniform(1, 1.6); h, w = im.shape[:2]; cw, ch = int(w / s), int(h / s); x, y = r.randint(0, w - cw), r.randint(0, h - ch); im = cv2.resize(im[y:y + ch, x:x + cw], (W, H), interpolation=cv2.INTER_AREA)
        else:
            i, v = r.choice(self.pos if u < .8 else self.neg); src = cv2.imread(f"{ROOT}/im/{i}.jpg"); h, w = src.shape[:2]; s = min(W / w, H / h) * r.choice([1, r.uniform(.3, 1), r.uniform(1, 1.6)])
            M = np.float32([[s, 0, 0], [0, s, 0]]); M[:, 2] = [r.uniform(*sorted((0, W - w * s))), r.uniform(*sorted((0, H - h * s)))]
            im = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_AREA if s < 1 else 1, borderValue=(r.randrange(200),) * 3)
            for x, y, bw, bh in v["boxes"]:
                b = np.array([x * s + M[0, 2], y * s + M[1, 2], (x + bw) * s + M[0, 2], (y + bh) * s + M[1, 2]]); c = np.clip(b, 0, [W, H, W, H])
                if (c[2] - c[0]) * (c[3] - c[1]) > .3 * bw * bh * s * s: boxes.append((0, c))
        for _ in range(r.choice([0, 1, 2, 3, 4])):
            k = r.choice(["qr", "qr", "card", "card", "phone", "phone", "decoy", "decoy", "decoy", "number"]); size = np.exp(r.uniform(np.log(24), np.log(420)))
            if k == "phone":
                p = self.cutout(r); s = size / max(p.shape[:2]); a = r.uniform(0, 360); d = int(size * 1.5) + 2; M = cv2.getRotationMatrix2D((p.shape[1] / 2, p.shape[0] / 2), a, s); M[:, 2] += [d / 2 - p.shape[1] / 2, d / 2 - p.shape[0] / 2]
                q = cv2.warpAffine(p, M, (d, d), flags=cv2.INTER_AREA).astype(np.float32); ys, xs = np.nonzero(q[..., 3] > 100)
                if len(xs) < 40 or d >= min(W, H): continue
                x, y = r.randint(0, W - d), r.randint(0, H - d); al = cv2.GaussianBlur(q[..., 3:], (3, 3), 0)[..., None] / 255; im[y:y + d, x:x + d] = (im[y:y + d, x:x + d] * (1 - al) + q[..., :3] * r.uniform(.3, 1.1) * al).clip(0, 255)
                b = np.array([x + xs.min(), y + ys.min(), x + xs.max(), y + ys.max()], float); c = 0
            else:
                im, quads, item = synth.paste(im, k, r, size); c = {"qr": 1, "card": 2}.get(k)
                pts = np.array(quads[0] if k == "qr" else item); b = np.r_[pts.min(0), pts.max(0)].clip(0, [W, H, W, H])
            boxes = [(q, z) for q, z in boxes if (max(0, min(z[2], b[2]) - max(z[0], b[0])) * max(0, min(z[3], b[3]) - max(z[1], b[1]))) < .6 * (z[2] - z[0]) * (z[3] - z[1])]      # hidden behind the new item
            if c is not None and min(b[2] - b[0], b[3] - b[1]) > 5: boxes.append((c, b))
        # hands, tools and cloth cover things: draw a few skin/cloth coloured strokes over some items
        for c, b in boxes:
            if r.random() < .3:
                t = int(min(b[2] - b[0], b[3] - b[1]) * r.uniform(.15, .4)) + 1; e = [(int(r.uniform(b[0], b[2])), int(b[1] if r.random() < .5 else b[3])) for _ in range(1)][0]; cv2.line(im, e, (int(r.uniform(b[0], b[2])), int(r.uniform(b[1], b[3]))), r.choice([(60, 90, 140), (90, 130, 190), (30, 45, 70), (120, 120, 120)]), t, cv2.LINE_AA)
        if r.random() < .5: im = im[:, ::-1].copy(); boxes = [(c, np.array([W - b[2], b[1], W - b[0], b[3]])) for c, b in boxes]
        if r.random() < .5: im = im[::-1].copy(); boxes = [(c, np.array([b[0], H - b[3], b[2], H - b[1]])) for c, b in boxes]
        x = im.astype(np.float32) / 255; x = x ** r.uniform(.6, 1.6) * r.choice([1, 1, r.uniform(.25, 1), r.uniform(1, 1.6)])
        if r.random() < .25: k = r.choice([3, 5, 7, 11]); K = np.zeros((k, k), np.float32); K[k // 2] = 1 / k; K = cv2.warpAffine(K, cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), r.uniform(0, 180), 1), (k, k)); x = cv2.filter2D(x, -1, K / max(K.sum(), 1e-3))
        x = x + np.random.default_rng(r.randrange(10**9)).normal(0, r.choice([0, .01, .03]), x.shape).astype(np.float32); x = x.clip(0, 1)
        t = torch.tensor([[(b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H] for _, b in boxes], dtype=torch.float32).view(-1, 4)
        return torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1), dict(class_labels=torch.tensor([c for c, _ in boxes], dtype=torch.long), boxes=t.clamp(0, 1))

    def __iter__(self):
        cv2.setNumThreads(0); w = torch.utils.data.get_worker_info(); r = random.Random(self.seed * 1000 + (w.id if w else 0))
        while True:
            try: yield self.sample(r)
            except (cv2.error, ValueError, IndexError): continue


def collate(b): return torch.stack([x for x, _ in b]), [t for _, t in b]


def main():
    p = argparse.ArgumentParser(); p.add_argument("--prepare", action="store_true"); p.add_argument("--steps", type=int, default=6000); p.add_argument("--bs", type=int, default=8); p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--base", default="ustc-community/dfine-small-obj365"); p.add_argument("--out", default="models/items"); a = p.parse_args()
    if a.prepare: return prepare()
    from transformers import AutoModelForObjectDetection
    torch.distributed.init_process_group("nccl"); g = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(g); torch.manual_seed(g)
    m = AutoModelForObjectDetection.from_pretrained(a.base, num_labels=3, id2label=dict(enumerate(NAMES)), label2id={n: i for i, n in enumerate(NAMES)}, ignore_mismatched_sizes=True, anchor_image_size=None).cuda()
    bb = [q for n, q in m.named_parameters() if "backbone" in n and q.requires_grad]; rest = [q for n, q in m.named_parameters() if "backbone" not in n and q.requires_grad]
    opt = torch.optim.AdamW([dict(params=bb, lr=a.lr / 4), dict(params=rest, lr=a.lr)], weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr / 4, a.lr], total_steps=a.steps, pct_start=.05)
    ema = torch.optim.swa_utils.AveragedModel(m, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.9995), use_buffers=True); d = torch.nn.parallel.DistributedDataParallel(m, [g], find_unused_parameters=True); d.train()
    dl = iter(torch.utils.data.DataLoader(Data("train", 7 + g), a.bs, num_workers=20, collate_fn=collate, pin_memory=True, prefetch_factor=4)); t0 = time.time(); L = 0
    for s in range(1, a.steps + 1):
        x, t = next(dl); t = [{k: v.cuda(non_blocking=True) for k, v in y.items()} for y in t]
        with torch.autocast("cuda", dtype=torch.bfloat16): loss = d(pixel_values=x.cuda(non_blocking=True), labels=t).loss
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(d.parameters(), .1); opt.step(); sch.step(); ema.update_parameters(m); L += loss.detach()
        if s % 100 == 0 and g == 0: print(s, f"loss {float(L) / 100:.3f} {s * a.bs * 4 / (time.time() - t0):.0f} img/s", flush=True); L = 0
        if (s % 1000 == 0 or s == a.steps) and g == 0: ema.module.save_pretrained(a.out); print("saved", s, flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__": main()
