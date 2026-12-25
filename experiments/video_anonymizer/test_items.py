"""Known-answer test: fake QR signs, cards, phone numbers and machine displays pasted into real frames of clips never used in training.
  python test_items.py <gpu> <frames>      needs private/dev2 and data/backgrounds.json"""
import collections, json, random, sys, types
import cv2, numpy as np, torch
import precise, synth


def nv(b):                                    # BGR -> NV12, full range
    h, w = b.shape[:2]; x = b.astype(np.float32); B, G, R = x[..., 0], x[..., 1], x[..., 2]; Y = .2126 * R + .7152 * G + .0722 * B
    d = lambda c: cv2.resize(c, (w // 2, h // 2), interpolation=cv2.INTER_AREA); U, V = d((B - Y) / 1.8556 + 128), d((R - Y) / 1.5748 + 128)
    return np.concatenate([Y, np.stack([U, V], -1).reshape(h // 2, w)]).round().clip(0, 255).astype(np.uint8)


def options(**k): return types.SimpleNamespace(**{**dict(stills=True, every=1, models="models", plate_model="plate_t640.onnx", text_model="text_v5m.onnx", full_range=True, mask_only=True, face_thr2=.25, phone_thr=.4, qr_thr=.4, card_thr=.4), **k})


def main():
    g, n = int(sys.argv[1]), int(sys.argv[2]); d = torch.device("cuda", g); torch.set_grad_enabled(False); e = precise.Engine(options(), 1200, 3840, d); r = random.Random(100 + g)
    bg = json.load(open("data/backgrounds.json"))["val"]; res = collections.defaultdict(list); bad = []
    for k in range(0, n, 8):
        ims, items = [], []
        for i in range(8):
            x = cv2.imread(r.choice(bg)); base = x.copy(); L = x[:, :1920]; kind = ["qr", "card", "number", "panel"][(k + i) % 4]; size = {"qr": [40, 70, 120, 220], "card": [90, 140, 220, 380], "number": [90, 150, 240, 400], "panel": [120, 200, 300, 450]}[kind][r.randrange(4)]
            y, q, c = synth.paste(L, kind, r, size); x[:, :1920] = y; ims.append(x); items.append((kind, size, q, c))
        e.review = []; m = e(torch.from_numpy(np.stack([nv(x) for x in ims])).to(d), 8)[:, 0].cpu().numpy() > 0
        for i, (kind, size, q, c) in enumerate(items):
            t = np.zeros((300, 960), np.uint8); cv2.fillPoly(t, [np.int32(np.array(z) / 4) for z in (q or [c])], 1); cov = float(m[i][t > 0].mean()) if t.any() else 1.
            rev = any(z["frame"] == i and z["view"] == 0 and z["box"][0] < max(p[0] for p in c) and z["box"][2] > min(p[0] for p in c) and z["box"][1] < max(p[1] for p in c) and z["box"][3] > min(p[1] for p in c) for z in e.review)
            res[kind, size].append((cov, rev)); wrong = cov > .03 if kind == "panel" else cov < .9
            if wrong:
                p = np.array(c); a, b = p.min(0) - 25, p.max(0) + 25; a, b = np.maximum(a, 0).astype(int), b.astype(int); v = ims[i][:, :1920].copy(); z = cv2.resize(m[i][:, :480].astype(np.uint8), (1920, 1200), interpolation=0) > 0; v[z] = (v[z] * .5 + np.array([0, 0, 128])).astype(np.uint8)
                v = v[a[1]:b[1], a[0]:min(b[0], 1920)]; s = 190 / max(v.shape[:2]); v = cv2.resize(v, None, fx=s, fy=s, interpolation=3); w = np.zeros((190, 190, 3), np.uint8); w[:v.shape[0], :v.shape[1]] = v[:190, :190]; cv2.putText(w, f"{kind}{size} {cov:.2f}{'R' if rev else ''}", (2, 186), 0, .4, (0, 255, 255), 1); bad.append(w)
    json.dump([(k, s, c, r) for (k, s), v in res.items() for c, r in v], open(f"private/items{g}.json", "w")); np.save(f"private/bad{g}.npy", np.array(bad[:24], np.uint8).reshape(-1, 190, 190, 3))


def report():
    v = [x for g in range(4) for x in json.load(open(f"private/items{g}.json"))]
    for k in ("qr", "card", "number", "panel"):
        for s in sorted({x[1] for x in v if x[0] == k}):
            z = [x for x in v if x[:2] == [k, s]]; ok = [x[2] <= .03 if k == "panel" else x[2] >= .9 for x in z]; print(f"{k:7}{s:4} px  right {sum(ok)}/{len(ok)}   wrong and not on the review list {sum(not a and not x[3] for a, x in zip(ok, z))}")
    b = np.concatenate([np.load(f"private/bad{g}.npy") for g in range(4)])[:60]; b = np.concatenate([b, np.zeros((-len(b) % 10 if len(b) else 10, 190, 190, 3), np.uint8)]); cv2.imwrite("private/bad.jpg", np.vstack([np.hstack(b[i:i + 10]) for i in range(0, len(b), 10)]), [1, 70])


if __name__ == "__main__": report() if sys.argv[1] == "report" else main()
