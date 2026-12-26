"""Tight anonymization for training data: only faces, plates, phone numbers, phones, QR codes and bank cards are hidden,
each inside its own contour, and hands are cut out of every blurred area.

Per detection frame (every N-th): two person models (faces, hands; upright, upside down, zoomed tiles), an item model (phone, QR, card),
plates, and text that is read so that only phone and card numbers are hidden. Objects are linked into tracks and interpolated, so
the blur follows them and short detection gaps are filled. Wherever an area comes near a hand, that frame is looked at again up close
and the hand is segmented. Everything uncertain is written to a review list: a clip with entries is not released unseen.
"""
import re, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import detectors as D

FACE, PHONE, QR, CARD, NUMBER, PLATE = range(6); NAMES = ["face", "phone", "qr", "card", "number", "plate"]
DIG = re.compile(r"\d"); OCR_DIGITS = str.maketrans("OoQDIl|SBZ", "0000111582")


def private_number(s):
    """'hide' for phone and card numbers, 'review' for something that may be part of one, None for everything else (CNC values, sizes...)."""
    t = s.strip(); core = re.sub(r"[\s\-().]+", "", t)
    if re.search(r"\d", core): core = "".join(c if c.isdigit() or c == "+" else c.translate(OCR_DIGITS) if core[max(0, i - 1):i + 2].translate(OCR_DIGITS).isdigit() else c for i, c in enumerate(core))
    runs = re.findall(r"\+?\d+", core); n = max((len(r.strip("+")) for r in runs if len(set(r) - {"+"}) > 2), default=0)      # 11111111 and 00000 are slots, zips and idle displays
    measure = re.search(r"\d[.,]\d", t) and not re.search(r"\d{3}\.\d{3}\.\d{4}", t)      # 123.456 is a reading, not a phone number
    if measure and n < 13: return None
    if n >= 10: return "hide"
    if re.search(r"(mob|ph|tel|call|whatsapp|contact|cell)\W*\+?\d{5,}", t.lower().replace(" ", "")) or re.fullmatch(r"\+\d{7,9}", core): return "hide"
    return "review" if n in (8, 9) else None


READING = re.compile(r"[+\-]?\d+[.,]\d+|^\W*[XYZABCUVWSFTN]\s*[:=]?\s*[+\-]?\d{1,6}\b|\d\s*(mm|cm|kg|g|rpm|hz|bar|psi|v|a|%|°c?)\b", re.I)


def reading(s):
    """Coordinates, feeds, weights, temperatures...: what a machine display shows and a robot can learn from."""
    return private_number(s) is None and bool(READING.search(s.strip()))


def small_number(s):
    if re.match(r"\W*[XYZ]?\s*[+\-]\s*0", s) or re.search(r"[^\W\dOoQDIl|SBZ_]", s): return False      # a signed coordinate, or real letters in between
    t = re.sub(r"[\s\-()+]+", "", s); return 8 <= len(t) <= 14 and not re.search(r"\d[.,]\d", t) and len({c for c in t if c.isdigit()}) > 2 and sum(c.isdigit() for c in t) >= max(6, .75 * len(t))


class Whole:                                   # DEIMv2 whole-body detector: rows of class, x1, y1, x2, y2, score
    def __init__(self, path, dev, face, hand, bgr):
        self.net = D.TRT(path, dev, hw=(640, 640), raw="fp16"); self.net.MAXB = 24; self.c = {face: 0, hand: 1, 17: 2, 18: 2, 19: 2, 20: 2, 7: 3}; self.bgr = bgr      # -> 0 face, 1 hand, 2 eye/nose/mouth/ear, 3 head
        self.map = torch.full((64,), -1, device=dev, dtype=torch.long)
        for k, v in self.c.items(): self.map[k] = v

    def __call__(self, x, thr):                # x (B,3,640,640) rgb 0..1 -> (M,7): image, class, x1, y1, x2, y2, score
        y = self.net(x.flip(1) if self.bgr else x)[0].float(); c = self.map[y[..., 0].long().clamp(0, 63)]
        f, i = ((c >= 0) & (y[..., 5] > thr)).nonzero(as_tuple=True); q = y[f, i]
        return torch.cat([f[:, None].float(), c[f, i][:, None].float(), q[:, 1:6]], 1)


class Items:                                   # our D-FINE-S: phone, QR code, bank card
    SIZE = (800, 1280)
    def __init__(self, path, dev):
        from transformers import AutoModelForObjectDetection
        self.m = AutoModelForObjectDetection.from_pretrained(path).to(dev).eval()

    def __call__(self, x, thr):                # -> (M,7): image, 0..2, box, score
        out = []
        for k, p in enumerate(x.split(12)):
            with torch.autocast("cuda", dtype=torch.bfloat16): o = self.m(pixel_values=p.float())
            s = o.logits.float().sigmoid(); f, i, c = (s > thr).nonzero(as_tuple=True); b = o.pred_boxes.float()[f, i]
            out.append(torch.cat([f[:, None].float() + 12 * k, c[:, None].float(), b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2, s[f, i, c][:, None]], 1))
        return torch.cat(out)


class Second:
    """Second opinion on phones and cards: OWLv2 (Apache-2.0) scores every spot against words, so a real card or a close-up phone counts even
    where it looks unlike the training pictures, and a laptop or monitor is told apart from a phone."""
    WORDS = ["a smartphone", "a bank card", "a QR code", "a laptop", "a computer monitor", "a sheet of paper", "a hand", "a watch", "a wallet", "a machine control panel"]
    def __init__(self, dev, size=960):
        from transformers import AutoTokenizer, Owlv2ForObjectDetection
        n = "google/owlv2-base-patch16-ensemble"; self.m = Owlv2ForObjectDetection.from_pretrained(n).to(dev).eval(); self.size = size
        q = AutoTokenizer.from_pretrained(n)(self.WORDS, padding="max_length", max_length=16, return_tensors="pt"); self.q = [q["input_ids"].to(dev), q["attention_mask"].to(dev)]
        self.mean = torch.tensor([.48145466, .4578275, .40821073], device=dev).view(1, 3, 1, 1); self.std = torch.tensor([.26862954, .26130258, .27577711], device=dev).view(1, 3, 1, 1)

    def __call__(self, x, thr=.2):             # x (B,3,H,W) 0..1 -> (M,7): image, 0 phone / 2 card, box in pixels, score; only where that word fits (nearly) best
        B, _, H, W = x.shape; L = max(H, W); s = self.size; h, w = round(H * s / L), round(W * s / L); y = x.new_full((B, 3, s, s), .5); y[:, :, :h, :w] = F.interpolate(x.float(), (h, w), mode="bilinear", antialias=True).to(x.dtype); out = []
        for k, p in enumerate(y.split(4)):
            with torch.autocast("cuda", dtype=torch.bfloat16): o = self.m(pixel_values=(p.float() - self.mean) / self.std, input_ids=self.q[0].repeat(len(p), 1), attention_mask=self.q[1].repeat(len(p), 1))
            q = o.logits.float().sigmoid(); c, i = q[..., :2].max(-1); f, j = ((c > thr) & (c > .85 * q.amax(-1))).nonzero(as_tuple=True); b = o.pred_boxes.float()[f, j] * L; z = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
            z = torch.minimum(z.clamp_min(0), z.new_tensor([W, H, W, H])); out.append(torch.cat([f[:, None].float() + 4 * k, i[f, j][:, None].float() * 2, z, c[f, j][:, None]], 1))
        return torch.cat(out)


class Sam:                                     # SAM 2.1 tiny (Apache-2.0) on square crops: box -> mask
    def __init__(self, dev, size=512):
        from transformers import Sam2Config, Sam2Model
        n = "facebook/sam2.1-hiera-tiny"; c = Sam2Config.from_pretrained(n); k = 1024 // size; self.size = size
        c.vision_config.backbone_feature_sizes = [[v // k for v in q] for q in c.vision_config.backbone_feature_sizes]; c.vision_config.backbone_config.image_size = [size, size]; c.prompt_encoder_config.image_size = size
        self.m = Sam2Model.from_pretrained(n, config=c, ignore_mismatched_sizes=False).to(dev).eval()
        self.mean = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); self.std = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)

    def __call__(self, x, boxes):              # x (B,3,S,S) 0..1; boxes (B,K,4) in 0..1, padded with zeros -> logits (B,K,S/4,S/4)
        out = []
        for p, b in zip(x.split(16), boxes.split(16)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = self.m(pixel_values=(p.float() - self.mean) / self.std, input_boxes=b.float() * self.size, multimask_output=False)
            out.append(o.pred_masks[:, :, 0].float())
        return torch.cat(out)


class Reader:                                  # PP-OCRv5 text lines -> strings (Apache-2.0)
    def __init__(self, folder, dev, W=320):
        self.net = D.TRT(Path(folder) / "read_en.onnx", dev, hw=(48, W)); self.net.MAXB = 24; self.W = W
        self.chars = [""] + [x.rstrip("\n") for x in open(Path(folder) / "read_en.txt", encoding="utf8")] + [" "]

    def __call__(self, crops):                 # (N,3,48,W) bgr 0..1 -> [(text, confidence)]
        p = self.net((crops - .5) / .5)[0].float(); s, i = p.max(-1); s, i = s.cpu().numpy(), i.cpu().numpy(); out = []
        for a, b in zip(i, s):
            k = np.r_[True, a[1:] != a[:-1]] & (a > 0); out.append(("".join(self.chars[j] if j < len(self.chars) else "" for j in a[k]), float(b[k].mean()) if k.any() else 0.))
        return out


def inter(a, b):                               # pairwise intersection area of (N,4),(M,4)
    w = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp_min(0); return w[..., 0] * w[..., 1]
def area(b): return ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).clamp_min(1e-9)
def grown(b, k): d = (b[:, 2:] - b[:, :2]) * k; return torch.cat([b[:, :2] - d, b[:, 2:] + d], 1)


def merge(q, by, hull=False):
    """Hits of several models and views on the same thing -> one box, weighted by score. q (M,6): box, score, key; rows of one key only."""
    out = []; q = q[q[:, 4].argsort(descending=True)]
    while len(q):
        i = inter(q[:1, :4], q[:, :4])[0]; m = i / torch.minimum(area(q[:1]), area(q)) > by; m |= i / (area(q[:1]) + area(q) - i) > .35; m[0] = True; g = q[m]; g = g[g[:, 4] > g[0, 4] * (.4 if hull else .5)]
        if hull and g[0, 4] < .6: out.append(torch.cat([g[:, :2].amin(0), g[:, 2:4].amax(0), g[:1, 4]])); q = q[~m]; continue       # unsure of the extent: everything the hits cover
        # the strongest box, widened to what other confident hits of similar size saw
        s = area(g) / area(g[:1]); g = g[(s < 1.8) & (s > .55)]; out.append(torch.cat([(g[:, :4] * g[:, 4:5]).sum(0) / g[:, 4].sum(), g[:1, 4].view(1)])); q = q[~m]
    return out


class Track:                                   # one object: detection index -> box (pixels), score, optional quad
    def __init__(self, kind, view): self.kind, self.view, self.b, self.s, self.q = kind, view, {}, {}, {}


class Engine:
    MASK = 4
    def __init__(self, a, h, w, dev):
        self.a, self.h, self.w, self.dev = a, h, w, dev; self.V = 2 if w / h > 2.4 else 1; self.vw = w // self.V; m = Path(a.models)
        self.every = 1 if a.stills else (a.every or 6); self.full = a.full_range; torch.cuda.set_device(dev)
        self.A = Whole(m / "whole34x.onnx", dev, 16, 26, True); self.B = Whole(m / "whole49x.onnx", dev, 16, 32, False)
        self.items = Items(m / "items", dev); self.sam = Sam(dev); self.second = Second(dev); self.plate = D.Plates(m / a.plate_model, dev, .35)
        self.tsize = (736, 1280) if self.vw >= h else (1280, 736); self.text = D.Text(m / a.text_model, dev, self.tsize, .3); self.read = Reader(m, dev)
        self.review = []; self.stats = {}

    # ---- pictures -----------------------------------------------------------------------------------------------
    def rgb(self, nv12, idx, v):               # full-resolution view, 0..1 (n,3,h,vw) half
        y = nv12[idx, :self.h, v * self.vw:(v + 1) * self.vw][:, None].half(); uv = nv12[idx, self.h:, v * self.vw:(v + 1) * self.vw].reshape(len(idx), self.h // 2, self.vw // 2, 2).permute(0, 3, 1, 2).half() - 128
        uv = F.interpolate(uv, scale_factor=2, mode="nearest"); y, k = (y, (1.5748, .1873, .4681, 1.8556)) if self.full else ((y - 16) * 1.164, (1.793, .213, .533, 2.112)); u, r = uv[:, :1], uv[:, 1:]
        return torch.cat([y + k[0] * r, y - k[1] * u - k[2] * r, y + k[3] * u], 1).clamp_(0, 255).div_(255)

    @staticmethod
    def size(x, hw):                           # area-like shrink
        while x.shape[-2] >= 2 * hw[0] and x.shape[-1] >= 2 * hw[1]: x = F.avg_pool2d(x, 2)
        return F.interpolate(x, size=hw, mode="bilinear", align_corners=False, antialias=True) if x.shape[-2:] != torch.Size(hw) else x

    def path(self, y, s=8):                    # cumulative camera shift per frame in pixels
        g = y[:, ::s, ::s].float(); H, W = g.shape[1:]; win = torch.hann_window(H, device=g.device)[:, None] * torch.hann_window(W, device=g.device)[None]; f = torch.fft.rfft2((g - g.mean((1, 2), keepdim=True)) * win)
        c = f[1:] * f[:-1].conj(); c = torch.fft.irfft2(c / (c.abs() + 1e-3), s=(H, W)); k = c.flatten(1).argmax(1); dy, dx = k // W, k % W
        d = torch.stack([torch.where(dx > W // 2, dx - W, dx), torch.where(dy > H // 2, dy - H, dy)], 1).float() * s
        return torch.cat([d.new_zeros(1, 2), d.cumsum(0)])

    # ---- detection on the chosen frames of one view ----------------------------------------------------------------
    def people(self, x):
        """x (K,3,H,W). Returns rows (frame, class, box px, score) from both models: upright, upside down and in zoomed tiles."""
        K, _, H, W = x.shape; s = self.size(x, (640, 640)); th, tw = H * 5 // 8, W // 2; tiles = [(ty, tx) for ty in (0, H - th) for tx in (0, W // 4, W // 2)] if W > H else [(ty, tx) for ty in (0, H // 4, H // 2) for tx in (0, W - W * 5 // 8)]
        if W <= H: th, tw = H // 2, W * 5 // 8
        z = torch.cat([self.size(x[:, :, ty:ty + th, tx:tx + tw], (640, 640)) for ty, tx in tiles]); out = []
        for net, pics in ((self.A, torch.cat([s, s.rot90(2, (2, 3)), z])), (self.B, torch.cat([s, s.rot90(2, (2, 3))]))):
            r = net(pics, .08); g, f = (r[:, 0] // K).long(), r[:, 0] % K; b = r[:, 2:6].clone(); t = g == 1; b[t] = 1 - b[t][:, [2, 3, 0, 1]]; sc = b.new_tensor([W, H, W, H]); b = b * sc
            for i, (ty, tx) in enumerate(tiles):
                k = g == i + 2
                if k.any(): b[k] = r[k, 2:6] * b.new_tensor([tw, th, tw, th]) + b.new_tensor([tx, ty, tx, ty])
            # a tile cuts things at its border: such a box is only trusted if the full view has nothing there
            cut = torch.zeros_like(t)
            for i, (ty, tx) in enumerate(tiles):
                k = g == i + 2; e = r[:, 2:6]; cut |= k & (((e[:, 0] < .01) & (tx > 0)) | ((e[:, 1] < .01) & (ty > 0)) | ((e[:, 2] > .99) & (tx + tw < W)) | ((e[:, 3] > .99) & (ty + th < H)))
            keep = ~cut & ((g < 2) | (r[:, 6] > .35)); out.append(torch.cat([f[:, None], r[:, 1:2], b, r[:, 6:7]], 1)[keep])
        # blown-out picture: skin and features only show in a darkened copy
        br = ((s.float().mean(1) > .93).float().mean((1, 2)) > .25).nonzero()[:, 0]
        if len(br):
            d = s[br].float() ** 4; d = d.to(s.dtype); sc = d.new_tensor([W, H, W, H]).float()
            for net in (self.A, self.B):
                r = net(torch.cat([d, d.rot90(2, (2, 3))]), .08); f = r[:, 0].long(); t = f >= len(br); b = r[:, 2:6].clone(); b[t] = 1 - b[t][:, [2, 3, 0, 1]]; out.append(torch.cat([br[f % len(br)][:, None].to(b), r[:, 1:2], b * sc, r[:, 6:7]], 1))
        return torch.cat(out)

    def plates(self, x, pl):
        """A plate hit counts when plate-like characters are read in it (one or two lines), or when it is sure but too small to read.
        Without this check phones, zips and machine displays are taken for plates. -> [(frame, box px, score, True | None=look at it)]"""
        H, W = x.shape[2:]; S = self.read.W; got = []; g = x.new_tensor([W, H, W, H]).float()
        for k in range(len(x)):
            q = pl[pl[:, 0] == k]
            if len(q): got += [(k, b) for b in merge(torch.cat([q[:, 1:5] * g, q[:, 5:6]], 1), .6)]
        if not got: return []
        ims = []
        for k, b in got:
            x0, y0, x1, y1 = [int(t) for t in grown(b[None, :4], .04)[0].clamp_min(0).tolist()]; y1, x1 = max(y1, y0 + 4), max(x1, x0 + 4); c = x[k:k + 1, :, y0:y1, x0:x1].float().flip(1); h = max(4, c.shape[2])
            for p in (c, c[:, :, :max(2, h * 55 // 100)], c[:, :, h * 45 // 100:]):
                w = min(S, max(8, 48 * p.shape[3] // max(1, p.shape[2]))); ims.append(F.pad(F.interpolate(p, size=(48, w), mode="bilinear", antialias=True, align_corners=False)[0], (0, S - w), value=.5))
        r = self.read(torch.stack(ims)); out = []
        for j, (k, b) in enumerate(got):
            def like(t, c): t = re.sub(r"[^A-Za-z0-9]", "", t); d = len(DIG.findall(t)); return c > .4 and len(t) >= 4 and d >= 2 and re.search(r"[A-Za-z]", t)
            t = r[3 * j:3 * j + 3]; two = t[1][0] + t[2][0]; s = float(b[4]); high = float(b[3] - b[1]); wide = float(b[2] - b[0])
            ok = any(like(*q) for q in t) or like(two, min(t[1][1], t[2][1])) or (high < 24 and s > .5 and wide > 1.5 * high) or (high < 70 and s > .76 and 2 * high < wide < 8 * high and not any(re.fullmatch(r"[.,\d\s]+", q) and c > .6 for q, c in t[:1]))
            if ok or s > .7: out.append((k, b[:4], s, True if ok else None))
            if hasattr(self, "log"): self.log.append((k, [round(float(z)) for z in b[:4]], round(s, 2), bool(ok), [q[0] for q in t]))
        return out

    def numbers(self, x):
        """Finds text lines, reads them, returns [(frame, 'hide'|'review', quad px (4,2), text)]."""
        import cv2
        K, _, H, W = x.shape; h, w = self.tsize
        # the whole picture for large text, and full-resolution tiles for small text
        off = [(ty, tx) for ty in ((0, H - h) if H > h else ()) for tx in ((0, W - w) if W > w else (0,))] if H >= h and W >= w else []; t = torch.cat([self.size(x, self.tsize)] + [x[:, :, ty:ty + h, tx:tx + w] for ty, tx in off])
        where = [(W / w, H / h, 0, 0)] + [(1, 1, tx, ty) for ty, tx in off]; p = self.text.net((t - self.text.mean) / self.text.std)[0][:, 0]; m = (p > .3).byte().cpu().numpy(); lines = []
        for g in range(len(m)):
            if not m[g].any(): continue
            k = g % K; sx, sy, ox, oy = where[g // K]
            for c in cv2.findContours(m[g], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                (cx, cy), (rw, rh), an = cv2.minAreaRect(c)
                if rw < rh: rw, rh, an = rh, rw, an + 90
                if rh < 2.5 or rw < 14: continue
                z = rw * rh * 1.7 / (2 * (rw + rh)); rw, rh = rw + 2 * z, rh + 2 * z
                if rw < 2.2 * rh: continue             # a phone or card number is a long line
                a = np.deg2rad(an); R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); lines.append((k, (np.array([[-rw, -rh], [rw, -rh], [rw, rh], [-rw, rh]]) / 2 @ R + [cx, cy]) * [sx, sy] + [ox, oy], rw / rh))
        if not lines: return []
        S = self.read.W; ims = []; q = torch.tensor(np.stack([l[1] for l in lines]), device=x.device, dtype=torch.float32)
        u, v = torch.meshgrid((torch.arange(48, device=x.device) + .5) / 48, (torch.arange(S, device=x.device) + .5) / S, indexing="ij"); fr = torch.tensor([l[0] for l in lines], device=x.device); wide = torch.tensor([min(1., 48 * l[2] / S) for l in lines], device=x.device)
        vv = v[None] / wide[:, None, None]; g = q[:, None, None, 0] + (q[:, 1] - q[:, 0])[:, None, None] * vv[..., None] + (q[:, 3] - q[:, 0])[:, None, None] * u[None, ..., None]
        g = g / g.new_tensor([W, H]) * 2 - 1; c = torch.zeros(len(lines), 3, 48, S, device=x.device)
        for k in fr.unique():
            i = (fr == k).nonzero()[:, 0]; c[i] = F.grid_sample(x[k:k + 1].float().expand(1, -1, -1, -1), g[i].view(1, -1, S, 2), mode="bilinear", align_corners=False)[0].view(3, len(i), 48, S).permute(1, 0, 2, 3)
        c = torch.where((vv <= 1)[:, None], c.flip(1), .5); turned = torch.stack([y[:, :, :max(8, int(S * float(z)))].rot90(2, (1, 2)) if z >= 1 else F.pad(y[:, :, :max(8, int(S * float(z)))].rot90(2, (1, 2)), (0, S - max(8, int(S * float(z)))), value=.5) for y, z in zip(c, wide)])
        r = self.read(torch.cat([c, turned])); n = len(lines); out = []
        if hasattr(self, "log"): self.log += [(lines[i][0], q[i].cpu().numpy(), r[i], r[i + n]) for i in range(n)]
        read = {i for i in range(n) if any(b > .6 and reading(a) for a, b in (r[i], r[i + n]))}
        for i in range(n):
            (t1, s1), (t2, s2) = r[i], r[i + n]; tx, sc = (t1, s1) if s1 >= s2 else (t2, s2)
            verdict = private_number(tx) if sc > .5 else None
            if verdict is None and min(s1, s2) > .5: verdict = "review" if "hide" in (private_number(t1), private_number(t2)) else None
            # small blurry digits: one or two may be lost or read as letters
            by = [j for j in read if j != i and lines[j][0] == lines[i][0] and np.linalg.norm(lines[j][1].mean(0) - lines[i][1].mean(0)) < 6 * np.linalg.norm(lines[i][1][3] - lines[i][1][0])]      # coordinates next to it: a display
            if verdict != "hide" and i not in read and not by and np.linalg.norm(lines[i][1][3] - lines[i][1][0]) < 38 and any(b > .55 and small_number(a) for a, b in (r[i], r[i + n])): verdict = "hide"; sc = 1
            if verdict is None and i in read: out.append((lines[i][0], "reading", q[i].cpu().numpy(), tx))
            if verdict is None and i not in read and not by and max(s1, s2) > .4 and max(sum(z.isdigit() for z in t1), sum(z.isdigit() for z in t2)) >= 4: out.append((lines[i][0], "weak", q[i].cpu().numpy(), tx))      # only follows a known number further
            if verdict: out.append((lines[i][0], verdict if sc > .7 or verdict == "review" else "review", q[i].cpu().numpy(), tx))
        # a card number read as 3-4 short groups in one row
        grp = [(lines[i][0], q[i].cpu().numpy()) for i in range(n) if any(re.fullmatch(r"\d{4}", a.strip()) and b > .8 for a, b in (r[i], r[i + n]))]
        for k in {a for a, _ in grp}:
            qs = [b for a, b in grp if a == k]; cs = np.array([b.mean(0) for b in qs])
            for i, b in enumerate(qs):
                ax = b[1] - b[0]; L = np.linalg.norm(ax); ax = ax / L; d = cs - cs[i]; al, off = np.abs(d @ ax), np.abs(d @ [-ax[1], ax[0]]); row = (off < np.linalg.norm(b[3] - b[0]) * .8) & (al < 5 * L)
                if row.sum() >= 3: out.append((k, "hide", b, "card group"))
        return out

    # ---- everything together -----------------------------------------------------------------------------------
    def __call__(self, nv12, n):
        from anonymize import destroy
        mask = self.masks(nv12, n)
        return mask if self.a.mask_only else destroy(nv12[:n], mask, self.h, self.w)

    def masks(self, nv12, n):
        T = nv12.shape[0]; N = self.every; idx = list(range(0, T, N)); MH, MW = self.h // self.MASK, self.vw // self.MASK
        if idx[-1] != T - 1: idx.append(T - 1)
        views = []; self.prev, self.last = ({} if self.a.stills or getattr(self, 'fresh', True) else getattr(self, 'last', {})), {}
        for v in range(self.V):
            M = torch.zeros(n, MH, MW, device=self.dev, dtype=torch.bool); cam = self.path(nv12[:, :self.h, v * self.vw:(v + 1) * self.vw]) if T > 1 and not self.a.stills else torch.zeros(T, 2, device=self.dev)
            self.step = N; before = len(self.review); tr, hands = self.tracks(nv12, idx, v, cam); ix = idx
            if N > 2 and not self.a.stills and self.busy(tr, idx, cam):       # someone hurries past: look again on every 2nd frame
                del self.review[before:]; self.step = 2; ix = sorted({*range(0, T, 2), T - 1}); tr, hands = self.tracks(nv12, ix, v, cam); self.stats["again"] = self.stats.get("again", 0) + 1
            self.free = []; self.faces = []; self.draw(nv12, n, ix, v, cam, tr, hands, M)
            for f, y0, y1, x0, x1, m in self.free: M[f, y0:y1, x0:x1] &= ~m      # a hand stays visible whatever object covers it...
            for f, y0, y1, x0, x1, m in self.faces: M[f, y0:y1, x0:x1] |= m      # ...but only the look at a face itself may take a hand out of that face
            views.append(M)
        return torch.cat(views, 2)[:, None].half()

    def busy(self, tracks, idx, cam):
        """True when an object moves a third of its size or more between two looks, or a clear one appears or vanishes in between."""
        for t in tracks:
            ks = sorted(t.b); size = lambda b: float((b[2:] - b[:2]).max())
            if max(t.s.values()) < .4 or size(t.b[ks[-1]]) < 20: continue
            if any(t.s[k] > .45 and 0 < j < len(idx) - 1 for k, j in ((ks[0], ks[0]), (ks[-1], ks[-1]))): return True
            for a, b in zip(ks, ks[1:]):
                d = (t.b[b][:2] + t.b[b][2:] - t.b[a][:2] - t.b[a][2:]) / 2 - (cam[idx[b]] - cam[idx[a]])
                if float(d.abs().max()) > .33 * size(t.b[a]): return True
        return False

    def tracks(self, nv12, idx, v, cam):
        a = self.a; K = len(idx); H, W = self.h, self.vw; per = [[] for _ in range(K)]; self.weak_np = [[] for _ in range(K)]; hands = [None] * K; tops = [None] * K; lim = torch.tensor([0, 0, W, H], device=self.dev).float()
        for i in range(0, K, 8):
            x = self.rgb(nv12, idx[i:i + 8], v); p = self.people(x); it = self.items(self.size(x, Items.SIZE if W >= H else Items.SIZE[::-1]), .08); pl = self.plate(self.size(x, self.tsize) * 255); nm = self.numbers(x); ow = self.second(x, .04)
            sc = p.new_tensor([W, H, W, H])
            for k in range(len(x)):
                q = p[p[:, 0] == k]; f = q[q[:, 1] == 0][:, 2:7]; hd = q[(q[:, 1] == 1) & (q[:, 6] > .25)][:, 2:7]; parts = q[(q[:, 1] == 2) & (q[:, 6] > .4)][:, 2:7]
                hands[i + k] = torch.stack(merge(hd, .7)) if len(hd) else hd; heads = q[q[:, 1] == 3][:, 2:7]; tops[i + k] = heads[heads[:, 4] > .5]
                for b in merge(f, .6, True) if len(f) else []:
                    # weak hits count when an eye, nose or mouth is seen in them too
                    inside = (inter(b[None, :4], heads[:, :4])[0] > .6 * area(b[None])) & (area(heads) < 8 * area(b[None])) if len(heads) else None
                    ok = b[4] > a.face_thr2 or (inside is not None and bool((inside & (heads[:, 4] > .3)).any())) or (b[4] > .15 and len(parts) and (inter(b[None, :4], parts[:, :4])[0] > .5 * area(parts)).any())
                    # a face without any sign of a head around it is a bowl, a sole, a fist...: not blurred; a person decides unless it is clearly a hand
                    if ok and not (inside is not None and bool(inside.any())):
                        fist = len(hd) and bool(((inter(b[None, :4], hd[:, :4])[0] / (area(b[None]) + area(hd) - inter(b[None, :4], hd[:, :4])[0]) > .35) & (hd[:, 4] > 1.4 * b[4])).any())
                        if not fist: self.note("face", idx[i + k], v, b, b[4], "face without a head")
                        continue
                    if ok and b[4] < a.face_thr2:                 # too weak to know where the face ends: the whole head
                        z = heads[inside & (heads[:, 4] > .3)] if inside is not None else heads[:0]
                        if len(z): z = z[z[:, 4].argmax()]; b = torch.cat([torch.minimum(b[:2], z[:2]), torch.maximum(b[2:4], z[2:4]), b[4:5]])
                    seen = b[3] > .98 * H or (len(parts) and bool((inter(b[None, :4], parts[:, :4])[0] > .5 * area(parts)).any()))      # the wearer's own face at the lower edge, or features
                    if ok and not seen and b[4] < .5 and float(area(b[None])) > .04 * W * H and not bool((inside & (heads[:, 4] > .5)).any()): self.note("face", idx[i + k], v, b, b[4], "large, no clear head"); continue
                    if ok and b[4] < a.face_thr2 and float(area(b[None])) > .25 * W * H: self.note("face", idx[i + k], v, b, b[4], "very large and unsure"); continue
                    per[i + k].append((FACE, b[:4], float(b[4]), None) if ok else ("?face", b[:4], float(b[4]), None))
                # a clear head at the lower edge is the wearer's own, seen from the camera on it: hidden even where no face is made out
                for h in merge(heads[(heads[:, 4] > .3) & (heads[:, 3] > .95 * H) & (area(heads) > .03 * W * H)], .6) if len(heads) else []:
                    if any(kd == FACE and float(inter(b[None], h[None, :4])[0, 0]) > .5 * float(area(h[None])[0]) for kd, b, _, _ in per[i + k]): continue
                    if len(hd) and bool(((inter(h[None, :4], hd[:, :4])[0] / (area(h[None]) + area(hd) - inter(h[None, :4], hd[:, :4])[0]) > .45) & (hd[:, 4] > h[4])).any()): continue
                    per[i + k].append((FACE if h[4] > .5 else "?face", h[:4], float(h[4]), None))
                z = it[it[:, 0] == k]; wk = ow[(ow[:, 0] == k) & (area(ow[:, 2:6]) < .4 * W * H)]
                wn = torch.cat([torch.cat([z[:, 2:6] * sc, z[:, 6:7]], 1)[z[:, 1] != 1], wk[:, 2:7]]); wn = wn[wn[:, 4].argsort(descending=True)[:60], :4].double().cpu().numpy()
                self.weak_np[i + k] = [(PHONE, b, None) for b in wn] + [(NUMBER, np.r_[q.min(0), q.max(0)].astype(np.float64), q.astype(np.float64)) for f, vd, q, _ in nm if f == k and vd == "weak"]
                for c, thr in ((0, a.phone_thr), (1, a.qr_thr), (2, a.card_thr)):
                    y = z[z[:, 1] == c]; y = torch.cat([y[:, 2:6] * sc, y[:, 6:7]], 1)
                    # half sure and the second model sees nothing of the kind there: a road sign, a window, a grille
                    if len(y):
                        alone = (y[:, 4] > thr) & (y[:, 4] < .7) & ~((inter(y[:, :4], wk[:, 2:6]) > .3 * torch.minimum(area(y)[:, None], area(wk[:, 2:6])[None])).any(1) if len(wk) else torch.zeros(len(y), dtype=torch.bool, device=self.dev))
                        for b in y[alone]: self.note(NAMES[PHONE + c], idx[i + k], v, b, b[4], "only one model sees it")
                        y[alone, 4] = .19
                    # second opinion: sure alone, or both models half sure of the same spot, or an object cut by the picture edge; anything less only keeps a known object going
                    o = ow[(ow[:, 0] == k) & (ow[:, 1] == c) & (ow[:, 6] > .2)][:, 2:7].clone()
                    if len(o):
                        both = (inter(o[:, :4], y[:, :4]) / (area(o)[:, None] + area(y)[None] - inter(o[:, :4], y[:, :4])).clamp_min(1e-6) > .4).float() * y[None, :, 4] if len(y) else o.new_zeros(len(o), 1)
                        cut = (o[:, 0] < 8) | (o[:, 1] < 8) | (o[:, 2] > W - 8) | (o[:, 3] > H - 8); part = area(o) / (W * H)
                        sure = (o[:, 4] > .4) & (part < .4) | (part < .12) & ((o[:, 4] + both.amax(1) > .42) | cut); o[:, 4] = torch.where(sure, o[:, 4] * .1 + .9, .19); o = o[sure | (part < .12)]      # a weak guess that fills the view is the view
                    y = torch.cat([y[y[:, 4] > .15], o])
                    for b in merge(y, .7) if len(y) else []:
                        # two or more readings and nothing private on it: a machine display, whatever the item model says
                        on = [v for f, v, q, _ in nm if f == k and b[0] < q[:, 0].mean() < b[2] and b[1] < q[:, 1].mean() < b[3]]
                        if on.count("reading") > 1 and "hide" not in on:
                            if c == 0: self.note("phone", idx[i + k], v, b, b[4], "phone or machine display?")
                            continue
                        # same box as a surer hand: it is the hand
                        if len(hd) and bool(((inter(b[None, :4], hd[:, :4])[0] / (area(b[None]) + area(hd) - inter(b[None, :4], hd[:, :4])[0]) > .45) & (hd[:, 4] > b[4])).any()): continue
                        # phones in use cover at most a few % of the view; a larger "phone" is a laptop, a crate, cloth... unless the model is very sure
                        big = c == 0 and float(area(b[None])) > .04 * W * H and b[4] < .9
                        if big and b[4] > thr: self.note("phone", idx[i + k], v, b, b[4], "very large for a phone")
                        if big: continue
                        per[i + k].append((PHONE + c if b[4] > thr else "?" + NAMES[PHONE + c], b[:4], float(b[4]), None))
            for k, b, s, ok in self.plates(x, pl):
                if ok: per[i + k].append((PLATE, torch.minimum(grown(b[None], .06)[0].clamp_min(0), lim[[2, 3, 2, 3]]), s, None))      # the first and last character sit close to the edge
                elif ok is None: self.note("plate", idx[i + k], v, b, s, "looks like a plate, not readable")
            for k, verdict, q, tx in nm:
                if verdict in ("reading", "weak"): continue
                b = torch.tensor(np.r_[q.min(0), q.max(0)], device=self.dev, dtype=torch.float32); per[i + k].append((NUMBER if verdict == "hide" else "?number", b, .9, torch.tensor(q, device=self.dev, dtype=torch.float32)))
        for kd, b, s, q in self.prev.get(v, []):    # still there at the end of the batch before, whose last frame is this first one
            if not any(k2 == kd and float(inter(b[None], b2[None])[0, 0]) > .5 * float(torch.minimum(area(b[None]), area(b2[None]))[0]) for k2, b2, _, _ in per[0]): per[0].append((kd, b, s, q))
        live, done = [], []
        for k in range(K):                       # link to tracks seen at most 3 detection frames ago, allowing for camera motion
            c = torch.stack([(b[:2] + b[2:]) / 2 for _, b, _, _ in per[k]]) if per[k] else None; used = set()
            for t in sorted(live, key=lambda t: -max(t.b)):
                j = max(t.b); mv = (cam[idx[k]] - cam[idx[j]]).repeat(2); o = t.b[j]; best = None
                for i, (kd, b, s, q) in enumerate(per[k]):
                    if i in used or (kd != t.kind and kd != "?" + NAMES[t.kind]): continue
                    sz = float(max((o[2:] - o[:2]).max(), (b[2:] - b[:2]).max())); d = min(float(((o + m)[:2] + (o + m)[2:] - b[:2] - b[2:]).abs().max()) / 2 for m in (mv, 0)); r = float(area(b[None]) / area(o[None]))
                    if d < sz * (.9 if k - j == 1 else .7) and .3 < r < 3.3 and (best is None or d < best[0]): best = (d, i)
                if best: i = best[1]; used.add(i); t.b[k], t.s[k], t.q[k] = per[k][i][1:]
            for i, (kd, b, s, q) in enumerate(per[k]):
                if i in used: continue
                if isinstance(kd, str):
                    if s >= (.16 if kd == "?face" else getattr(self.a, "review_thr", .2)): self.note(kd[1:], idx[k], v, b, s)
                    continue
                t = Track(kd, v); t.b[k], t.s[k], t.q[k] = b, s, q; live.append(t)
            gap = max(3, 3 * self.every // self.step); done += [t for t in live if k - max(t.b) >= gap]; live = [t for t in live if k - max(t.b) < gap]
        done += live
        self.luma, self.greys = nv12[:, :H, v * W:(v + 1) * W], {}
        self.follow(done, idx, cam); self.last[v] = [(t.kind, t.b[K - 1], 1.5 if t.kind != FACE and sum(q > .4 for q in t.s.values()) > 2 else min(1., max(t.s.values())), t.q[K - 1]) for t in done if K - 1 in t.b and max(t.s.values()) > .5]; self.hold([t for t in done if t.kind == FACE], tops, K)
        return done, hands

    def grey(self, f):                         # one frame at half size for motion tracking
        if f not in self.greys: self.greys[f] = F.avg_pool2d(self.luma[f][None, None].float(), 2)[0, 0].byte().cpu().numpy()
        return self.greys[f]

    def glide(self, box, quad, f, to):
        """Moves a box from frame f to frame `to` with the picture inside it (Lucas-Kanade points, frame by frame). None when it is lost."""
        import cv2
        b, q = box, quad; one = 1 if to > f else -1
        for g in range(f, to, one):
            A, C = self.grey(g), self.grey(g + one); m = np.zeros_like(A); h, w = m.shape; x0, y0, x1, y1 = np.clip(b / 2, 0, [w, h, w, h]).astype(int)
            if x1 - x0 < 5 or y1 - y0 < 5: return None
            m[y0:y1, x0:x1] = 255; pts = cv2.goodFeaturesToTrack(A, 80, .01, 3, mask=m)
            if pts is None or len(pts) < 6: return None
            opt = dict(winSize=(21, 21), maxLevel=4); n, ok, _ = cv2.calcOpticalFlowPyrLK(A, C, pts, None, **opt); r, ok2, _ = cv2.calcOpticalFlowPyrLK(C, A, n, None, **opt)
            k = (ok[:, 0] & ok2[:, 0]).astype(bool) & (np.abs(r - pts).max((1, 2)) < 1.5)
            if k.sum() < 6: return None
            M, inl = cv2.estimateAffinePartial2D(pts[k], n[k], ransacReprojThreshold=2)
            if M is None or inl.sum() < 6 or inl.mean() < .4: return None
            z = float(np.hypot(M[0, 0], M[0, 1]))
            if not .8 < z < 1.25: return None
            mv = lambda v: (v / 2 @ M[:, :2].T + M[:, 2]) * 2
            c = mv(np.array([(b[:2] + b[2:]) / 2]))[0]; e = (b[2:] - b[:2]) / 2 * z; b = np.r_[c - e, c + e]; q = mv(q) if q is not None else None
        return b, q

    def look(self, f, b, n=24):                # the picture inside a box as n x n samples, and which of them lie in view
        g = self.grey(f); u = (np.arange(n) + .5) / n; x = ((b[0] + u * (b[2] - b[0])) / 2).astype(int); y = ((b[1] + u * (b[3] - b[1])) / 2).astype(int); h, w = g.shape
        return g[np.ix_(y.clip(0, h - 1), x.clip(0, w - 1))].astype(np.float32), ((y >= 0) & (y < h))[:, None] & ((x >= 0) & (x < w))[None]

    def follow(self, tracks, idx, cam, most=60):
        """Phones, cards, numbers and plates come into and leave the picture blurred and cut off, too unclear for any detector: a confirmed one is
        followed by the motion of its picture, or through weak hits, to both sides, as long as it still looks the same."""
        K = len(idx); lim = np.array([self.vw, self.h, self.vw, self.h]); have = [{} for _ in range(K)]
        for t in tracks:
            if t.kind != FACE:
                for k, b in t.b.items(): have[k].setdefault(t.kind in (NUMBER, PLATE), []).append(b.cpu().numpy())
        for t in sorted(tracks, key=lambda t: -len(t.b)):
            if t.kind == FACE or max(t.s.values()) < (.5 if t.kind == PLATE else .7): continue
            if not self.a.stills and max(t.s.values()) < 1.2 and sum(v > .4 for v in t.s.values()) < (2 if t.kind in (NUMBER, PLATE) else 3): continue      # one or two hits may be a mistake: those frames are blurred, but it is not followed
            if t.kind == NUMBER and not self.a.stills:                      # only half of the number was read here, but all of it a moment before or after
                for ks in (sorted(t.b), sorted(t.b, reverse=True)):
                    for i, j in zip(ks, ks[1:]):
                        o, q, d = (v.cpu().numpy().astype(np.float64) for v in (t.b[i], t.q[i], t.b[j])); z = self.glide(o, q, idx[i], idx[j])
                        if z is None: continue
                        p, ok = self.look(idx[j], z[0]); r, ok2 = self.look(idx[i], o); ok = ok & ok2; w = np.prod(np.clip(np.minimum(z[0][2:], d[2:]) - np.maximum(z[0][:2], d[:2]), 0, None))
                        if ok.mean() > .06 and np.corrcoef(p[ok], r[ok])[0, 1] > .5 and w > .6 * np.prod(d[2:] - d[:2]) and np.prod(z[0][2:] - z[0][:2]) > 1.15 * np.prod(d[2:] - d[:2]): t.b[j], t.q[j] = (torch.tensor(v, device=self.dev, dtype=torch.float32) for v in z)
            for step in (1, -1):
                j = max(t.b) if step > 0 else min(t.b); o = t.b[j].cpu().numpy().astype(np.float64); q = None if t.q[j] is None else t.q[j].cpu().numpy().astype(np.float64); miss = 0; at = j; ref = None if self.a.stills else self.look(idx[j], o); full = np.prod(o[2:] - o[:2])
                while True:
                    j += step
                    if not 0 <= j < K or miss > 2 or abs(idx[j] - idx[at]) > (1 if self.a.stills else most): break
                    z = None
                    if not self.a.stills and not miss:
                        z = self.glide(o, q, idx[at if j - step == at else j - step], idx[j])
                        if z is not None:
                            p, ok = self.look(idx[j], z[0]); ok = ok & ref[1]
                            if ok.mean() < .06: break                                    # out of the picture
                            if np.corrcoef(p[ok], ref[0][ok])[0, 1] < .4: z = None         # something else now
                    if z is None:
                        c = [(float(np.prod(np.clip(np.minimum(o[2:], b[2:]) - np.maximum(o[:2], b[:2]), 0, None)) / max(1e-6, min(np.prod(o[2:] - o[:2]), np.prod(b[2:] - b[:2])))), b, g) for kd, b, g in self.weak_np[j] if (kd == NUMBER) == (t.kind == NUMBER) and t.kind != PLATE and .25 < np.prod(b[2:] - b[:2]) / max(1e-6, np.prod(o[2:] - o[:2])) < 2.5]
                        c = max(c, key=lambda v: v[0]) if c else None
                        if c is None or c[0] < .5: miss += 1; continue
                        z = c[1], c[2]
                        if not self.a.stills: ref = self.look(idx[j], z[0])
                    miss = 0; o, q = z; b = np.clip(o, 0, lim)
                    if np.prod(b[2:] - b[:2]) < 60: break
                    if any(np.prod(np.clip(np.minimum(b[2:], c[2:]) - np.maximum(b[:2], c[:2]), 0, None)) > .85 * np.prod(b[2:] - b[:2]) for c in have[j].get(t.kind in (NUMBER, PLATE), [])): break      # already covered by another track
                    have[j].setdefault(t.kind in (NUMBER, PLATE), []).append(b)
                    f32 = lambda v: torch.tensor(v, device=self.dev, dtype=torch.float32)
                    t.b[j], t.s[j], t.q[j] = f32(b if t.q[at] is None else o), .5, None if q is None else f32(q)

    def hold(self, faces, tops, K, most=5):
        """A face does not vanish while its head is still in view: its box moves on with the head for up to `most` detections, both ways."""
        most = 1 if self.a.stills else most * self.every // self.step
        iou = lambda b, z: inter(b[None, :4], z[:, :4])[0] / (area(b[None]) + area(z) - inter(b[None, :4], z[:, :4])[0])
        seen = [[t.b[k] for t in faces if k in t.b] for k in range(K)]
        for t in sorted(faces, key=lambda t: -max(t.s.values())):
            for step, k in ((1, max(t.b)), (-1, min(t.b))):
                for _ in range(most):
                    j = k + step; b = t.b[k]; h = tops[k]
                    if not 0 <= j < K or not len(h) or not len(tops[j]): break
                    c = inter(b[None], h[:, :4])[0] / area(b[None])
                    if float(c.max()) < .6: break
                    h = h[(c * h[:, 4]).argmax()]; o = iou(h, tops[j]); g = tops[j][o.argmax()]
                    if float(o.max()) < .3: break
                    z = (g[2:4] - g[:2]) / (h[2:4] - h[:2]).clamp_min(1); n = torch.cat([g[:2] + (b[:2] - h[:2]) * z, g[:2] + (b[2:] - h[:2]) * z])
                    if seen[j] and float(iou(n, torch.stack(seen[j])).max()) > .3: break        # another track has this face
                    t.b[j], t.s[j], t.q[j] = n, t.s[k], None; seen[j].append(n); k = j

    def note(self, kind, frame, v, b, s, why="uncertain"): self.review.append(dict(frame=int(frame), view=int(v), kind=kind, why=why, score=round(float(s), 2), box=[round(float(z)) for z in b[:4]]))

    def to_edge(self, q):
        """A number that ends close to the left or right picture edge is probably cut by it: hidden up to the edge."""
        q = q.clone(); u = q[1] - q[0]; tall = float((q[3] - q[0]).norm())
        if float(u[0].abs()) < .5 * float(u.norm().clamp_min(1)): return q
        a, b = ([0, 3], [1, 2]) if u[0] > 0 else ([1, 2], [0, 3]); u = u / u[0]; l, r = float(q[a, 0].min()), self.vw - float(q[b, 0].max())
        if 0 < r < 5 * tall: q[b] += u * (r + 2)
        if 0 < l < 5 * tall: q[a] -= u * (l + 2)
        return q

    def draw(self, nv12, n, idx, v, cam, tracks, hands, M):
        """Per frame: every track's box by interpolation; ellipse for faces, quad for numbers and plates, segmented contour for items; hands cut out."""
        dev = self.dev; H, W = self.h, self.vw; rows, kinds, quads, sure = [], [], [], []; N = self.step; ends = 0 if self.a.stills else N - 1
        for t in tracks:
            ks = sorted(t.b); B = torch.stack([t.b[k] for k in ks]); ix = [idx[k] for k in ks]; size = float((B[0, 2:] - B[0, :2]).max())
            def beyond(a, b, f):               # before the first or after the last look at it: it goes on moving if it was moving, else it follows the camera
                if len(ks) > 1:
                    w = (B[a] - B[b]) / (ix[a] - ix[b]); w = ((w[:2] + w[2:]) / 2).repeat(2)
                    if float(w.abs().max()) > .04 * size and abs(ix[a] - ix[b]) <= 2 * N: return B[a] + w * (f - ix[a])
                return B[a] + (cam[f] - cam[ix[a]]).repeat(2)
            for f in range(max(0, ix[0] - ends), min(n, ix[-1] + ends + 1)):
                j = int(np.searchsorted(ix, f, side="right")) - 1
                if j < 0: b, z = beyond(0, 1, f), 0
                elif j >= len(ks) - 1: b, z = beyond(-1, -2, f), len(ks) - 1
                else:
                    u = (f - ix[j]) / (ix[j + 1] - ix[j]); b = B[j] * (1 - u) + B[j + 1] * u; z = j if u < .5 else j + 1
                    e = (B[j + 1] - B[j]).abs().max() * min(u, 1 - u) * .3; b = b + b.new_tensor([-1, -1, 1, 1]) * e       # slack where interpolation is least sure
                q = t.q[ks[z]]; o = B[z]; q = (q - o[:2]) / (o[2:] - o[:2]).clamp_min(1) * (b[2:] - b[:2]) + b[:2] if q is not None else torch.stack([b[[0, 1]], b[[2, 1]], b[[2, 3]], b[[0, 3]]])
                if t.kind == NUMBER: q = self.to_edge(q); b = torch.cat([q.amin(0), q.amax(0)])
                rows.append(torch.cat([b.new_tensor([f]), b])); kinds.append(t.kind); sure.append(t.s[ks[z]]); quads.append(q)
        if not rows: return
        R = torch.stack(rows); kd = torch.tensor(kinds, device=dev); sure = torch.tensor(sure, device=dev); Q = torch.stack(quads); fr = R[:, 0].long(); box = grown(R[:, 1:], .06); size = (box[:, 2:] - box[:, :2]).amax(1)
        # hands seen around this moment, wherever they were in the detection frames before and after
        near = torch.zeros(len(R), dtype=torch.bool, device=dev); ixt = torch.tensor(idx, device=dev); hh = [(k, h) for k, h in enumerate(hands) if len(h)]
        if hh:
            hk = torch.cat([torch.full((len(h),), k, device=dev) for k, h in hh]); hb = grown(torch.cat([h[:, :4] for _, h in hh]), .5); near = ((inter(grown(box, .25), hb) > 0) & ((ixt[hk][None] - fr[:, None]).abs() <= N)).any(1)
        close = near | (kd == PHONE) | (kd == CARD) | (kd == QR)
        far = (~close).nonzero()[:, 0]
        for i in far.split(256) if len(far) else []: self.shapes(M, fr[i], kd[i], box[i], Q[i])
        i = close.nonzero()[:, 0]; self.stats["close"] = self.stats.get("close", 0) + len(i); self.stats["all"] = self.stats.get("all", 0) + len(R)
        for j in i.split(48) if len(i) else []: self.closeup(nv12, v, M, fr[j], kd[j], box[j], Q[j], size[j], sure[j])

    def local(self, kd, box, Q, X, Y):
        """Analytic shapes on per-object pixel grids X, Y (N,h,w): soft-cornered ellipse for faces, quad for the rest."""
        c, r = (box[:, :2] + box[:, 2:]) / 2, ((box[:, 2:] - box[:, :2]) / 2).clamp_min(4); f = lambda t: t[:, None, None]
        cut = (box[:, 0] < .005 * self.vw) | (box[:, 1] < .005 * self.h) | (box[:, 2] > .995 * self.vw) | (box[:, 3] > .995 * self.h); p = f(torch.where(cut, 8., 2.6))      # a face cut by the picture edge fills its box: hardly rounded
        e = ((X - f(c[:, 0])) / f(r[:, 0])).abs() ** p + ((Y - f(c[:, 1])) / f(r[:, 1])).abs() ** p <= 1; m = torch.ones_like(e); o = torch.sign(((Q[:, 1] - Q[:, 0])[:, 0] * (Q[:, 3] - Q[:, 0])[:, 1] - (Q[:, 1] - Q[:, 0])[:, 1] * (Q[:, 3] - Q[:, 0])[:, 0]))
        for k in range(4):
            a, b = Q[:, k], Q[:, (k + 1) % 4]; d = b - a; m &= f(o) * (f(d[:, 0]) * (Y - f(a[:, 1])) - f(d[:, 1]) * (X - f(a[:, 0]))) / f(d.norm(dim=1).clamp_min(1)) >= -3       # 3 px of margin
        return torch.where(f(kd == FACE), e, m)

    def shapes(self, M, fr, kd, box, Q):
        S = self.MASK; _, MH, MW = M.shape; y, x = torch.meshgrid((torch.arange(MH, device=M.device) + .5) * S, (torch.arange(MW, device=M.device) + .5) * S, indexing="ij"); N = len(fr)
        m = self.local(kd, box, Q, x[None].expand(N, -1, -1), y[None].expand(N, -1, -1)); k, a, b = m.nonzero(as_tuple=True); M[fr[k], a, b] = True
        for i in (kd == FACE).nonzero()[:, 0].tolist():
            x0, y0, x1, y1 = (int(v) for v in (box[i] / S).tolist()); y0, x0 = max(0, y0 - 1), max(0, x0 - 1); y1, x1 = min(MH, y1 + 2), min(MW, x1 + 2)
            if y1 > y0 and x1 > x0: self.faces.append((int(fr[i]), y0, y1, x0, x1, m[i, y0:y1, x0:x1].clone()))

    def closeup(self, nv12, v, M, fr, kd, box, Q, size, sure):
        """Look again at full resolution around each object: hands and facial features by the person model, contours by SAM; then object minus hands."""
        S = self.sam.size; dev = self.dev; n = len(fr); H, W = self.h, self.vw; side = (size * 2.2).clamp(200, max(H, W)); c = (box[:, :2] + box[:, 2:]) / 2; org = c - side[:, None] / 2
        uf, inv = fr.unique(return_inverse=True); crops = torch.zeros(n, 3, 640, 640, device=dev, dtype=torch.half); lin = (torch.arange(640, device=dev) + .5) / 640
        for a in range(0, len(uf), 6):
            x = self.rgb(nv12, uf[a:a + 6].tolist(), v)
            for k in ((inv >= a) & (inv < a + 6)).nonzero()[:, 0]:
                s = float(side[k]); p = x[inv[k] - a][None]; z = 1
                while s / z > 1280: p = F.avg_pool2d(p, 2); z *= 2
                gx, gy = (org[k, 0] + lin * side[k]) / W * 2 - 1, (org[k, 1] + lin * side[k]) / H * 2 - 1; g = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], -1)[None]; crops[k] = F.grid_sample(p.float(), g, mode="bilinear", align_corners=False)[0].half()
        rs = [self.A(crops, .2), self.B(crops, .2)]; r = torch.cat(rs); one = (box - org.repeat(1, 2)) / side[:, None]; P = 5; pr = torch.zeros(n, P, 4, device=dev); pr[:, 0] = one.clamp(0, 1); use = torch.zeros(n, P, dtype=torch.bool, device=dev); parts = [None] * n; hs = torch.zeros(n, P, device=dev)
        for k in range(n):
            q = r[r[:, 0] == k]; h = q[q[:, 1] == 1][:, 2:7]; parts[k] = q[(q[:, 1] == 2) & (q[:, 6] > .45)][:, 2:7]
            f = q[q[:, 1] == 0][:, 2:7]; h = merge(h, .7) if len(h) else []
            if kd[k] == FACE:                                  # a weaker 'hand' that lies inside a face (this look or the first one) is a cheek, a chin or an ear
                f = torch.cat([f, torch.cat([one[k], sure[k:k + 1]])[None].to(f)])
                h = [b for b in h if not bool(((inter(b[None, :4], f[:, :4])[0] > .75 * area(b[None])) & (f[:, 4] > b[4])).any())]
                # and one that lies inside the face is only believed when both models see it
                both = lambda b: all(bool((inter(b[None, :4], z[:, :4])[0] / (area(b[None]) + area(z) - inter(b[None, :4], z[:, :4])[0]) > .4).any()) for z in [u[(u[:, 0] == k) & (u[:, 1] == 1)][:, 2:7] for u in rs]); pt = q[q[:, 1] == 2][:, 2:7]
                ear = lambda b: len(pt) and bool((inter(b[None, :4], pt[:, :4])[0] > .6 * area(pt)).any())      # an ear, eye, nose or mouth in it: no hand
                small = lambda b: float((b[2:4] - b[:2]).max()) < .35 * float((f[-1, 2:4] - f[-1, :2]).max())      # a hand in front of a head is nearer than it, so never tiny next to it: that is an ear
                h = [b for b in h if not (float(inter(b[None, :4], f[-1:, :4])[0, 0]) > .75 * float(area(b[None])[0]) and (not both(b) or ear(b) or small(b)))]
            # a small hand completely inside a phone is on its screen (camera, video call), whichever object's look finds it; a real one reaches over the edge
            ph = [(box[m] - org[k].repeat(2)) / side[k] for m in range(n) if kd[m] == PHONE and fr[m] == fr[k]]
            h = [b for b in h if not any(float(inter(b[None, :4], p[None])[0, 0]) > .95 * float(area(b[None, :4])[0]) and float(area(b[None, :4])[0]) < .3 * float(area(p[None])[0]) for p in ph)]
            for j, b in enumerate(h[:P - 1]): pr[k, j + 1] = b[:4]; use[k, j + 1] = True; hs[k, j + 1] = b[4]
        L = self.sam(F.interpolate(crops, size=(S, S), mode="bilinear", antialias=True, align_corners=False), pr); G = 160; L = F.interpolate(L, size=(G, G), mode="bilinear", align_corners=False); t = (torch.arange(G, device=dev) + .5) / G
        Y, X = torch.meshgrid(t, t, indexing="ij"); inb = lambda b, e: (X >= b[..., 0, None, None] - e) & (X <= b[..., 2, None, None] + e) & (Y >= b[..., 1, None, None] - e) & (Y <= b[..., 3, None, None] + e)
        item = (kd == PHONE) | (kd == CARD) | (kd == QR); hand = (L > 0) & inb(pr, .02) & use[..., None, None]
        hand &= ~item[:, None, None, None] | (L > L[:, :1]) | ~((L[:, :1] > 0) & inb(pr[:, :1], .01)); hand = hand.any(1); px = lambda a, o: a[None] * side[:, None, None] + o[:, None, None]; XX, YY = px(X, org[:, 0]), px(Y, org[:, 1]); shape = self.local(kd, box, Q, XX, YY); seg = (L[:, 0] > 0) & inb(pr[:, 0], .01); inside = inb(pr[:, 0], 0)
        fill = seg.sum((1, 2)) / inside.sum((1, 2)).clamp_min(1); vis = (inside & ~hand).sum((1, 2)).clamp_min(1); good = item & (fill > .3) & (((seg & ~hand).sum((1, 2)) / vis) > .3)
        seg = F.max_pool2d(seg[:, None].float(), 5, 1, 2)[:, 0] > 0; obj = torch.where(good[:, None, None], seg, torch.where(item[:, None, None], inside, shape))
        clean = F.max_pool2d(hand[:, None].float(), 3, 1, 1)[:, 0] > 0; out = obj & ~clean
        for k in (kd == FACE).nonzero()[:, 0].tolist():                                # an eye, nose or mouth is never uncovered by a wrong hand outline
            for b in parts[k]:
                w = inb(b[:4], .0) & inside[k]
                if float((w & hand[k]).sum()) > .5 * float(w.sum().clamp_min(1)):
                    out[k] |= w
                    if float(b[4]) > .6: self.note("face", int(fr[k]), v, box[k], b[4], "hand over face")
        # back onto the mask grid of the frame
        C = self.MASK; MH, MW = M.shape[1:]
        for k in range(n):
            x0, y0 = int(max(0, org[k, 0] // C)), int(max(0, org[k, 1] // C)); x1, y1 = int(min(MW, (org[k, 0] + side[k]) // C + 1)), int(min(MH, (org[k, 1] + side[k]) // C + 1))
            if x1 <= x0 or y1 <= y0: continue
            gx, gy = (((torch.arange(x0, x1, device=dev) + .5) * C - org[k, 0]) / side[k] * G).long().clamp(0, G - 1), (((torch.arange(y0, y1, device=dev) + .5) * C - org[k, 1]) / side[k] * G).long().clamp(0, G - 1); f = fr[k]
            self.free.append((int(f), y0, y1, x0, x1, clean[k][gy][:, gx] & ~out[k][gy][:, gx]))
            M[f, y0:y1, x0:x1] |= out[k][gy][:, gx]
            if kd[k] == FACE: self.faces.append((int(f), y0, y1, x0, x1, out[k][gy][:, gx]))
