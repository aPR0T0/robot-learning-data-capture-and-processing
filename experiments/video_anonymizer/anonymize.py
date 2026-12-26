"""Fast video anonymizer: NVDEC -> batched detectors on every Nth frame -> irreversible blur on the GPU -> NVENC.

  python anonymize.py in.mp4 out.mp4 [--every 6] [--workers 0=auto]

The video is cut at keyframes; each worker (own process, own decoder + encoder session) takes the next piece.
Boxes found on frame k are applied to every frame between k-N and k+N, so nothing is exposed between detections.
"""
import argparse, collections, json, os, queue, subprocess, sys, tempfile, threading, time, traceback
from pathlib import Path


def sh(*a):
    return subprocess.run(a, check=True, capture_output=True, text=True).stdout


def probe(path):
    s = json.loads(sh("ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                      "stream=codec_name,width,height,r_frame_rate,nb_read_packets,pix_fmt", "-of", "json", str(path)))["streams"][0]
    n, d = map(int, s["r_frame_rate"].split("/"))
    return dict(codec=s["codec_name"], w=s["width"], h=s["height"], fps=n / d, rate=s["r_frame_rate"],
                frames=int(s["nb_read_packets"]), pix=s["pix_fmt"])


class Plane:                                   # what PyNvVideoCodec's encoder accepts for GPU NV12 input
    def __init__(self, t, shape, stride):
        self.__cuda_array_interface__ = dict(shape=shape, strides=stride, data=(t.data_ptr(), False),
                                             typestr="|u1", version=3)


class NV12:
    def __init__(self, t, w, h):               # t: (h*3/2, w) uint8 on the GPU
        self.t, self.w, self.h = t, w, h

    def cuda(self):
        return [Plane(self.t, (self.h, self.w, 1), (self.w, 1, 1)),
                Plane(self.t[self.h:], (self.h // 2, self.w // 2, 2), (self.w, 2, 1))]


def raster(boxes, B, H, W):
    """boxes (M,5: frame,x1,y1,x2,y2 in 0..1) -> (B,1,H,W) mask via a difference array: cost ignores box count."""
    import torch
    f = boxes[:, 0].long()
    x1, x2 = (boxes[:, 1] * W).floor().long().clamp(0, W), (boxes[:, 3] * W).ceil().long().clamp(0, W)
    y1, y2 = (boxes[:, 2] * H).floor().long().clamp(0, H), (boxes[:, 4] * H).ceil().long().clamp(0, H)
    d = torch.zeros(B, H + 1, W + 1, device=boxes.device, dtype=torch.int32)
    one = torch.ones_like(f, dtype=torch.int32)
    for yy, xx, s in ((y1, x1, 1), (y1, x2, -1), (y2, x1, -1), (y2, x2, 1)):
        d.index_put_((f, yy, xx), one * s, accumulate=True)
    return (d.cumsum(1).cumsum(2)[:, None, :H, :W] > 0).half()


def sweep(b, K):
    """Boxes per detection frame -> boxes per interval: each box, plus the hull to its nearest match in the next
    detection frame, so an object moving between two detections stays covered the whole way."""
    import torch
    own = [b[b[:, 0] < K - 1], b[b[:, 0] > 0] - b.new_tensor([1, 0, 0, 0, 0])]
    if len(b):
        c = torch.stack([(b[:, 1] + b[:, 3]) / 2, (b[:, 2] + b[:, 4]) / 2], 1)
        sz = torch.stack([b[:, 3] - b[:, 1], b[:, 4] - b[:, 2]], 1).clamp_min(1e-5)
        dist = ((c[:, None] - c[None]).abs() / torch.maximum(sz[:, None], sz[None])).amax(-1)
        ratio = (sz[:, None] / sz[None]).log().abs().amax(-1)
        dist = torch.where((b[None, :, 0] == b[:, None, 0] + 1) & (ratio < 0.9), dist, torch.inf)
        best, j = dist.min(1); k = best < 2.5
        p, q = b[k], b[j[k]]
        own.append(torch.cat([p[:, :1], torch.minimum(p[:, 1:3], q[:, 1:3]), torch.maximum(p[:, 3:], q[:, 3:])], 1))
    return torch.cat(own)


def destroy(nv12, mask, h, w, cell=96):
    """Blur that cannot be inverted, applied in place. nv12 (B,h*3/2,w) uint8, mask (B,1,mh,mw).

    Detail is averaged into 96 px cells, noised and rounded to a few grey levels BEFORE smoothing. A plain Gaussian
    can be inverted (Revelio 2025; blur invariants, IJCV 2023); here the information is gone and only looks blurred.
    """
    import torch, torch.nn.functional as F
    B, _, MH, MW = mask.shape; S = h // MH      # one mask cell = S x S luma pixels, S/2 x S/2 chroma pairs
    assert MH * S == h and MW * S == w and S % 2 == 0, "frame size must be a multiple of the mask cell"
    f, cy, cx = mask[:, 0].nonzero(as_tuple=True)

    def coarse(x, noise, levels):
        s = F.adaptive_avg_pool2d(x.half(), (max(1, h // cell), max(1, w // cell)))
        s = ((s + torch.randn_like(s) * noise) / 256 * levels).round() * (256 / levels)
        s = F.interpolate(s, size=(MH, MW), mode="bilinear", align_corners=False).clamp_(0, 255).to(torch.uint8)
        return s.permute(0, 2, 3, 1)[f, cy, cx]                                      # (cells, channels)

    uv = nv12[:, h:].view(B, MH, S // 2, MW, S // 2, 2)
    cu = coarse(nv12[:, h:].view(B, h // 2, w // 2, 2)[:, ::S // 2, ::S // 2].permute(0, 3, 1, 2), 2, 40)
    cl = coarse(nv12[:, None, :h:S, ::S], 8, 12)
    nv12[:, :h].view(B, MH, S, MW, S).permute(0, 1, 3, 2, 4)[f, cy, cx] = cl[:, :, None].expand(-1, S, S)
    uv.permute(0, 1, 3, 2, 4, 5)[f, cy, cx] = cu[:, None, None].expand(-1, S // 2, S // 2, 2)
    return nv12


def to_rgb(nv12, h, w, size):
    """NV12 -> RGB half 0..255 at detector size (BT.709 limited range)."""
    import torch, torch.nn.functional as F
    B = nv12.shape[0]
    y = F.interpolate(nv12[:, None, :h].half(), size=size, mode="bilinear", antialias=False)
    uv = nv12[:, h:].reshape(B, h // 2, w // 2, 2).permute(0, 3, 1, 2).half()
    uv = F.interpolate(uv, size=size, mode="bilinear") - 128
    y = (y - 16) * 1.164
    u, v = uv[:, :1], uv[:, 1:]
    return torch.cat([y + 1.793 * v, y - 0.213 * u - 0.533 * v, y + 2.112 * u], 1).clamp_(0, 255)


class Engine:
    MASK = 4                                   # mask resolution = frame / 4

    def __init__(self, a, h, w, dev):
        import torch, detectors as D
        self.a, self.h, self.w, self.dev, self.prev = a, h, w, dev, None
        self.V = 2 if w / h > 2.4 else 1       # side-by-side stereo rig: detect in each view separately
        if a.stills: a.every = a.text_every = 1
        self.every = a.every or (6 if self.V == 2 else 3)
        self.size = (736, 1280) if w / self.V >= h else (1280, 736)
        m = Path(a.models)
        self.face = D.Faces(m / "yunet.onnx", dev, self.size, a.face_thr or (0.6 if self.V == 2 else 0.35), a.tilt) if "face" in a.what else None
        self.plate = D.Plates(m / a.plate_model, dev, a.plate_thr) if "plate" in a.what else None
        self.head = D.Heads(m / "rtmo-m.onnx", dev, a.head_thr, a.head_vis, wide=w / self.V >= h * 1.5) if "head" in a.what else None
        ts = tuple(round(v * a.text_w / 1280 / 32) * 32 for v in self.size)
        self.text = D.Text(m / a.text_model, dev, ts, a.text_thr) if "text" in a.what else None

    def camera_path(self, y, s=8):
        """Cumulative camera translation (dx, dy in pixels) per frame, by phase correlation on 1/8-size luma."""
        import torch
        g = y[:, ::s, ::s].float(); H, W = g.shape[1:]
        win = torch.hann_window(H, device=g.device)[:, None] * torch.hann_window(W, device=g.device)[None]
        f = torch.fft.rfft2((g - g.mean((1, 2), keepdim=True)) * win)
        c = f[1:] * f[:-1].conj(); c = torch.fft.irfft2(c / (c.abs() + 1e-3), s=(H, W))
        k = c.flatten(1).argmax(1); dy, dx = k // W, k % W
        d = torch.stack([torch.where(dx > W // 2, dx - W, dx), torch.where(dy > H // 2, dy - H, dy)], 1).float() * s
        return torch.cat([d.new_zeros(1, 2), d.cumsum(0)])

    def carry(self, m, ks, ds):
        """For every frame the union of several masks m[k] (m: (N,H,W) uint8), each moved by its d (n,2) full-frame pixels."""
        import torch, torch.nn.functional as F
        _, H, W = m.shape; P = 1; R = W + 2 * P; m = F.pad(m, (P, P, P, P)).flatten()    # empty rim: read when outside
        ay, ax = torch.arange(H, device=m.device)[None], torch.arange(W, device=m.device)[None]; out = None
        for k, d in zip(ks, ds):
            d = (d / self.MASK).round().long()
            y = (ay - d[:, 1:] + P).clamp(0, H + 1); x = (ax - d[:, :1] + P).clamp(0, W + 1)
            g = m[((k[:, None] * (H + 2 * P) + y) * R)[:, :, None] + x[:, None]]
            out = g if out is None else out.bitwise_or_(g)
        return out

    def __call__(self, nv12, n):
        """nv12: n frames plus (usually) 1 look-ahead frame. Returns the n anonymized frames (changed in place)."""
        import torch, detectors as D
        views = nv12[:, :self.h].chunk(self.V, 2); paths = [self.camera_path(y) for y in views]
        # (detector, box margin, use every n-th detection frame). On egocentric video the head detector does the work, so
        # frontal faces and plates are looked for on every second one; `hold` carries them across the gap.
        k = 2 if self.V == 2 and self.head and not self.a.stills else 1
        own = (lambda x: self.head.upside_down(x, self.a.own_thr)) if self.V == 2 and self.head and self.a.own_thr < 1 else None
        dets = [d for d in ((self.head, 0.2, 1), (own, 0.2, k), (self.face, 0.25, k), (self.plate, 0.15, k)) if d[0]]
        if self.every == self.a.text_every:
            passes = [(dets, self.text, self.every)]
        else:
            passes = [(dets, None, self.every), ([], self.text, self.a.text_every)]
        rgb, mask = {}, None                   # frames converted once, shared by both passes
        for dets, text, N in passes:
            if dets or text:
                m = self.track(nv12, n, N, paths, rgb, dets, text)
                mask = m if mask is None else torch.maximum(mask, m)
        if self.a.mask_only:
            return mask
        return destroy(nv12[:n], mask, self.h, self.w)

    def track(self, nv12, n, N, paths, cache, dets, text):
        """Detect on every N-th frame and carry the result to all n frames. Each frame is covered by the detections of
        its `hold` neighbours on both sides, moved along with the camera, plus static hulls between the nearest two."""
        import torch, torch.nn.functional as F, detectors as D
        T, V, dev = nv12.shape[0], self.V, self.dev; idx = list(range(0, T, N))
        if idx[-1] != T - 1:
            idx.append(T - 1)
        K = len(idx); MH, MW = self.h // self.MASK, self.w // V // self.MASK; I = max(1, K - 1)
        new = [i for i in idx if i not in cache]
        if new:
            conv = torch.stack([to_rgb(v, self.h, self.w // V, self.size) for v in nv12[new].chunk(V, 2)], 1)
            cache.update(zip(new, conv))
        # views are stacked as extra "clips": rows 0..K-1 = left, K..2K-1 = right
        rgb = torch.stack([cache[i] for i in idx], 1).flatten(0, 1); at = between = None
        if dets:
            b = []
            for d, k, step in dets:
                use = torch.tensor([v * K + i for v in range(V) for i in sorted({*range(0, K, step), K - 1})], device=dev)
                x = D.grow(d(rgb if step == 1 else rgb[use]), k, 1, 1)
                if step > 1:
                    x[:, 0] = use[x[:, 0].long()].float()
                b.append(x)
            b = torch.cat(b)
            at = raster(b, V * K, MH, MW); view = b[:, 0] // K; q = b.clone(); q[:, 0] %= K
            between = torch.cat([raster(sweep(q[view == v], K), I, MH, MW) for v in range(V)]) if K > 1 else at
        if text:
            m = text(rgb, (MH, MW)); t = m.view(V, K, 1, MH, MW)
            g = torch.maximum(t[:, :-1], t[:, 1:]).reshape(V * I, 1, MH, MW) if K > 1 else m
            at, between = (m, g) if at is None else (torch.maximum(at, m), torch.maximum(between, g))
        if self.a.stills:                      # unrelated frames: each keeps exactly its own detections
            at = (F.max_pool2d(at, 5, 1, 2) > 0).half()
            return torch.cat([at[v * K:v * K + n] for v in range(V)], 3)
        ix = torch.tensor(idx, device=dev); fr = torch.arange(n, device=dev)
        which = (torch.searchsorted(ix, fr, right=True) - 1).clamp(0, I - 1)
        at = (F.max_pool2d(at, 5, 1, 2)[:, 0] > 0).byte(); between = between > 0; out = []       # 2 cells of slack
        for v, c in enumerate(paths):
            M = between[v * I + which]
            if K > 1:
                ks = [(which + o).clamp(0, K - 1) for o in range(1 - self.a.hold, self.a.hold + 1)]
                M = M | (self.carry(at, [v * K + k for k in ks], [c[fr] - c[ix[k]] for k in ks]) > 0)[:, None]
            out.append(M.half())
        return torch.cat(out, 3)


def worker(rank, gpu, a, meta, q, res, ready, go, end):
    import ctypes, signal; ctypes.CDLL(None).prctl(1, signal.SIGKILL)       # stop with the main program, also when that is killed
    import torch, PyNvVideoCodec as nvc, mp4
    torch.set_grad_enabled(False); torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda", gpu); torch.cuda.set_device(dev)
    h, w, B = meta["h"], meta["w"], a.batch
    if a.mode == "precise":
        import precise; eng = precise.Engine(a, h, w, dev)
    else:
        eng = Engine(a, h, w, dev)
    buf = torch.zeros(B + 1, h * 3 // 2, w, dtype=torch.uint8, device=dev)
    for _ in range(1 if a.mode == "precise" else 3):
        eng(buf, B)

    # Three stages run at the same time, each on its own CUDA stream, passing whole batches along:
    # decode (thread) -> detect and blur (this thread) -> encode (thread). Buffers circulate through `free`.
    sd, se = torch.cuda.Stream(dev), torch.cuda.Stream(dev)
    free, todo, ready_out = queue.Queue(), queue.Queue(), queue.Queue()
    free.put(buf)
    for _ in range(a.buffers - 1):
        free.put(torch.zeros_like(buf))
    dec = nvc.CreateDecoder(gpuid=gpu, codec=nvc.CreateDemuxer(str(a.src)).GetNvCodecId(), cudacontext=0,
                            cudastream=sd.cuda_stream, usedevicememory=True)
    enc = nvc.CreateEncoder(w, h, "NV12", False, gpu_id=gpu, codec=a.codec, preset="P1", tuning_info="low_latency",
                            rc="constqp", constqp=a.qp, gop=60, bf=0)      # opened before the clock: takes about a second

    def guard(f):
        def run():
            try:
                torch.set_grad_enabled(False); torch.cuda.set_device(dev); f()
            except BaseException:
                traceback.print_exc(); sys.stderr.flush(); os._exit(1)      # main() notices and stops
        t = threading.Thread(target=run, daemon=True); t.start(); return t

    def decode():
        with torch.cuda.stream(sd):
            while (job := q.get()) is not None:
                i, src = job; b = free.get(); cnt = 0; first = True
                for pkt in nvc.CreateDemuxer(str(src)):
                    for fr in dec.Decode(pkt):
                        b[cnt].copy_(torch.from_dlpack(fr).view(h * 3 // 2, w)); cnt += 1
                        if cnt == B + 1:                                   # the last frame is look-ahead: it opens the next batch
                            nb = free.get(); nb[0].copy_(b[B]); sd.synchronize()
                            todo.put((i, b, cnt, B, first, False)); b, cnt, first = nb, 1, False
                sd.synchronize(); os.unlink(src); todo.put((i, b, cnt, cnt, first, True))
        todo.put(None)

    def encode():
        fd = os.open(a.dst, os.O_WRONLY); pending = collections.deque()       # piece of every frame inside the encoder
        got, left, closed = {}, {}, set()

        def finish(j):                         # piece complete: straight into the output file
            if j in closed and left[j] == 0:
                g = got.pop(j); closed.remove(j); idr = g[0][3] if g else b""
                off = mp4.append(fd, end, b"".join(x[0] for x in g))
                res.put((j, off, [len(x[0]) for x in g], [x[1] for x in g], g[0][2] if g else [], idr if j == 0 else b""))

        def emit(pkts):
            for p in pkts:
                j = pending.popleft(); raw = bytes(p["data"])
                got[j].append((*mp4.sample(raw, a.codec), raw if j == 0 and not got[j] else b"")); left[j] -= 1; finish(j)
        with torch.cuda.stream(se):
            while (x := ready_out.get()) is not None:
                i, b, n, first, last = x
                if first:
                    got[i] = []; left[i] = 0
                for k in range(n):
                    pending.append(i); left[i] += 1; fr = NV12(b[k], w, h)
                    emit(enc.Encode(fr, 2 | 4) if first and k == 0 else enc.Encode(fr))      # 2|4: IDR with SPS/PPS
                free.put(b)
                if last:
                    closed.add(i); finish(i)
            emit(enc.EndEncode())

    torch.cuda.synchronize(); ready.put(rank); go.wait(); notes = []; at = 0
    threads = [guard(decode), guard(encode)]
    while (x := todo.get()) is not None:
        i, b, cnt, n, first, last = x; at = 0 if first else at
        if n:
            if a.mode == "precise": eng.review = []; eng.fresh = first          # a new piece knows nothing of the one before
            eng(b[:cnt], n); torch.cuda.synchronize()                      # changes the frames in place
            for z in getattr(eng, "review", []): notes.append(dict(z, piece=i, frame=z["frame"] + at))
        at += n
        ready_out.put((i, b, n, first, last))
    ready_out.put(None)
    [t.join() for t in threads]
    if a.mode == "precise":
        Path(f"{a.notes}/{rank}.json").write_text(json.dumps(notes))


def merge_notes(rev, fps, gap=1.5):
    """The same thing seen again within `gap` seconds becomes one entry with a time range and its highest score."""
    out, live = [], []
    for z in rev:
        t = z["frame"] / fps; x0, y0, x1, y1 = z["box"]; hit = None; live = [e for e in live if t - e["to_s"] <= gap]
        for e in live:
            a0, b0, a1, b1 = e["box"]
            if e["kind"] == z["kind"] and e["view"] == z["view"] and min(x1, a1) > max(x0, a0) and min(y1, b1) > max(y0, b0): hit = e; break
        if hit is None:
            hit = dict(kind=z["kind"], why=z["why"], view=z["view"], from_s=round(t, 2), to_s=round(t, 2), frame=z["frame"], score=z["score"], box=z["box"]); out.append(hit); live.append(hit)
        hit["to_s"] = round(t, 2)
        if z["score"] > hit["score"]: hit.update(score=z["score"], frame=z["frame"], why=z["why"])
        hit["box"] = z["box"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src"); p.add_argument("dst")
    p.add_argument("--what", default="face,head,plate,text"); p.add_argument("--every", type=int, default=None, help="look for heads, faces and plates on every Nth frame: default 3, stereo egocentric 6")
    p.add_argument("--text-every", type=int, default=6, help="same for text (the slowest detector)")
    p.add_argument("--hold", type=int, default=2, help="detections carried from each side of a frame")
    p.add_argument("--stills", action="store_true", help="input holds only keyframes (see keyframes.sh): detect on every frame, carry nothing between frames")
    p.add_argument("--buffers", type=int, default=3, help="frame batches in flight per worker")
    p.add_argument("--batch", type=int, default=120); p.add_argument("--workers", type=int, default=None, help="per GPU: default 2 (precise) or 4 (wide)")
    p.add_argument("--codec", default="h264", choices=["h264", "hevc"]); p.add_argument("--qp", type=int, default=24)
    p.add_argument("--face-thr", type=float, default=None, help="default 0.35; 0.6 on stereo egocentric video, where the head detector does the work"); p.add_argument("--head-thr", type=float, default=0.3); p.add_argument("--own-thr", type=float, default=0.5, help="wearer's own face, upside down (stereo egocentric video only); 1 = off"); p.add_argument("--head-vis", type=float, default=0.1); p.add_argument("--plate-thr", type=float, default=0.2)
    p.add_argument("--text-thr", type=float, default=0.3); p.add_argument("--plate-model", default="plate_t640.onnx")
    p.add_argument("--text-model", default="text_v5m.onnx")
    p.add_argument("--text-w", type=int, default=1280, help="text detector width; 960 is faster, 1280 finds smaller text")
    p.add_argument("--models", default=str(Path(__file__).parent / "models")); p.add_argument("--seg", type=float, default=8, help="piece length in seconds")
    p.add_argument("--tilt", action="store_true", help="also look for faces at 90/180/270 degrees (head-mounted cameras)")
    p.add_argument("--mask-only", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--mode", default="precise", choices=["precise", "wide"], help="precise: tight contours, hands never covered, numbers read; wide: the older, faster version that blurs whole heads and all text")
    p.add_argument("--face-thr2", type=float, default=0.25); p.add_argument("--phone-thr", type=float, default=0.4); p.add_argument("--qr-thr", type=float, default=0.4); p.add_argument("--card-thr", type=float, default=0.4)
    p.add_argument("--review-thr", type=float, default=0.2, help="weaker guesses than this are not put on the review list")
    a = p.parse_args()
    import torch, torch.multiprocessing as mp
    mp.set_start_method("spawn")
    meta = probe(a.src); a.workers = a.workers or (2 if a.mode == "precise" else 4); a.full_range = meta["pix"] == "yuvj420p"; a.notes = tempfile.mkdtemp(); G = torch.cuda.device_count(); n = G * a.workers
    assert meta["pix"] in ("yuv420p", "yuvj420p"), f"8-bit 4:2:0 only, got {meta['pix']}"
    import mp4
    final, a.dst = a.dst, a.dst + ".part"; fd = os.open(a.dst, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644); end = mp.Value("Q", mp4.START)
    q, res, ready, go = mp.Queue(), mp.Queue(), mp.Queue(), mp.Event()
    ps = [mp.Process(target=worker, args=(r, r % G, a, meta, q, res, ready, go, end), daemon=True) for r in range(n)]
    [x.start() for x in ps]

    def get(qq):
        while True:
            try:
                return qq.get(timeout=2)
            except Exception:
                if any(x.exitcode not in (None, 0) for x in ps):
                    sys.exit("a worker died")
    [get(ready) for _ in ps]
    go.set(); t0 = time.perf_counter()          # models are warm: from here on everything is counted
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        lst = Path(tmp) / "list.csv"; lst.touch()
        cut = subprocess.Popen(["ffmpeg", "-v", "error", "-i", a.src, "-map", "0:v:0", "-c", "copy", "-f", "segment",
                                "-segment_time", str(a.seg), "-reset_timestamps", "1", "-segment_list", str(lst),
                                "-segment_list_type", "csv", "-segment_list_flags", "live", f"{tmp}/%06d.mkv"])
        sent = done = 0; have = {}; cutting = True
        while cutting or len(have) < sent:
            if cutting:                        # hand out pieces as soon as each is complete on disk
                cutting = cut.poll() is None
                names = [x.split(",")[0] for x in lst.read_text().splitlines() if x.endswith(tuple("0123456789"))]
                for x in names[sent:]:
                    q.put((sent, Path(tmp) / x)); sent += 1
                if not cutting:
                    assert cut.returncode == 0, "cutting failed"
                    [q.put(None) for _ in ps]; t1 = time.perf_counter()
            try:
                i, *piece = res.get(timeout=0.02); have[i] = piece; done += len(piece[1])
            except queue.Empty:
                if any(x.exitcode not in (None, 0) for x in ps):
                    sys.exit("a worker died")
        t2 = time.perf_counter()
    # audio and metadata (voices, GPS) are never copied: the file is written from scratch
    pieces = [have[i] for i in range(sent) if have[i][1]]; hdr = pieces[0][3]
    assert all(x[3] == hdr for x in pieces), "encoders disagree on their settings"
    if meta["pix"] == "yuvj420p":
        hdr = mp4.full_range(hdr, a.codec, have[0][4])
    mp4.finish(fd, end.value, pieces, hdr, a.codec, meta["w"], meta["h"], meta["rate"])
    os.close(fd); os.replace(a.dst, final)     # a half-written file never carries the final name
    t3 = time.perf_counter(); dur = meta["frames"] / meta["fps"]
    print(json.dumps(dict(gpus=G, workers=n, frames_in=meta["frames"], frames_out=done, res=f"{meta['w']}x{meta['h']}",
        fps=round(meta["fps"], 2), video_s=round(dur, 1), cut_done_s=round(t1 - t0, 2), gpu_done_s=round(t2 - t0, 2), total_s=round(t3 - t0, 2), proc_fps=round(done / (t3 - t0)),
        x_realtime=round(dur / (t3 - t0), 1))))
    if a.mode == "precise":                    # what a person must look at before this file is released
        [x.join(60) for x in ps]; start = [0]
        for i in range(sent): start.append(start[-1] + len(have[i][1]))
        rev = sorted((dict(z, frame=start[z["piece"]] + z["frame"]) for f in Path(a.notes).glob("*.json") for z in json.loads(f.read_text())), key=lambda z: z["frame"])
        rev = merge_notes(rev, meta["fps"])
        n = len(list(Path(a.notes).glob("*.json"))); assert n == len(ps), f"review notes of {len(ps) - n} workers are missing"
        Path(final + ".review.json").write_text(json.dumps(dict(video=final, status="NEEDS REVIEW" if rev else "clear", entries=rev), indent=1)); print("review entries:", len(rev), dict(collections.Counter(z["kind"] for z in rev)))
    if done != meta["frames"]:
        sys.exit(f"frame count mismatch: {meta['frames']} in, {done} out")


if __name__ == "__main__":
    main()
