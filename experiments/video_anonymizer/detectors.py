"""Face (YuNet, MIT), plate (YOLOv9, MIT) and text (PP-OCRv5 mobile, Apache-2.0) detectors, batched on the GPU.

ONNX graphs are made batchable and compiled to TensorRT fp16 engines. Every detector returns masks/boxes that
stay on the GPU; there is no per-box Python loop anywhere.
"""
import os
import torch, torch.nn.functional as F
import onnx, onnx.utils


def prepare(path, outputs=None, hw=None, fp16=False):
    """ONNX graph with a dynamic batch size, optionally cut at named tensors, resized and converted to fp16."""
    m = onnx.load(path)
    if outputs:
        m = onnx.utils.Extractor(onnx.shape_inference.infer_shapes(m)).extract_model([m.graph.input[0].name], outputs)
    del m.graph.value_info[:]
    x = m.graph.input[0].type.tensor_type.shape
    x.dim[0].dim_param = "N"
    if hw:
        x.dim[2].dim_value, x.dim[3].dim_value = hw
    for v in m.graph.output:                     # let the runtime infer output sizes
        v.type.tensor_type.ClearField("shape")
    init = {i.name: i for i in m.graph.initializer}
    for n in m.graph.node:                       # Reshape targets baked for batch 1 -> batch-agnostic
        if n.op_type == "Reshape" and n.input[1] in init:
            a = onnx.numpy_helper.to_array(init[n.input[1]]).copy()
            if len(a) and a[0] == 1:
                a[0] = 0
                name = n.input[1] + "_b"
                if name not in init:
                    t = onnx.numpy_helper.from_array(a, name)
                    m.graph.initializer.append(t); init[name] = t
                n.input[1] = name
    if fp16:
        from onnxconverter_common import float16
        import warnings; warnings.filterwarnings("ignore", module="onnxconverter_common")   # near-zero weights only
        m = float16.convert_float_to_float16(m, min_positive_val=6e-8, max_finite_val=65504.0, disable_shape_infer=True, keep_io_types=False)
    return m


def free_batch(path, precision):
    """Graph that already has a free batch size; to fp16 unless precision is fp32 (inputs and outputs stay fp32)."""
    m = onnx.load(path)
    if precision == "fp16":
        from onnxconverter_common import float16
        import warnings; warnings.filterwarnings("ignore", module="onnxconverter_common")
        for n in [n for n in m.graph.node if n.op_type == "Constant" and n.attribute[0].name == "value"]:      # constants as weights: the converter types those correctly
            t = onnx.TensorProto(); t.CopyFrom(n.attribute[0].t); t.name = n.output[0]; m.graph.initializer.append(t); m.graph.node.remove(n)
        names = [n.name for n in m.graph.node if not n.name.startswith(("/model/backbone", "/model/encoder"))]     # the decoder is sensitive: stays fp32
        blocked, init = set(names), {i.name: i for i in m.graph.initializer}; free = {x for n in m.graph.node if n.name not in blocked for x in n.input}
        for n in m.graph.node:                   # a weight used on both sides gets its own fp32 copy
            if n.name in blocked:
                for k, x in enumerate(n.input):
                    if x in init and x in free:
                        if x + "_fp32" not in init: t = onnx.TensorProto(); t.CopyFrom(init[x]); t.name = x + "_fp32"; m.graph.initializer.append(t); init[t.name] = t
                        n.input[k] = x + "_fp32"
        m = float16.convert_float_to_float16(onnx.shape_inference.infer_shapes(m), min_positive_val=6e-8, max_finite_val=65504.0, keep_io_types=True, node_block_list=names)
    return m


class TRT:
    """TensorRT fp16 engine, built once per GPU model and cached next to the ONNX file; torch tensors in and out."""
    MAXB = 24

    def __init__(self, path, dev, outputs=None, hw=None, raw=None):
        import tensorrt as trt
        self.trt, self.dev = trt, dev
        gpu = torch.cuda.get_device_name(dev).replace(" ", "")
        plan = f"{str(path)[:-5]}.{hw[0]}x{hw[1]}.{raw or ''}{gpu}.trt{trt.__version__}.plan"       # raw: "fp16"/"fp32" = batch size already free
        torch.cuda.set_device(dev)
        log = trt.Logger(trt.Logger.ERROR)
        if not os.path.exists(plan):
            net_onnx = (prepare(path, outputs, hw, fp16=True) if not raw else free_batch(path, raw)).SerializeToString()
            bld = trt.Builder(log); net = bld.create_network(); par = trt.OnnxParser(net, log)
            if not par.parse(net_onnx):
                raise RuntimeError("; ".join(str(par.get_error(i)) for i in range(par.num_errors)))
            cfg = bld.create_builder_config(); prof = bld.create_optimization_profile()
            f = lambda n: (n, 3, *hw)
            prof.set_shape(net.get_input(0).name, f(1), f(9), f(self.MAXB)); cfg.add_optimization_profile(prof)
            blob = bld.build_serialized_network(net, cfg)
            if blob is None:
                raise RuntimeError("TensorRT build failed")
            with open(plan + f".{os.getpid()}", "wb") as fh:
                fh.write(blob)
            os.replace(plan + f".{os.getpid()}", plan)
        with open(plan, "rb") as fh:
            self.eng = trt.Runtime(log).deserialize_cuda_engine(fh.read())
        self.ctx = self.eng.create_execution_context()
        n = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        self.inp = [x for x in n if self.eng.get_tensor_mode(x) == trt.TensorIOMode.INPUT][0]
        self.outs = [x for x in n if x != self.inp]

    def __call__(self, x):
        parts = [self.run(p) for p in x.split(self.MAXB)]
        return parts[0] if len(parts) == 1 else [torch.cat(o) for o in zip(*parts)]

    def run(self, x):
        c = self.ctx; ty = self.trt.DataType; x = (x.half() if self.eng.get_tensor_dtype(self.inp) == ty.HALF else x.float()).contiguous()
        c.set_input_shape(self.inp, tuple(x.shape)); c.set_tensor_address(self.inp, x.data_ptr()); res = []
        for o in self.outs:
            half = self.eng.get_tensor_dtype(o) == ty.HALF
            t = torch.empty(tuple(c.get_tensor_shape(o)), dtype=torch.half if half else torch.int64 if self.eng.get_tensor_dtype(o) == ty.INT64 else torch.float32, device=self.dev)
            c.set_tensor_address(o, t.data_ptr()); res.append(t)
        c.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return res


def grow(b, k, h, w, minpx=0):
    """Enlarge boxes (M,5: frame,x1,y1,x2,y2) by fraction k per side."""
    dw = (b[:, 3] - b[:, 1]) * k + minpx
    dh = (b[:, 4] - b[:, 2]) * k + minpx
    return torch.stack([b[:, 0], (b[:, 1] - dw).clamp(0, w), (b[:, 2] - dh).clamp(0, h),
                        (b[:, 3] + dw).clamp(0, w), (b[:, 4] + dh).clamp(0, h)], 1)


class Faces:
    """YuNet. Input BGR 0..255; anchor-free heads at strides 8/16/32."""
    def __init__(self, path, dev, size=(736, 1280), thr=0.35, tilt=False):
        self.tilt = tilt
        self.net = TRT(path, dev, hw=size); self.size, self.thr = size, thr
        n = self.net.outs                        # by name: engine output order is not guaranteed
        self.order = [n.index(f"{k}_{s}") for k in ("cls", "obj", "bbox") for s in (8, 16, 32)]

    def __call__(self, rgb):                     # (B,3,H,W) half, 0..255 -> (M,5) boxes in 0..1 units + frame
        out = [self.upright(rgb)]
        if self.tilt:                            # box (x,y) in the rotated image -> original coordinates
            f, x1, y1, x2, y2 = self.upright(rgb.rot90(2, (2, 3))).unbind(1)
            out.append(torch.stack([f, 1 - x2, 1 - y2, 1 - x1, 1 - y1], 1))
            f, x1, y1, x2, y2 = self.upright(rgb.rot90(1, (2, 3))).unbind(1)
            out.append(torch.stack([f, 1 - y2, x1, 1 - y1, x2], 1))
            f, x1, y1, x2, y2 = self.upright(rgb.rot90(3, (2, 3))).unbind(1)
            out.append(torch.stack([f, y1, 1 - x2, y2, 1 - x1], 1))
        return torch.cat(out)

    def upright(self, rgb):
        H, W = self.size
        x = F.interpolate(rgb, size=self.size, mode="bilinear", align_corners=False).flip(1)
        o = self.net(x); o = [o[i] for i in self.order]; out = []
        for i, s in enumerate((8, 16, 32)):
            cls, obj, bb = o[i].float(), o[3 + i].float(), o[6 + i].float()
            score = (cls.clamp(0, 1) * obj.clamp(0, 1)).sqrt()[..., 0]
            f, a = (score > self.thr).nonzero(as_tuple=True)
            p = bb[f, a]; gw = W // s
            cx, cy = ((a % gw) + p[:, 0]) * s / W, ((a // gw) + p[:, 1]) * s / H
            w, h = p[:, 2].exp() * s / W, p[:, 3].exp() * s / H
            out.append(torch.stack([f.float(), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1))
        return torch.cat(out)                    # overlapping hits are fine: they are unioned in the mask


class Text:
    """PP-OCRv5 mobile DB head -> probability map; the shrunken text cores are grown back with max-pooling."""
    def __init__(self, path, dev, size=(736, 1280), thr=0.3):
        self.net = TRT(path, dev, hw=size); self.size, self.thr = size, thr
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1).half()
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1).half()

    def __call__(self, rgb, out):                # -> (B,1,*out) float mask
        x = F.interpolate(rgb, size=self.size, mode="bilinear", align_corners=False) / 255
        p = self.net((x - self.mean) / self.std)
        p = p[0] if isinstance(p, (list, tuple)) else p
        m = F.adaptive_max_pool2d((p > self.thr).half(), out)[:, 0] > 0
        S = table(m); acc = window(S, 2) > 0
        for k in (1, 2, 4, 8, 14):               # cores at least 2k+1 thick are grown by ~2.6x their half height
            core = window(S, k) == window(None, k, m.shape, m.device)
            acc |= window(table(core), int(k + 2.6 * k + 2)) > 0
        return acc[:, None].half()


def table(m):
    """Summed-area table: afterwards any window sum costs four look-ups, whatever its size."""
    return F.pad(m.to(torch.int32).cumsum(1, dtype=torch.int32).cumsum(2, dtype=torch.int32), (1, 0, 1, 0))


def window(S, r, shape=None, dev=None):
    """Sum over (2r+1)^2 windows, cut off at the border; without a table: how many cells each window holds."""
    H, W = shape[1:] if S is None else (S.shape[1] - 1, S.shape[2] - 1); dev = dev or S.device
    y, x = torch.arange(H, device=dev), torch.arange(W, device=dev)
    y0, y1, x0, x1 = (y - r).clamp_min(0), (y + r + 1).clamp_max(H), (x - r).clamp_min(0), (x + r + 1).clamp_max(W)
    if S is None:
        return ((y1 - y0)[:, None] * (x1 - x0)[None])[None]
    d = S.index_select(1, y1) - S.index_select(1, y0)
    return d.index_select(2, x1) - d.index_select(2, x0)


class Plates:
    """YOLOv9 plate detector (fixed 608x608). The frame is covered by two overlapping square crops, so a plate keeps
    ~1.8x more pixels than with a letterboxed full frame."""
    def __init__(self, path, dev, thr=0.2):
        size = onnx.load(path).graph.input[0].type.tensor_type.shape.dim[2].dim_value
        self.net = TRT(path, dev, ["/model/model.22/Concat_5_output_0"], (size, size)); self.size, self.thr = size, thr

    def __call__(self, rgb):
        B, _, H, W = rgb.shape; S = min(H, W); z = self.size
        off = [(0, 0), (H - S, W - S)] if H != W else [(0, 0)]
        x = torch.cat([F.interpolate(rgb[:, :, y:y + S, x0:x0 + S], size=(z, z), mode="bilinear", align_corners=False) for y, x0 in off]) / 255
        o = self.net(x); o = (o[0] if isinstance(o, (list, tuple)) else o).float()      # (T*B, 5, A): cx cy w h score
        f, a = (o[:, 4] > self.thr).nonzero(as_tuple=True)
        p = o[f, :4, a] * (S / z); t = torch.tensor(off, device=rgb.device, dtype=torch.float32)[f // B]
        cx, cy = p[:, 0] + t[:, 1], p[:, 1] + t[:, 0]
        return torch.stack([(f % B).float(), (cx - p[:, 2] / 2) / W, (cy - p[:, 3] / 2) / H,
                            (cx + p[:, 2] / 2) / W, (cy + p[:, 3] / 2) / H, o[f, 4, a]], 1)


class Heads:
    """RTMO-m body pose (Apache-2.0): finds heads that show no usable face - from behind, above, tilted or in glare.
    The network runs as a TensorRT engine; its keypoint decoder (DCC) runs in torch on the detected people only."""
    CUT = ["y", "y.3", "onnx::Shape_1276", "onnx::Shape_1304"]   # person scores, boxes, pose features, point visibility for each anchor

    def __init__(self, path, dev, thr=0.3, vis=0.0, wide=True):
        size = (416, 640) if wide else (640, 640)
        path = self.crop(path, size[0]); self.net = TRT(path, dev, self.CUT, size); self.size, self.thr, self.vis = size, thr, vis
        n = self.net.outs; self.order = [n.index(c) for c in self.CUT]
        g = onnx.load(path).graph; c = {i.name: i for i in g.initializer}
        c.update({x.output[0]: x.attribute[0].t for x in g.node if x.op_type == "Constant"})
        t = lambda k: torch.from_numpy(onnx.numpy_helper.to_array(c[k]).copy()).to(dev)
        o = lambda k: t("onnx::" + k)
        self.prior = o("Gather_1305"); d = "head.dcc."
        self.w = dict(p=o("MatMul_2103"), pb=t(d + "pose_to_kpts.bias"), g=t(d + "gau.ln.g"), uv=o("MatMul_2109"),
                      a1=o("Mul_1690")[0], b1=o("Add_1692")[0], a2=o("Mul_1694")[0], b2=o("Add_1696")[0], out=o("MatMul_2110"),
                      res=t(d + "gau.res_scale.scale"), sx=o("Mul_1718")[0], sy=o("Mul_1731")[0], dim=o("Div_1740")[0],
                      x=o("MatMul_2111"), xb=t(d + "x_fc.bias"), y=o("MatMul_2112"), yb=t(d + "y_fc.bias"))

    @staticmethod
    def crop(path, H):
        """The exported graph is fixed to 640x640, a third of which is padding for wide video. Everything baked per anchor or
        per token is in row order, so a graph for the top H rows is the same graph with those tables cut short."""
        out = f"{str(path)[:-5]}-h{H}.onnx"
        if H == 640: return path
        if not os.path.exists(out):
            import numpy as np
            m = onnx.load(path); a, b = H // 16 * 40, H // 32 * 20; rows = np.r_[0:a, 1600:1600 + b]
            def cut(t):
                v = onnx.numpy_helper.to_array(t); d = list(v.shape)
                if 2000 in d: t.CopyFrom(onnx.numpy_helper.from_array(v.take(rows, d.index(2000)), t.name))
                elif d == [1, 400, 256]: t.CopyFrom(onnx.numpy_helper.from_array(v[:, :b], t.name))
            for t in m.graph.initializer: cut(t)
            for n in m.graph.node:
                if n.op_type == "Constant": cut(n.attribute[0].t)
            m.graph.input[0].type.tensor_type.shape.dim[2].dim_value = H
            onnx.save(m, out + f".{os.getpid()}"); os.replace(out + f".{os.getpid()}", out)
        return out

    def points(self, box, feat, prior):            # M people -> (M,17,2) keypoints in network pixels
        w = self.w; k = (feat @ w["p"] + w["pb"]).view(len(feat), 17, 128)
        n = k / (k.norm(dim=-1, keepdim=True) * 0.0883883461356163).clamp_min(1e-5) * w["g"]
        u, v, b = F.silu(n @ w["uv"]).split([256, 256, 128], -1)
        att = ((b * w["a1"] + w["b1"]) @ (b * w["a2"] + w["b2"]).transpose(1, 2) / 128 ** 0.5).relu().square()
        k = k * w["res"] + (u * (att @ v)) @ w["out"]
        mid, wh = (box[:, 2:] + box[:, :2]) / 2 - prior, (box[:, 2:] - box[:, :2]) * 1.25; r = []
        for i, (s, m, a) in enumerate((("sx", "x", "xb"), ("sy", "y", "yb"))):
            bins = w[s] * wh[:, i:i + 1] + mid[:, i:i + 1]; e = bins[..., None] / w["dim"]
            pe = torch.cat([e.cos(), e.sin()], -1) @ w[m] + w[a]
            r.append(((k @ pe.transpose(1, 2)).softmax(-1) * bins[:, None]).sum(-1) + prior[:, i:i + 1])
        return torch.stack(r, -1)

    def people(self, rgb):
        from torchvision.ops import batched_nms
        B, _, H, W = rgb.shape; zh, zw = self.size; s = min(zh / H, zw / W); h, w = round(H * s), round(W * s)
        x = rgb.new_full((B, 3, zh, zw), 114); x[:, :, :h, :w] = F.interpolate(rgb, size=(h, w), mode="bilinear", align_corners=False, antialias=False)
        o = self.net(x.flip(1)); sc, box, feat, vis = (o[i] for i in self.order)
        seen = vis[..., :5].amax(-1) >= self.vis    # at least one of nose, eyes, ears: drops bodies whose head is out of frame
        f, a = ((sc[..., 0] > self.thr) & seen).nonzero(as_tuple=True); sc, box, feat = sc[f, a, 0].float(), box[f, a].float(), feat[f, a].float()
        k = batched_nms(box, sc, f, 0.65)
        return f[k], sc[k], self.points(box[k], feat[k], self.prior[a[k]]), (w, h)

    def upside_down(self, rgb, thr=0.5):
        """Heads that hang into the picture from below: the wearer's own face, seen by a head-mounted camera."""
        keep, self.thr = self.thr, thr; b = self(rgb.rot90(2, (2, 3))); self.thr = keep
        return torch.stack([b[:, 0], 1 - b[:, 3], 1 - b[:, 4], 1 - b[:, 1], 1 - b[:, 2]], 1)

    def __call__(self, rgb):                       # (M,5): frame, x1, y1, x2, y2 in 0..1 units
        f, sc, p, (w, h) = self.people(rgb); q = p[:, :5]; c = q.mean(1)
        r = torch.maximum((q.amax(1) - q.amin(1)).amax(1) * 0.9, (p[:, 5] - p[:, 6]).norm(dim=1) * 0.35).clamp_min(5)
        return torch.stack([f.float(), (c[:, 0] - r) / w, (c[:, 1] - r) / h, (c[:, 0] + r) / w, (c[:, 1] + r) / h], 1)
