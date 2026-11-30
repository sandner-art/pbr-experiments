"""
Optional external baselines, scored with the same protocol (evaluate.py --methods ext:<spec>).

  ext:deepbump:<path to deepbump256.onnx>       DeepBump colour->normals (GPL-3.0; download the ONNX yourself)
  ext:marigold[:<hf model id>]                  Marigold normals through diffusers (default prs-eth/marigold-normals-v1-1)
  ext:stablenormal[:<hub entry>]                StableNormal through torch.hub (default StableNormal_turbo)
  ext:onnx-normal:<path>                        any ONNX image->normal model, input (1,3,H,W) 0..1

Each spec takes options after "?", e.g.  ext:marigold?flipy=1&res=768
  flipx / flipy   flip that normal component (convention); find the right setting with --calibrate
  res             longest side the model runs at (the result is resized back)
  tile            ONNX models: tile size (with 1/4 overlap and feathered blending), 0 = whole image
  gray            ONNX models: feed a 1-channel grey image

These models are not included and were not run while preparing this kit (their weights download from
Hugging Face / GitHub, which the preparation machine could not reach). Run the calibration first:

  python baselines.py --calibrate "ext:marigold" --val "data/val_synth/shard_*"

It prints the error for each of the four sign conventions on validation images; use the best one.
"""
import argparse, sys
import numpy as np
from PIL import Image

from methods import normal_to_slopes, robust_clip


def _opts(spec):
    base, _, q = spec.partition("?")
    o = {}
    for kv in filter(None, q.split("&")):
        k, _, v = kv.partition("=")
        o[k] = v
    return base, o


def _resize_normal(n, H, W):
    if n.shape[:2] == (H, W):
        return n
    out = np.stack([np.asarray(Image.fromarray(n[..., c].astype(np.float32), "F").resize((W, H), Image.BILINEAR)) for c in range(3)], -1)
    return out / (np.linalg.norm(out, axis=-1, keepdims=True) + 1e-8)


def _finish(n, o, H, W):
    n = np.asarray(n, np.float32)
    if n.min() >= 0:                       # stored as 0..1
        n = n * 2 - 1
    if o.get("flipx") == "1":
        n[..., 0] *= -1
    if o.get("flipy") == "1":
        n[..., 1] *= -1
    n[..., 2] = np.abs(n[..., 2])          # facing the viewer
    n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8)
    n = _resize_normal(n, H, W)
    return dict(raw_normal=n, slopes=robust_clip(*normal_to_slopes(n)))


def _scaled(img, res):
    H, W = img.shape[:2]
    if not res or max(H, W) == res:
        return img
    k = res / max(H, W)
    return np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize((max(8, round(W * k)), max(8, round(H * k))), Image.BICUBIC)).astype(np.float32) / 255


class OnnxNormal:
    def __init__(self, path, o):
        import onnxruntime as ort
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
        self.s = ort.InferenceSession(path, providers=prov)
        self.inp = self.s.get_inputs()[0].name
        self.o = o
        self.tile = int(o.get("tile", 256 if "deepbump" in path.lower() else 0))
        self.gray = o.get("gray", "1" if "deepbump" in path.lower() else "0") == "1"

    def run(self, x):
        y = self.s.run(None, {self.inp: x[None].astype(np.float32)})[0][0]
        return y.transpose(1, 2, 0)

    def __call__(self, img):
        H, W = img.shape[:2]
        im = _scaled(img, int(self.o.get("res", 0)))
        x = (im.mean(-1, keepdims=True) if self.gray else im).transpose(2, 0, 1)
        h, w = x.shape[1:]
        T = self.tile
        if not T:
            return _finish(self.run(x), self.o, H, W)
        step = T * 3 // 4
        pad_h, pad_w = (-(h - T) % step) if h > T else T - h, (-(w - T) % step) if w > T else T - w
        xp = np.pad(x, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
        acc = np.zeros(xp.shape[1:] + (3,), np.float32)
        wsum = np.zeros(xp.shape[1:] + (1,), np.float32)
        ramp = np.minimum(np.arange(T) + 1, T - np.arange(T)).astype(np.float32)
        win = np.minimum(ramp[:, None], ramp[None, :])[..., None]
        for y0 in range(0, xp.shape[1] - T + 1, step):
            for x0 in range(0, xp.shape[2] - T + 1, step):
                n = self.run(xp[:, y0:y0 + T, x0:x0 + T])
                if n.min() >= 0:
                    n = n * 2 - 1
                acc[y0:y0 + T, x0:x0 + T] += n * win
                wsum[y0:y0 + T, x0:x0 + T] += win
        return _finish((acc / np.maximum(wsum, 1e-6))[:h, :w], dict(self.o, **{}), H, W)


class Marigold:
    def __init__(self, model_id, o):
        import torch
        from diffusers import MarigoldNormalsPipeline
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.p = MarigoldNormalsPipeline.from_pretrained(model_id, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
        self.o = o

    def __call__(self, img):
        H, W = img.shape[:2]
        im = Image.fromarray((_scaled(img, int(self.o.get("res", 768))) * 255).astype(np.uint8))
        out = self.p(im)
        n = np.asarray(out.prediction)[0]           # (h, w, 3) in -1..1
        return _finish(n, self.o, H, W)


class StableNormal:
    def __init__(self, entry, o):
        import torch
        self.p = torch.hub.load("Stable-X/StableNormal", entry, trust_repo=True)
        self.o = o

    def __call__(self, img):
        H, W = img.shape[:2]
        im = Image.fromarray((_scaled(img, int(self.o.get("res", 768))) * 255).astype(np.uint8))
        out = self.p(im)
        n = np.asarray(out).astype(np.float32) / 255.0
        return _finish(n, self.o, H, W)


def make(spec):
    base, o = _opts(spec)
    name, _, arg = base.partition(":")
    if name in ("deepbump", "onnx-normal"):
        if not arg:
            raise SystemExit(f"ext:{name} needs the path of the .onnx model")
        return OnnxNormal(arg, o)
    if name == "marigold":
        return Marigold(arg or "prs-eth/marigold-normals-v1-1", o)
    if name == "stablenormal":
        return StableNormal(arg or "StableNormal_turbo", o)
    raise SystemExit(f"unknown external baseline {name}")


def calibrate(spec, val, n=8):
    from data import Shards
    from evaluate import ang_err
    base = spec[4:] if spec.startswith("ext:") else spec
    f = make(base)
    s = Shards(val, limit=n)
    errs = {v: [] for v in ("none", "flipx", "flipy", "flipx+flipy")}
    for j in range(len(s)):
        smp = s.sample(j)
        n0 = f(smp["render"])["raw_normal"]
        for v in errs:
            m = n0.copy()
            if "flipx" in v:
                m[..., 0] *= -1
            if "flipy" in v:
                m[..., 1] *= -1
            errs[v].append(ang_err(m, smp["normal"]).mean())
    for v, e in errs.items():
        print(f"{v:12s} mean error {np.mean(e):6.2f} deg")
    best = min(errs, key=lambda v: np.mean(errs[v]))
    print("best:", best, "-> add", "?" + "&".join(f"{x}=1" for x in best.split("+")) if best != "none" else "nothing")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    calibrate(a.calibrate, a.val, a.n)
