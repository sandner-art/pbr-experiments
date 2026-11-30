"""Depth Anything 3 on an NVIDIA GPU -> scene-depth files the Unity generator reads (depth source "File").

    python da3_maps.py Assets/Backgrounds/forest.png                      # writes forest_da3.json, _da3_depth.f32, _da3_sky.f32
    python da3_maps.py Assets/Backgrounds --model depth-anything/DA3MONO-LARGE --fov-model depth-anything/DA3-BASE --png
    python da3_maps.py forest.png --onnx da3mono_large_504x280.onnx       # an exported model through ONNX Runtime (CUDA)
    python da3_maps.py --pairs jobs.txt                                   # image<TAB>output stem per line (the Unity button)

Per image <stem>.<ext> it writes, next to the image (or into --out-dir):
    <stem>_da3_depth.f32   float32 little-endian, row 0 = top, width x height of the network output
    <stem>_da3_sky.f32     the sky score (mono / metric models; sky where > 0.3)
    <stem>_da3.json        width, height, larger_is_farther, fov_v (radians, 0 = unknown), model, licence, timings
    <stem>_da3_near.png    with --png: 16-bit nearness preview (white = near), and _da3_sky.png
The generator resizes the depth to the map's resolution, redoes the official sky fill (sky = 99th-percentile depth),
and derives nearness, distance, sky, the ground plane and the height above it, depth edges and the broad shape.

The input is prepared exactly as the official code ("upper_bound_resize": longest side -> --process-res with cv2
INTER_AREA when shrinking / INTER_CUBIC when enlarging, each side rounded to the nearest multiple of 14, ImageNet
normalisation) and the network runs in bf16 / fp16 autocast like the official API. The official post-process
(sky fill) is left to the generator, so the raw depth and sky score are what get written.

Models (https://github.com/ByteDance-Seed/depth-anything-3): DA3MONO-LARGE (0.35 B, Apache-2.0, relative depth +
sky; the recommended one), DA3METRIC-LARGE (Apache-2.0, metric depth + sky), DA3-BASE / DA3-SMALL (Apache-2.0,
any-view: depth + camera, so they also give the field of view), DA3-LARGE / GIANT (-1.1) and NESTED (CC BY-NC 4.0,
non-commercial).

Needs PyTorch (the CUDA build for the GPU), numpy, omegaconf, einops, addict, safetensors, huggingface_hub, opencv-python
and pillow; `da3_setup.py` checks and installs them (the Unity window's "Set up Python" button runs it). The network
code itself is vendored in vendor/ (Apache-2.0). The weights download once into the Hugging Face cache.
`--selftest` builds the model and runs it once on a synthetic picture; `--onnx` needs onnxruntime(-gpu) instead.
"""
import argparse, glob, importlib.util, json, os, sys, time, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")     # Windows without developer mode: harmless, just noisy
warnings.filterwarnings("ignore", message=".*symlinks.*")

# module -> pip package
REQUIRED = [("numpy", "numpy"), ("torch", "torch"), ("omegaconf", "omegaconf"), ("einops", "einops"), ("addict", "addict"),
            ("safetensors", "safetensors"), ("huggingface_hub", "huggingface_hub"), ("cv2", "opencv-python-headless"),
            ("PIL", "pillow")]
REQUIRED_ONNX = [("numpy", "numpy"), ("onnxruntime", "onnxruntime-gpu"), ("cv2", "opencv-python-headless"), ("PIL", "pillow")]


def missing_modules(onnx=False):
    return [(m, p) for m, p in (REQUIRED_ONNX if onnx else REQUIRED) if importlib.util.find_spec(m) is None]


def require(onnx=False):
    miss = missing_modules(onnx)
    if miss:
        print("DA3_MISSING: " + " ".join(p for _, p in miss))
        print(f"This Python ({sys.executable}) lacks: {', '.join(p for _, p in miss)}. In Unity press 'Set up Python' in the "
              f"Depth section, or run: \"{sys.executable}\" \"{os.path.join(HERE, 'da3_setup.py')}\" --install", file=sys.stderr)
        sys.exit(3)


try:
    import numpy as np
except ImportError:
    require()


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PATCH = 14
EXTS = (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff", ".webp", ".psd", ".exr")
LICENCE = {"da3mono": "Apache-2.0", "da3metric": "Apache-2.0", "da3-base": "Apache-2.0", "da3-small": "Apache-2.0",
           "da3-large": "CC-BY-NC-4.0", "da3-giant": "CC-BY-NC-4.0", "da3nested": "CC-BY-NC-4.0"}


def licence_of(name):
    n = name.lower()
    for k, v in LICENCE.items():
        if k in n:
            return v
    return "see the model card"


# ------------------------------------------------------------------ preprocessing (official-equivalent)
def load_rgb(path):
    from PIL import Image
    im = Image.open(path)
    if im.mode in ("I;16", "I;16B", "I", "F"):
        a = np.asarray(im, np.float32)
        a = np.clip(a / max(float(a.max()), 1e-9) * 255, 0, 255).astype(np.uint8)
        return np.repeat(a[..., None], 3, 2)
    return np.asarray(im.convert("RGB"))


def _cv2_resize(arr, w, h, upscale):
    import cv2
    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_CUBIC if upscale else cv2.INTER_AREA)


def nearest_multiple(x, p=PATCH):
    down = (x // p) * p
    up = down + p
    return up if abs(up - x) <= abs(x - down) else down


def preprocess(rgb, process_res=504):
    """uint8 (H, W, 3) -> float32 (1, 3, h, w), ImageNet-normalised; as InputProcessor with upper_bound_resize."""
    h, w = rgb.shape[:2]
    if max(w, h) != process_res:
        s = process_res / float(max(w, h))
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        rgb = _cv2_resize(rgb, nw, nh, s > 1.0)
        h, w = nh, nw
    nw, nh = max(1, nearest_multiple(w)), max(1, nearest_multiple(h))
    if (nw, nh) != (w, h):
        rgb = _cv2_resize(rgb, nw, nh, nw > w or nh > h)
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].copy()


def preprocess_fixed(rgb, W, H):
    """For a fixed-size exported model: stretch to (W, H) with the same interpolation rule."""
    h, w = rgb.shape[:2]
    if (w, h) != (W, H):
        rgb = _cv2_resize(rgb, W, H, W > w or H > h)
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].copy()


# ------------------------------------------------------------------ runners
class TorchDA3:
    """The official network (backbone + head, + camera decoder for any-view models) on CUDA under autocast."""

    def __init__(self, model_id, device=None, precision="auto", arch=None, weights=None):
        import torch
        from da3_onnx import load_any, Da3Export
        self.torch = torch
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.dev.type == "cuda":
            print(f"device: {torch.cuda.get_device_name(self.dev)} (torch {torch.__version__}, CUDA {torch.version.cuda})", flush=True)
        else:
            print(f"WARNING: this Python's PyTorch ({torch.__version__}) has no CUDA, so DA3 runs on the CPU (slow). "
                  "'Set up Python' in the Unity window installs the CUDA build.", flush=True)
        if arch is None and weights is None:
            try:
                from huggingface_hub import try_to_load_from_cache
                if not isinstance(try_to_load_from_cache(model_id, "model.safetensors"), str):
                    n = model_id.lower()
                    size = ("4.6 GB" if "giant" in n else "0.5 GB" if "base" in n else "0.3 GB" if "small" in n else "1.3 GB")
                    print(f"downloading {model_id} (first run only, about {size})...", flush=True)
            except Exception:
                pass
        self.net = Da3Export(load_any(model_id, arch, weights)).to(self.dev).eval()
        self.name = arch or model_id
        if precision == "auto":
            precision = "bf16" if self.dev.type == "cuda" and torch.cuda.is_bf16_supported() else ("fp16" if self.dev.type == "cuda" else "fp32")
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[precision]
        self.precision = precision
        self.any_view = self.net.any_view

    def __call__(self, rgb, process_res):
        torch = self.torch
        x = torch.from_numpy(preprocess(rgb, process_res)).to(self.dev)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        with torch.no_grad():
            if self.dtype is not None:
                with torch.autocast(device_type=self.dev.type, dtype=self.dtype):
                    out = self.net(x)
            else:
                out = self.net(x)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t
        out = [o.float().cpu().numpy() for o in out]
        r = dict(depth=out[0][0, 0], seconds=dt)
        if self.any_view:
            r["conf"], r["fov"] = out[1][0, 0], out[2].reshape(-1)[:2]
        elif len(out) > 1:
            r["sky"] = out[1][0, 0]
        return r


class OnnxDA3:
    """A model exported by da3_onnx.py (fixed size), through ONNX Runtime with the CUDA provider when installed."""

    def __init__(self, path):
        import onnxruntime as ort
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(path, providers=prov)
        i = self.sess.get_inputs()[0]
        self.H, self.W = int(i.shape[2]), int(i.shape[3])
        self.outs = [o.name for o in self.sess.get_outputs()]
        self.name = os.path.basename(path)
        self.any_view = "fov" in self.outs
        self.precision = "fp32 (" + self.sess.get_providers()[0].replace("ExecutionProvider", "") + ")"

    def __call__(self, rgb, process_res):
        x = preprocess_fixed(rgb, self.W, self.H)
        t = time.time()
        got = dict(zip(self.outs, self.sess.run(None, {self.sess.get_inputs()[0].name: x})))
        r = dict(depth=got["depth"][0, 0], seconds=time.time() - t)
        if "sky" in got:
            r["sky"] = got["sky"][0, 0]
        if "fov" in got:
            r["fov"] = got["fov"].reshape(-1)[:2]
            r["conf"] = got.get("depth_conf", np.ones((1, 1) + r["depth"].shape))[0, 0]
        return r


# ------------------------------------------------------------------ output
def write_f32(path, a):
    np.ascontiguousarray(a, dtype="<f4").tofile(path)


def write_png16(path, a01):
    from PIL import Image
    Image.fromarray((np.clip(a01, 0, 1) * 65535 + 0.5).astype(np.uint16)).save(path)


def nearness_preview(depth, sky):
    d = depth.astype(np.float64).copy()
    if sky is not None:
        s = sky >= 0.3
        if s.sum() > 10 and (~s).sum() > 10:
            d[s] = np.percentile(d[~s], 99)
    n = 1.0 / np.maximum(d, max(1e-6, np.median(d) * 1e-4))
    lo, hi = np.percentile(n, 1), np.percentile(n, 99)
    return np.clip((n - lo) / max(hi - lo, 1e-12), 0, 1)


def process(path, runner, fov_runner, a, out_stem=None):
    rgb = load_rgb(path)
    r = runner(rgb, a.process_res)
    fov, fov_from = None, None
    if "fov" in r:
        fov, fov_from = r["fov"], runner.name
    elif fov_runner is not None:
        try:
            rf = fov_runner(rgb, a.fov_res)
            fov, fov_from = rf["fov"], fov_runner.name
        except Exception as e:
            print(f"WARNING: field-of-view estimate failed for {path} ({e}); left to the generator's setting.", flush=True)
    depth, sky = r["depth"].astype(np.float32), r.get("sky")
    h, w = depth.shape
    if out_stem:
        base = out_stem
        os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
    else:
        stem = os.path.splitext(os.path.basename(path))[0]
        out_dir = a.out_dir or os.path.dirname(os.path.abspath(path))
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, stem)
    write_f32(base + "_da3_depth.f32", depth)
    if sky is not None:
        write_f32(base + "_da3_sky.f32", sky.astype(np.float32))
    elif os.path.exists(base + "_da3_sky.f32"):
        os.remove(base + "_da3_sky.f32")                    # stale sky from an earlier mono run
    meta = dict(format="texturemapgen-da3", version=1, width=w, height=h, larger_is_farther=True,
                fov_v=float(fov[0]) if fov is not None else 0.0,
                fov_v_deg=float(np.degrees(fov[0])) if fov is not None else 0.0,
                fov_h_deg=float(np.degrees(fov[1])) if fov is not None else 0.0,
                model=runner.name, licence=licence_of(runner.name), fov_model=fov_from or "",
                precision=runner.precision, process_res=a.process_res, source_width=int(rgb.shape[1]),
                source_height=int(rgb.shape[0]), sky_fraction=float((sky > 0.3).mean()) if sky is not None else 0.0,
                seconds=round(float(r["seconds"]), 4))
    with open(base + "_da3.json", "w") as f:
        json.dump(meta, f, indent=1)
    if a.png:
        write_png16(base + "_da3_near.png", nearness_preview(depth, sky))
        if sky is not None:
            write_png16(base + "_da3_sky.png", np.clip(sky, 0, 1))
    return meta


def gather(inputs):
    out = []
    for p in inputs:
        if os.path.isdir(p):
            out += sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(EXTS) and "_da3_" not in f)
        else:
            out += sorted(glob.glob(p)) or [p]
    return out


def selftest(a):
    """Load the model (downloading it if needed) and run one 1280 x 720 synthetic picture; prints DA3_SELFTEST ok."""
    runner = OnnxDA3(a.onnx) if a.onnx else TorchDA3(a.model, a.device, a.precision, a.arch, a.weights)
    yy, xx = np.mgrid[0:720, 0:1280]
    rgb = np.stack([xx / 1280 * 255, yy / 720 * 255, 128 + 0 * xx], -1).astype(np.uint8)
    runner(rgb, a.process_res)                                   # warm-up (kernels, autotune)
    r = runner(rgb, a.process_res)
    vram = runner.torch.cuda.max_memory_allocated() / 2 ** 20 if isinstance(runner, TorchDA3) and runner.dev.type == "cuda" else 0
    dev = str(runner.dev) if isinstance(runner, TorchDA3) else runner.precision
    ok = np.isfinite(r["depth"]).all() and r["depth"].std() > 0
    print(f"DA3_SELFTEST {'ok' if ok else 'FAILED'} model={runner.name} device={dev} precision={runner.precision} "
          f"size={r['depth'].shape[1]}x{r['depth'].shape[0]} ms={r['seconds'] * 1000:.0f} vram_mb={vram:.0f}", flush=True)
    sys.exit(0 if ok else 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="images, folders or globs")
    ap.add_argument("--pairs", default=None, help="a text file of 'image<TAB>output stem' lines (what the Unity generator "
                    "passes: the stem is the texture's path without extension, the image may be a temporary PNG)")
    ap.add_argument("--model", default="depth-anything/DA3MONO-LARGE", help="Hugging Face id (official package)")
    ap.add_argument("--arch", default=None, help="config name to build without the API (with --weights)")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--onnx", default=None, help="run a model exported by da3_onnx.py instead (fixed size)")
    ap.add_argument("--fov-model", default="", help="any-view model for the field of view, e.g. depth-anything/DA3-BASE "
                    "(not needed for DA3-BASE / SMALL themselves; without it the generator uses its FOV setting)")
    ap.add_argument("--fov-onnx", default=None, help="exported any-view model for the field of view")
    ap.add_argument("--process-res", type=int, default=504, help="longest side seen by the network (504 = trained; "
                    "756 / 1008 give finer depth edges at some cost in global consistency)")
    ap.add_argument("--fov-res", type=int, default=504)
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=None, help="default: next to each image")
    ap.add_argument("--png", action="store_true", help="also write 16-bit previews")
    ap.add_argument("--selftest", action="store_true", help="build the model and run it once on a synthetic picture")
    a = ap.parse_args()
    require(onnx=bool(a.onnx))
    if a.selftest:
        return selftest(a)

    jobs = [(f, None) for f in gather(a.inputs)]
    if a.pairs:
        with open(a.pairs, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    img, _, stem = line.rstrip("\r\n").partition("\t")
                    jobs.append((img, stem or None))
    if not jobs:
        raise SystemExit("no images found")
    runner = OnnxDA3(a.onnx) if a.onnx else TorchDA3(a.model, a.device, a.precision, a.arch, a.weights)
    if licence_of(runner.name).startswith("CC-BY-NC"):
        print(f"NOTE: {runner.name} is CC BY-NC 4.0 (non-commercial) per the official model table.")
    fov_runner = None
    if not runner.any_view and (a.fov_onnx or a.fov_model):
        try:
            fov_runner = OnnxDA3(a.fov_onnx) if a.fov_onnx else TorchDA3(a.fov_model, a.device, a.precision)
        except Exception as e:                                   # the depth does not need it: go on without
            print(f"WARNING: the field-of-view model could not be loaded ({type(e).__name__}: {e}); "
                  "continuing without it (the generator uses its own field-of-view setting).", flush=True)
    peak = 0.0
    for i, (f, stem) in enumerate(jobs):
        m = process(f, runner, fov_runner, a, stem)
        if isinstance(runner, TorchDA3) and runner.dev.type == "cuda":
            peak = runner.torch.cuda.max_memory_allocated() / 2 ** 20
        fov = f", fov {m['fov_v_deg']:.1f} deg" if m["fov_v"] else ""
        print(f"[{i + 1}/{len(jobs)}] {stem or f}: {m['width']}x{m['height']} depth, sky {m['sky_fraction']:.0%}{fov}, "
              f"{m['seconds'] * 1000:.0f} ms" + (f", peak VRAM {peak:.0f} MB" if peak else ""), flush=True)


if __name__ == "__main__":
    main()
