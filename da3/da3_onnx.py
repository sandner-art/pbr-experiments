"""Depth Anything 3 -> ONNX for the Unity generator (Sentis), at a fixed input size.

    python da3/da3_onnx.py --model depth-anything/DA3MONO-LARGE --size 504x280 --out da3mono_large_504x280.onnx
    python da3/da3_onnx.py --model depth-anything/DA3-BASE --size 504x280 --out da3_base_504x280.onnx

Uses the Depth Anything 3 network code vendored in vendor/ (Apache-2.0, see vendor/NOTICE.md) and downloads the
weights from Hugging Face; --arch <config> --weights <model.safetensors> builds from local files instead.
The exported graph is only the network: the image goes in already resized and ImageNet-normalised
(1, 3, H, W), and out come
    depth  (1, 1, H, W)  up-to-scale depth, larger = farther (exp of the head)
    sky    (1, 1, H, W)  mono / metric models: sky score (sky where > 0.3, as the official post-process)
    depth_conf (1, 1, H, W) and fov (1, 2) = (vertical, horizontal) field of view in radians: any-view models.
The official mono post-process (sky pixels set to the 99th-percentile depth) is redone by the Unity generator, because
torch.quantile and random sampling don't export. The size is fixed: the position-embedding interpolation is then
constant-folded and no bicubic Resize is left in the graph (Sentis documents limits on cubic Resize).
Licences: DA3MONO-LARGE, DA3METRIC-LARGE, DA3-BASE, DA3-SMALL are Apache-2.0; DA3-LARGE / GIANT (also -1.1) are
CC BY-NC 4.0 per the official model table (non-commercial)."""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn as nn

NONCOMMERCIAL = ("da3-large", "da3-giant", "da3nested")


def _cartesian_prod(*ts):
    """torch.cartesian_prod for 1-D tensors, as meshgrid + stack (the RoPE positions; cartesian_prod has no ONNX export)."""
    if len(ts) == 1:
        return ts[0]
    g = torch.meshgrid(*ts, indexing="ij")
    return torch.stack([t.reshape(-1) for t in g], dim=-1)


torch.cartesian_prod = _cartesian_prod


class Da3Export(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.any_view = getattr(net, "cam_dec", None) is not None

    def forward(self, image):
        H, W = image.shape[-2], image.shape[-1]
        feats, _ = self.net.backbone(image[:, None], cam_token=None, export_feat_layers=[], ref_view_strategy="first")
        out = self.net.head(feats, H, W, patch_start_idx=0)
        depth = out["depth"].reshape(1, 1, H, W)
        if self.any_view:
            pose = self.net.cam_dec(feats[-1][1])                     # (1, 1, 9): T, quat, fov_h, fov_w
            return depth, out["depth_conf"].reshape(1, 1, H, W), pose[..., 7:9].reshape(1, 2)
        if "sky" in out:
            return depth, out["sky"].reshape(1, 1, H, W)
        return (depth,)


def output_names(m):
    if m.any_view:
        return ["depth", "depth_conf", "fov"]
    return ["depth", "sky"] if "sky" in m.net.head.__dict__.get("_modules", {}) or getattr(m.net.head, "use_sky_head", False) else ["depth"]


VENDOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor")


def _package():
    """The Depth Anything 3 code: the vendored copy beside this file (the tested version), or an installed
    depth_anything_3 when DA3_USE_INSTALLED=1 or the copy is missing."""
    if os.environ.get("DA3_USE_INSTALLED") != "1" and os.path.isdir(os.path.join(VENDOR, "depth_anything_3")):
        if VENDOR not in sys.path:
            sys.path.insert(0, VENDOR)
    import depth_anything_3
    return depth_anything_3


def config_for(model_id):
    """Hugging Face id -> official config name (depth-anything/DA3MONO-LARGE -> da3mono-large)."""
    return model_id.split("/")[-1].lower().replace("-1.1", "")


def load(arch, weights=None):
    """The network (DepthAnything3Net) built from an official config, with weights from a model.safetensors."""
    pkg = _package()
    from omegaconf import OmegaConf
    from depth_anything_3.cfg import create_object
    cfg_path = os.path.join(list(pkg.__path__)[0], "configs", arch + ".yaml")
    if not os.path.exists(cfg_path):
        raise SystemExit(f"unknown model config '{arch}' (have: " +
                         ", ".join(sorted(f[:-5] for f in os.listdir(os.path.dirname(cfg_path)) if f.endswith(".yaml"))) + ")")
    net = create_object(OmegaConf.load(cfg_path)).eval()
    if weights:
        from safetensors.torch import load_file
        raw = load_file(weights)
        strip = lambda sd: {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
        # Hugging Face checkpoints hold the API wrapper's state dict ("model.*"); training checkpoints need the
        # official key conversion. Use whichever matches the network.
        cands = [("as published", strip(raw))]
        try:
            from depth_anything_3.utils.model_loading import convert_general_state_dict
            cands.append(("converted", strip(convert_general_state_dict(dict(raw)))))
        except ImportError:
            pass
        own = set(net.state_dict().keys())
        name, sd = min(cands, key=lambda c: len(own - set(c[1])) + len(set(c[1]) - own))
        missing, unexpected = net.load_state_dict(sd, strict=False)
        # tied parameters (the DualDPT head of the any-view models shares one output conv across its aux levels) are
        # stored once in safetensors files; a missing name whose tensor is shared with a loaded one is not missing
        own = net.state_dict()
        loaded = {own[k].data_ptr() for k in sd if k in own}
        tied = [k for k in missing if own[k].data_ptr() in loaded]
        missing = [k for k in missing if own[k].data_ptr() not in loaded]
        if tied:
            print(f"note: {len(tied)} tied weights stored once in the checkpoint (fine)")
        if missing:
            raise RuntimeError(f"{len(missing)} weights missing for {arch} (first: {list(missing)[:4]}): wrong checkpoint for this config?")
        if unexpected:
            print(f"note: {len(unexpected)} unused entries in the checkpoint (first: {list(unexpected)[:3]})")
    return net


def load_any(model_id, arch=None, weights=None):
    """Network for a Hugging Face id (config from the id, weights downloaded once into the Hugging Face cache). An
    explicit arch builds from that config with local weights, or random ones without (for tests)."""
    if arch is not None:
        return load(arch, weights)
    from huggingface_hub import hf_hub_download
    return load(config_for(model_id), hf_hub_download(model_id, "model.safetensors"))


def export(net, H, W, path, opset=17, simplify=True):
    m = Da3Export(net).eval()
    x = torch.randn(1, 3, H, W)
    names = output_names(m)
    kw = dict(input_names=["image"], output_names=names, opset_version=opset, do_constant_folding=True)
    try:
        torch.onnx.export(m, (x,), path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(m, (x,), path, **kw)
    if simplify:
        import onnx, onnxsim
        mod, ok = onnxsim.simplify(onnx.load(path))
        if ok:
            onnx.save(mod, path)
    return m, x, names


def verify(m, x, path):
    import onnxruntime as ort
    with torch.no_grad():
        ref = m(x)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    t = time.time()
    got = sess.run(None, {"image": x.numpy()})
    dt = time.time() - t
    errs = [float(np.abs(r.numpy() - g).max() / (np.abs(r.numpy()).max() + 1e-12)) for r, g in zip(ref, got)]
    return errs, dt


def op_report(path):
    import onnx
    from collections import Counter
    g = onnx.load(path).graph
    ops = Counter(n.op_type for n in g.node)
    resize_modes = sorted({a.s.decode() for n in g.node if n.op_type == "Resize" for a in n.attribute if a.name == "mode"})
    return ops, resize_modes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="depth-anything/DA3MONO-LARGE")
    ap.add_argument("--arch", default=None, help="config name (da3mono-large, da3-base, da3-small, da3metric-large ...); default: from --model")
    ap.add_argument("--weights", default=None, help="model.safetensors for --arch")
    ap.add_argument("--size", default="504x280", help="W x H, multiples of 14 (504x280 suits 16:9 backgrounds; 1008x560 for more detail)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-simplify", action="store_true", help="skip onnxsim (it needs several GB of RAM for the large models)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    name = (a.arch or a.model).lower()
    if any(k in name for k in NONCOMMERCIAL):
        print("NOTE: this checkpoint is CC BY-NC 4.0 (non-commercial) per the official model table.")
    W, H = (int(v) for v in a.size.lower().split("x"))
    assert W % 14 == 0 and H % 14 == 0, "sizes must be multiples of 14"
    net = load_any(a.model, a.arch, a.weights)
    m, x, names = export(net, H, W, a.out, a.opset, simplify=not a.no_simplify)
    errs, dt = verify(m, x, a.out)
    ops, modes = op_report(a.out)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.0f} MB), outputs {names}; ONNX Runtime vs PyTorch max rel. error {max(errs):.2e}; CPU run {dt:.1f} s")
    print("operators:", dict(sorted(ops.items())), "| Resize modes:", modes or "none")


if __name__ == "__main__":
    main()
