"""
Export a trained checkpoint to the ONNX model the Unity package loads (same I/O as the bundled pbr_net.onnx),
and check it against PyTorch with ONNX Runtime.

  python export.py runs/E1_m/ckpt_best.pt --out pbr_net.onnx
  python export.py --jax ../pbrbench/data/ckpt_v2.pkl --out check.onnx      # the shipped JAX model, for parity

Copy the .onnx into the package's Models/ folder (replacing pbr_net.onnx) or pick it under
Advanced -> Model in the Texture Maps window. The export writes the weights of the EMA model when the run
kept one. Preprocessing (linearise, log luminance, de-lighting blur, chroma-edge weight) is inside the graph,
matching the run's --cues setting.
"""
import argparse, pickle
import numpy as np
import onnx
import torch

import model_torch as MT
import export_onnx


def load_model(path, jax=False, cues=None):
    if jax:
        params = pickle.load(open(path, "rb"))
        c = cues or ("both" if np.asarray(params["enc"][0][0]["w"]).shape[2] == 6 else "none")
        return MT.from_jax_params(params, cues=c)
    ck = torch.load(path, map_location="cpu")
    c = ck["config"]
    m = MT.UNet(cues=c["cues"], width=c["width"] if isinstance(c["width"], str) else tuple(c["width"]), norm=c["norm"], props=c.get("props", False))
    m.load_state_dict(ck.get("ema") or ck["model"])
    return m


def verify(model, onnx_path, img=None, seed=0):
    """Max / mean angular difference between PyTorch and ONNX Runtime on one image (non-square on purpose)."""
    import onnxruntime as ort
    if img is None:
        import synth
        s = synth.sample(256, 10_000_123)["render"]
        img = np.concatenate([s, s[:, :128]], 1)            # 256 x 384
    model.eval()
    n_t, a_t, e_t = MT.predict(model, img.astype(np.float32), device="cpu")
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    H, W = img.shape[:2]
    Hp, Wp = (H + 15) // 16 * 16, (W + 15) // 16 * 16
    x = np.pad(img, ((0, Hp - H), (0, Wp - W), (0, 0)), mode="reflect").transpose(2, 0, 1)[None].astype(np.float32)
    n_o, a_o, e_o = sess.run(["normal", "albedo", "emissive"], {"image": x})
    n_o, a_o, e_o = n_o[0].transpose(1, 2, 0)[:H, :W], a_o[0].transpose(1, 2, 0)[:H, :W], e_o[0, 0, :H, :W]
    ang = np.degrees(np.arccos(np.clip((n_t * n_o).sum(-1), -1, 1)))
    r = dict(normal_mean_deg=float(ang.mean()), normal_max_deg=float(ang.max()),
             albedo_max_abs=float(np.abs(a_t - a_o).max()), emissive_max_abs=float(np.abs(e_t - e_o).max()))
    if model.props:
        P = MT.predict_all(model, img.astype(np.float32), device="cpu")
        names = ["shadow", "ao", "rough", "metal", "flow", "thick", "edges", "curv", "light"]
        outs = sess.run(names, {"image": x})
        worst = 0.0
        for nm, o in zip(names, outs):
            if nm == "light":
                worst = max(worst, float(np.abs(o[0] - P["light"]).max()))
                continue
            o = o[0][..., :H, :W]
            ref = P[nm].transpose(2, 0, 1) if nm == "flow" else P[nm][None]
            worst = max(worst, float(np.abs(o - ref).max()))
        r["heads_max_abs"] = worst
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", nargs="?")
    ap.add_argument("--jax", default=None, help="export a JAX .pkl checkpoint instead")
    ap.add_argument("--out", default="pbr_net.onnx")
    ap.add_argument("--core", action="store_true", help="also write <out>_core.onnx (network only, preprocessed input)")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    if not a.ckpt and not a.jax:
        ap.error("give a checkpoint")
    model = load_model(a.jax or a.ckpt, jax=bool(a.jax))
    params = MT.to_jax_params(model)
    onnx.save(export_onnx.build(params, True, model.cues), a.out)
    print(f"wrote {a.out} (cues={model.cues}, {MT.n_params(model) / 1e6:.2f} M parameters)")
    if a.core:
        core = a.out.replace(".onnx", "_core.onnx")
        onnx.save(export_onnx.build(params, False, model.cues), core)
        print("wrote", core)
    if not a.no_verify:
        r = verify(model, a.out)
        print("PyTorch vs ONNX Runtime: normal mean {normal_mean_deg:.4f} deg, max {normal_max_deg:.3f} deg; "
              "albedo max {albedo_max_abs:.5f}; emissive max {emissive_max_abs:.5f}".format(**r) +
              (f"; extra heads max {r['heads_max_abs']:.5f}" if "heads_max_abs" in r else ""))


if __name__ == "__main__":
    main()
