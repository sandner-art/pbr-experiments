"""
Score normal / albedo / glow methods on test shards with ground truth.

  python evaluate.py --test "data/test_synth/shard_*" --out results/E7/synth.json \
      --methods flat sobel multiscale classic+ net:runs/E1_m/ckpt_best.pt hybrid:runs/E1_m/ckpt_best.pt@0.35 \
      --fit "data/main/shard_00000"

Methods
  flat, sobel, multiscale          no network ("standard" tools)
  classic+                         enhanced classical (weights fitted on --fit samples)
  net:<ckpt.pt | .pkl | .onnx>     a trained network (torch checkpoint, JAX pickle, or ONNX with the pbr_net I/O)
  hybrid:<ckpt>[@detail]           network shape + classical fine detail, one Poisson solve (default detail 0.35)
  ext:<name>                       external baselines from baselines.py (deepbump:<onnx>, marigold, stablenormal)

Metrics (per image, then mean and a 95 % bootstrap interval over images)
  err          mean angle to the true normals after fitting one strength per image (shape only; the height scale
               of an image is unknown, so every method gets its best strength)
  err_raw      the same without the strength fit (networks and external models only)
  corr         slope-field correlation with the truth (scale-free)
  paint_edge   err on flat pixels next to paint edges (does paint turn into fake relief?)
  band_k       slope correlation within frequency bands (Gaussian sigma 0-1, 1-2, 2-4, 4-8, 8-16, 16+ px)
  curl         non-integrability of the predicted slopes, 0 = a real surface
  albedo_rmse  gain-invariant sRGB RMSE (methods that output albedo)
  glow_iou, glow_ap   emissive mask quality (images with at least 5 emissive pixels)
Subgroups: key-light elevation < 50 deg vs >= 50 deg, and sample kind (scifi / organic / pbr).
"""
import argparse, csv, json, os, sys, time
import numpy as np
from scipy import ndimage as ndi

from methods import (baseline_sobel, baseline_multiscale, ClassicPlus, slopes_to_normal, normal_to_slopes,
                     robust_clip, hybrid_slopes, albedo_retinex, glow_mask, srgb_to_lin, lin_to_srgb)
from data import Shards

BANDS = (0, 1, 2, 4, 8, 16, None)


def ang_err(n, gt):
    return np.degrees(np.arccos(np.clip((n * gt).sum(-1), -1, 1)))


def best_strength(p, q, gt):
    sub = (slice(None, None, 2), slice(None, None, 2))
    ks = np.exp(np.linspace(np.log(0.02), np.log(200), 41))
    errs = [ang_err(slopes_to_normal(p[sub], q[sub], k), gt[sub]).mean() for k in ks]
    i = int(np.argmin(errs))
    lo, hi = np.log(ks[max(i - 1, 0)]), np.log(ks[min(i + 1, len(ks) - 1)])
    fine = np.exp(np.linspace(lo, hi, 15))
    errs = [ang_err(slopes_to_normal(p[sub], q[sub], k), gt[sub]).mean() for k in fine]
    return float(fine[int(np.argmin(errs))])


def corr(p, q, a, b):
    return float((p * a + q * b).sum() / np.sqrt((p * p + q * q).sum() * (a * a + b * b).sum() + 1e-12))


def band_corrs(p, q, a, b):
    out = []
    def lp(x, s):
        return x if s == 0 else (np.full_like(x, x.mean()) if s is None else ndi.gaussian_filter(x, s, mode="reflect"))
    for s0, s1 in zip(BANDS[:-1], BANDS[1:]):
        f = lambda x: lp(x, s0) - lp(x, s1)
        out.append(corr(f(p), f(q), f(a), f(b)))
    return out


def curl_ratio(p, q):
    dp_dr = np.diff(p, axis=0)[:, :-1]
    dq_dc = np.diff(q, axis=1)[:-1, :]
    return float(np.abs(dp_dr - dq_dc).sum() / (np.abs(dp_dr).sum() + np.abs(dq_dc).sum() + 1e-12))


def albedo_err(a, gt):
    al, gl = srgb_to_lin(a), srgb_to_lin(gt)
    g = (al * gl).sum() / ((al * al).sum() + 1e-9)
    return float(np.sqrt(((lin_to_srgb(al * g) - gt) ** 2).mean()))


def decal_edge_mask(decal, normal):
    e = np.abs(ndi.sobel(decal, 0)) + np.abs(ndi.sobel(decal, 1))
    return (ndi.maximum_filter(e, 3) > 0.5) & (normal[..., 2] > 0.995)


def average_precision(scores, labels):
    """Pixel-level AP pooled over images (labels bool)."""
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    l = labels[order]
    tp = np.cumsum(l)
    prec = tp / np.arange(1, len(l) + 1)
    return float((prec * l).sum() / l.sum())


def bootstrap_ci(x, n=2000, seed=0):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if len(x) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


# ------------------------------------------------------------------ method runners
class NetRunner:
    """Torch checkpoint, JAX pickle, or ONNX (pbr_net I/O). Returns normal, albedo, emissive."""

    def __init__(self, path, device=None):
        self.path = path
        if path.endswith(".onnx"):
            import onnxruntime as ort
            prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
            self.sess = ort.InferenceSession(path, providers=prov)
            self.kind = "onnx"
        else:
            import torch
            import model_torch as MT
            self.torch, self.MT = torch, MT
            dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            if path.endswith(".pkl"):
                import pickle
                params = pickle.load(open(path, "rb"))
                cues = "both" if np.asarray(params["enc"][0][0]["w"]).shape[2] == 6 else "none"
                self.m = MT.from_jax_params(params, cues=cues)
            else:
                ck = torch.load(path, map_location="cpu")
                c = ck["config"]
                self.m = MT.UNet(cues=c["cues"], width=c["width"] if isinstance(c["width"], str) else tuple(c["width"]), norm=c["norm"],
                                 props=c.get("props", False))
                self.m.load_state_dict(ck.get("ema") or ck["model"])
            self.m.to(dev).eval()
            self.kind = "torch"

    def __call__(self, img):
        # net:… and hybrid:… of the same checkpoint share one inference per image
        if getattr(self, "_key", None) is img:
            return self._val
        self._val, self._key = self._run(img), img
        return self._val

    def _run(self, img):
        if self.kind == "onnx":
            H, W = img.shape[:2]
            Hp, Wp = (H + 15) // 16 * 16, (W + 15) // 16 * 16
            x = np.pad(img, ((0, Hp - H), (0, Wp - W), (0, 0)), mode="reflect").transpose(2, 0, 1)[None].astype(np.float32)
            n, a, e = self.sess.run(["normal", "albedo", "emissive"], {"image": x})
            return n[0].transpose(1, 2, 0)[:H, :W], a[0].transpose(1, 2, 0)[:H, :W], e[0, 0, :H, :W]
        return self.MT.predict(self.m, img)


def make_method(spec, fit_paths, cache):
    """-> callable(img) returning dict(slopes=(p, q) | normal=..., albedo=..., emissive=..., raw_normal=...)."""
    if spec == "flat":
        return lambda img: dict(normal=np.broadcast_to(np.array([0, 0, 1.0], np.float32), img.shape).copy(), flat=True)
    if spec == "sobel":
        return lambda img: dict(slopes=baseline_sobel(img), albedo=img, emissive=glow_mask(img))
    if spec == "multiscale":
        return lambda img: dict(slopes=baseline_multiscale(img))
    if spec == "retinex":
        return lambda img: dict(albedo=albedo_retinex(img))
    if spec == "classic+":
        if "classic+" not in cache:
            if not fit_paths:
                raise SystemExit("classic+ needs --fit shards (training samples) to fit its scale weights")
            fs = Shards(fit_paths, limit=60)
            imgs, gp, gq = [], [], []
            for j in range(len(fs)):
                s = fs.sample(j)
                p, q = normal_to_slopes(s["normal"])
                imgs.append(s["render"]); gp.append(p); gq.append(q)
            cp = ClassicPlus(use_chroma=True, integrate=True)
            cp.fit(imgs, gp, gq)
            cache["classic+"] = cp
        cp = cache["classic+"]
        return lambda img: dict(slopes=cp(img), albedo=albedo_retinex(img))
    if spec.startswith("net:") or spec.startswith("hybrid:"):
        kind, rest = spec.split(":", 1)
        path, detail = (rest.rsplit("@", 1) + ["0.35"])[:2] if "@" in rest else (rest, "0.35")
        if path not in cache:
            cache[path] = NetRunner(path)
        net = cache[path]
        if kind == "net":
            def f(img):
                n, a, e = net(img)
                return dict(raw_normal=n, slopes=robust_clip(*normal_to_slopes(n)), albedo=a, emissive=e)
            return f
        d = float(detail)
        def g(img):
            n, a, e = net(img)
            p, q, _ = hybrid_slopes(img, *normal_to_slopes(n), detail=d)
            return dict(slopes=(p, q), albedo=a, emissive=e)
        return g
    if spec.startswith("ext:"):
        import baselines
        return baselines.make(spec[4:])
    raise SystemExit(f"unknown method {spec}")


# ------------------------------------------------------------------ main
def score(o, s):
    img, gt = s["render"], s["normal"]
    r = dict(kind=s["meta"].get("kind", ""), el=s["meta"].get("el", np.nan))
    tp, tq = normal_to_slopes(gt)
    if "slopes" in o or "normal" in o:
        if "slopes" in o:
            p, q = o["slopes"]
            k = best_strength(p, q, gt)
            n = slopes_to_normal(p, q, k)
            r["corr"] = corr(p, q, tp, tq)
            r.update({f"band_{b}": v for b, v in enumerate(band_corrs(p, q, tp, tq))})
            r["strength"] = k
        else:
            n = o["normal"]
            r["corr"] = 0.0
        e = ang_err(n, gt)
        r["err"] = float(e.mean())
        m = decal_edge_mask(s["decal"], gt)
        r["paint_edge"] = float(e[m].mean()) if m.sum() > 20 else np.nan
        if "raw_normal" in o:
            r["err_raw"] = float(ang_err(o["raw_normal"], gt).mean())
            rp, rq = normal_to_slopes(o["raw_normal"])
            r["curl"] = curl_ratio(rp, rq)
    if o.get("albedo") is not None:
        r["albedo_rmse"] = albedo_err(o["albedo"], s["albedo"])
    glow = None
    if o.get("emissive") is not None:
        lab = s["emissive"] > 0.1
        if lab.sum() >= 5:
            pred = o["emissive"] > 0.5
            r["glow_iou"] = float((pred & lab).sum() / ((pred | lab).sum() + 1e-9))
            glow = (o["emissive"][::2, ::2].ravel(), lab[::2, ::2].ravel())
    return r, glow


def summarise(recs, glow):
    S = {}
    keys = sorted({k for r in recs for k in r if k not in ("method", "i", "kind", "el")})
    for k in keys:
        v = np.array([r.get(k, np.nan) for r in recs], float)
        if np.isfinite(v).any():
            S[k] = float(np.nanmean(v))
    if "err" in S:
        v = np.array([r.get("err", np.nan) for r in recs], float)
        S["err_ci95"] = bootstrap_ci(v)
        el = np.array([r["el"] for r in recs], float)
        if np.isfinite(el).any():
            S["err_low_light"] = float(np.nanmean(v[el < 50])) if (el < 50).any() else float("nan")
            S["err_high_light"] = float(np.nanmean(v[el >= 50])) if (el >= 50).any() else float("nan")
        for kind in sorted({r["kind"] for r in recs if r["kind"]}):
            S[f"err_{kind}"] = float(np.nanmean([r.get("err", np.nan) for r in recs if r["kind"] == kind]))
    if glow:
        S["glow_ap"] = average_precision(np.concatenate([g[0] for g in glow]), np.concatenate([g[1] for g in glow]))
    S["n"] = len(recs)
    return S


def evaluate(test, methods, fit, limit=0, per_image_csv=None, progress=True):
    ts = Shards(test, limit=limit or None)
    cache = {}
    fns = [(spec, make_method(spec, fit, cache)) for spec in methods]
    recs = {spec: [] for spec in methods}
    glow = {spec: [] for spec in methods}
    secs = {spec: 0.0 for spec in methods}
    for j in range(len(ts)):
        s = ts.sample(j)
        for spec, f in fns:
            t0 = time.time()
            o = f(s["render"])
            secs[spec] += time.time() - t0
            r, g = score(o, s)
            r.update(method=spec, i=j)
            recs[spec].append(r)
            if g is not None:
                glow[spec].append(g)
        if progress and (j + 1) % 50 == 0:
            print(f"  {j + 1}/{len(ts)} images", flush=True)
    summary = {}
    for spec in methods:
        S = summarise(recs[spec], glow[spec])
        S["seconds_per_image"] = secs[spec] / max(1, len(ts))
        summary[spec] = S
        if progress:
            print(f"{spec:50s} " + "  ".join(f"{k} {S[k]:.3f}" for k in ("err", "err_raw", "corr", "paint_edge", "albedo_rmse", "glow_iou", "glow_ap")
                                              if k in S and np.isfinite(S[k])), flush=True)
    if per_image_csv:
        rows = [r for spec in methods for r in recs[spec]]
        keys = sorted({k for r in rows for k in r})
        with open(per_image_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--fit", nargs="+", default=None, help="training shards for classic+ weights")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True, help="summary .json (a per-image .csv is written beside it)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    S = evaluate(a.test, a.methods, a.fit, a.limit, per_image_csv=os.path.splitext(a.out)[0] + ".csv")
    json.dump(dict(test=a.test, tag=a.tag, results=S), open(a.out, "w"), indent=1, default=float)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
