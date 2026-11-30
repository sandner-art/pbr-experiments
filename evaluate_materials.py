"""
Score the material heads (roughness, metalness) of one or more checkpoints on shards, with the base outputs
(normal, albedo) and AO alongside so a fine-tune that helps materials can be checked for regressions.

  python evaluate_materials.py --test "data/props_mat/test/shard_*" --models models/pbr_net_v3.pt runs/mat/v31/ckpt_last.pt \
      --names v3 v3.1 --out results/materials/real.json

Roughness: MAE, MAE after one affine fit per image (the scale is hard to know from a picture), Pearson r, and a
constant baseline (the mean of the targets). Metalness: pixel AP pooled over the set, F1 and IoU at 0.5.
Samples without a known roughness / metalness (meta "known") are left out of that metric.
Per-material rows (meta "material") go to the JSON as well.
"""
import argparse, json, os, sys
from collections import defaultdict
import numpy as np
import torch

import model_torch as MT
from data import Shards
from evaluate import average_precision


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(path, device=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    w = cfg["width"]
    m = MT.UNet(cues=cfg["cues"], width=w if isinstance(w, str) else tuple(w), norm=cfg["norm"], props=cfg["props"])
    m.load_state_dict(ck.get("ema") or ck["model"])
    return m.eval().to(device or DEVICE)


def fit_mae(p, g):
    A = np.stack([p.ravel(), np.ones(p.size)], 1).astype(np.float64)
    c, *_ = np.linalg.lstsq(A, g.ravel().astype(np.float64), rcond=None)
    return float(np.abs(A @ c - g.ravel()).mean())


def pearson(p, g):
    p, g = p.ravel().astype(np.float64), g.ravel().astype(np.float64)
    if p.std() < 1e-9 or g.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(p, g)[0, 1])


def gain_rmse(al, gt):
    lin = lambda x: np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    a, b = lin(al), lin(gt)
    g = (a * b).sum() / ((a * a).sum() + 1e-9)
    f = np.clip(a * g, 0, 1)
    f = np.where(f <= 0.0031308, f * 12.92, 1.055 * f ** (1 / 2.4) - 0.055)
    return float(np.sqrt(((f - gt) ** 2).mean()))


def detector_maps(img, o, art):
    """refine_maps.py on one sample: the generator's current glow, that plus the painted-light detector, and the
    metal with the lights taken out (no sky estimate: tiles have no scene). Art tiles are crops of 1024 px pictures."""
    import refine_maps as RM
    learned = np.clip(o["emissive"], 0, 1)
    cur = RM.glow_fuse_current(RM.glow_heuristic_current(img), learned)
    det = RM.glow_detect(img, 0.5, ref=1024 if art else None)
    after = np.maximum(cur, det)
    metal = o["metal"] * (1 - RM.smooth(0.3, 0.7, after))
    return cur, after, np.maximum(learned, det), metal


@torch.no_grad()
def run(model, shards, limit=0, keep=None, detector=False):
    """keep: an optional list that gets (material, group, metal probabilities, metal truth) per sample (for the
    per-picture bootstrap in study.py). detector: also score refine_maps.py's glow and metal clean-up."""
    from scipy import ndimage as ndi
    rows, pool = [], defaultdict(list)
    gpool = defaultdict(lambda: defaultdict(list))        # per group (hand-labelled pictures: their sub-folder)
    n = len(shards) if not limit else min(limit, len(shards))
    for j in range(n):
        s = shards.sample(j)
        known = s["meta"].get("known")
        o = MT.predict_all(model, s["render"])
        r = dict(material=s["meta"].get("material", s["meta"].get("kind", "")))
        D = detector_maps(s["render"], o, "base_unknown" in s["meta"]) if detector else None
        if "render_clean" in s:                         # paint_fx.py lines test: what the ink lines change
            oc = MT.predict_all(model, s["render_clean"])
            band = ndi.binary_dilation(s["ink"] > 0.3, iterations=1)
            if band.sum() >= 16:
                ang = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
                r["line_groove_deg"] = float(ang(o["normal"], oc["normal"])[band].mean())
                r["line_normal_deg"] = float(ang(o["normal"], s["normal"])[band].mean())
                r["clean_normal_deg"] = float(ang(oc["normal"], s["normal"])[band].mean())
                r["line_metal_shift"] = float(np.abs(o["metal"] - oc["metal"])[band].mean())
                from methods import normal_to_slopes, hybrid_slopes, slopes_to_normal   # the generator's Hybrid (detail 0.35)
                hyb = lambda img, n: slopes_to_normal(*hybrid_slopes(img, *normal_to_slopes(n), detail=0.35)[:2])
                r["line_groove_hybrid_deg"] = float(ang(hyb(s["render"], o["normal"]), hyb(s["render_clean"], oc["normal"]))[band].mean())
                r["line_rough_shift"] = float(np.abs(o["rough"] - oc["rough"])[band].mean())
        bu = s["meta"].get("base_unknown", ())          # hand-labelled pictures: no normal / albedo truth
        lm = s.get("lmask")                             # and labels on part of the picture only
        sel_m = None if lm is None else (lm & 1) > 0
        sel_r = None if lm is None else (lm & 2) > 0
        if "normal" not in bu:
            r["normal_deg"] = float(np.degrees(np.arccos(np.clip((o["normal"] * s["normal"]).sum(-1), -1, 1))).mean())
        if "albedo" not in bu:
            r["albedo_rmse"] = gain_rmse(o["albedo"], s["albedo"])
        if "ao" in s and (known is None or "ao" in known):
            r["ao_mae"] = float(np.abs(o["ao"] - s["ao"]).mean())
        if known is None or "emissive" in known:
            sel_g = None if lm is None else (lm & 4) > 0
            if sel_g is None or sel_g.sum() >= 16:
                flat = (lambda a: a.ravel()[::4]) if sel_g is None else (lambda a: a[sel_g])
                pool["glow_p"].append(flat(o["emissive"])); pool["glow_g"].append(flat(s["emissive"] > 0.1))
                if D is not None:
                    pool["gen_glow"].append(flat(D[0])); pool["ref_glow"].append(flat(D[1])); pool["ref_glow_p"].append(flat(D[2]))
        if "rough" in s and (known is None or "rough" in known) and (sel_r is None or sel_r.sum() >= 16):
            pr, gr = (o["rough"], s["rough"]) if sel_r is None else (o["rough"][sel_r], s["rough"][sel_r])
            r["rough_mae"] = float(np.abs(pr - gr).mean())
            r["rough_fit_mae"] = fit_mae(pr, gr)
            r["rough_r"] = pearson(pr, gr)
            pool["rough_p"].append(pr.ravel()); pool["rough_g"].append(gr.ravel())
        if "metal" in s and (known is None or "metal" in known) and (sel_m is None or sel_m.sum() >= 16):
            gm = s["metal"] > 0.5
            pm = o["metal"]
            if sel_m is not None:
                gm, pm = gm[sel_m], pm[sel_m]
            r["metal_share_gt"], r["metal_share_pred"] = float(gm.mean()), float((pm > 0.5).mean())
            tp, fp, fn = float((gm & (pm > 0.5)).sum()), float((~gm & (pm > 0.5)).sum()), float((gm & ~(pm > 0.5)).sum())
            r["metal_iou"] = tp / max(tp + fp + fn, 1) if gm.any() or (pm > 0.5).any() else float("nan")
            pool["metal_p"].append(pm.ravel()[::4]); pool["metal_g"].append(gm.ravel()[::4])
            if D is not None:
                pool["ref_metal"].append((D[3] if sel_m is None else D[3][sel_m]).ravel()[::4])
            if keep is not None:
                keep.append((r["material"], s["meta"].get("group", ""), pm.ravel()[::4].astype(np.float16), gm.ravel()[::4]))
            if "group" in s["meta"]:
                gpool[s["meta"]["group"] or "(none)"]["p"].append(pm.ravel()[::4]); gpool[s["meta"]["group"] or "(none)"]["g"].append(gm.ravel()[::4])
        rows.append(r)
    S = {}
    for k in ("normal_deg", "albedo_rmse", "ao_mae", "rough_mae", "rough_fit_mae", "rough_r", "metal_iou",
              "line_groove_deg", "line_groove_hybrid_deg", "line_normal_deg", "clean_normal_deg", "line_metal_shift", "line_rough_shift"):
        v = [r[k] for r in rows if k in r and np.isfinite(r[k])]
        if v:
            S[k] = float(np.mean(v))
    if pool["rough_g"]:
        g = np.concatenate(pool["rough_g"]); p = np.concatenate(pool["rough_p"])
        S["rough_mae_pooled"] = float(np.abs(p - g).mean())
        S["rough_const_mae"] = float(np.abs(g - g.mean()).mean())
        S["rough_r_pooled"] = pearson(p, g)
    if pool["metal_g"]:
        g = np.concatenate(pool["metal_g"]); p = np.concatenate(pool["metal_p"])
        S["metal_ap"] = average_precision(p, g)
        S["metal_base_rate"] = float(g.mean())
        tp, fp, fn = float((g & (p > 0.5)).sum()), float((~g & (p > 0.5)).sum()), float((g & ~(p > 0.5)).sum())
        S["metal_f1"] = 2 * tp / max(2 * tp + fp + fn, 1)
        S["metal_iou_pooled"] = tp / max(tp + fp + fn, 1)
        S["metal_false_pos"] = fp / max(float((~g).sum()), 1)            # share of the non-metal pixels called metal
        if pool["ref_metal"]:
            pr = np.concatenate(pool["ref_metal"])
            S["refine_metal_ap"] = average_precision(pr, g)
            S["refine_metal_false_pos"] = float(((pr > 0.5) & ~g).sum() / max(float((~g).sum()), 1))
    def f1fp(p, g):
        t = p > 0.5
        tp, fp, fn = float((t & g).sum()), float((t & ~g).sum()), float((~t & g).sum())
        return 2 * tp / max(2 * tp + fp + fn, 1), fp / max(float((~g).sum()), 1)
    if pool["glow_g"]:
        g = np.concatenate(pool["glow_g"]); p = np.concatenate(pool["glow_p"])
        if g.any():
            S["glow_ap"] = average_precision(p, g)
        S["glow_f1"], S["glow_false_pos"] = f1fp(p, g)                 # glow_false_pos: not-glow pixels called glow
        if pool["ref_glow"]:
            S["gen_glow_f1"], S["gen_glow_false_pos"] = f1fp(np.concatenate(pool["gen_glow"]), g)
            S["refine_glow_f1"], S["refine_glow_false_pos"] = f1fp(np.concatenate(pool["ref_glow"]), g)
            if g.any():
                S["refine_glow_ap"] = average_precision(np.concatenate(pool["ref_glow_p"]), g)
    if gpool:
        S["groups"] = {}
        for gname, gp in sorted(gpool.items()):
            g, p = np.concatenate(gp["g"]), np.concatenate(gp["p"])
            S["groups"][gname] = dict(metal_ap=average_precision(p, g) if g.any() else float("nan"), metal_base_rate=float(g.mean()),
                                      metal_false_pos=float(((p > 0.5) & ~g).sum() / max((~g).sum(), 1)))
    by = defaultdict(list)
    for r in rows:
        by[r["material"]].append(r)
    def mean(xs):
        xs = [x for x in xs if x == x]
        return float(np.mean(xs)) if xs else float("nan")
    per = {m: {k: mean([x[k] for x in v if k in x]) for k in v[0] if k != "material"} for m, v in by.items()}
    return S, per


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-pool", default=None, help="also write the per-sample metal pixels (.npz) for bootstrapped intervals")
    ap.add_argument("--detector", action="store_true", help="also score refine_maps.py: the generator's current glow, that "
                                                            "plus the painted-light detector, metal without the lights")
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""), flush=True)
    names = a.names or [os.path.basename(m) for m in a.models]
    sh = Shards(a.test)
    res = {}
    pools = {}
    for name, path in zip(names, a.models):
        keep = [] if a.save_pool else None
        S, per = run(load_model(path), sh, a.limit, keep, detector=a.detector)
        res[name] = dict(summary=S, per_material=per)
        if keep:
            pics = sorted({k[0] for k in keep})
            pools[f"{name}__p"] = np.concatenate([k[2] for k in keep])
            pools[f"{name}__g"] = np.concatenate([k[3] for k in keep])
            pools[f"{name}__pic"] = np.concatenate([np.full(len(k[2]), pics.index(k[0]), np.int32) for k in keep])
            pools[f"{name}__pictures"] = np.array(pics)
    if a.save_pool and pools:
        os.makedirs(os.path.dirname(a.save_pool) or ".", exist_ok=True)
        np.savez_compressed(a.save_pool, **pools)
    keys = ["rough_mae_pooled", "rough_fit_mae", "rough_r_pooled", "rough_const_mae", "metal_ap", "metal_f1", "metal_iou_pooled",
            "metal_base_rate", "metal_false_pos", "normal_deg", "albedo_rmse", "ao_mae", "glow_ap", "glow_f1", "glow_false_pos"]
    keys += [k for k in ("line_groove_deg", "line_groove_hybrid_deg", "line_metal_shift", "refine_glow_f1", "refine_metal_false_pos")
             if any(k in res[nm]["summary"] for nm in names)]
    print(f"{'':12s}" + "".join(f"{k:>17s}" for k in keys))
    for name in names:
        S = res[name]["summary"]
        print(f"{name:12s}" + "".join(f"{S.get(k, float('nan')):17.4f}" for k in keys))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(dict(test=a.test, n=len(sh) if not a.limit else a.limit, results=res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
