"""
Score the extra maps against ground truth: AO (several options), cavity and convexity detectors, cast shadows,
key-light direction, emitter instances, part boundaries / segments, flow orientation, thickness, roughness /
metalness, and how faithfully derived masks (snow, wet, dissolve, rim, fog ...) survive estimated geometry.

  python evaluate_props.py --test "data/props/test/shard_*" --base models/pbr_net_v2_jax.pkl \
      --learned runs/props/v3/ckpt_best.pt --out results/props/synth.json

The classical methods run on what the shipped pipeline already computes (base network: normals, albedo,
emissive; hybrid height). "true ..." rows use ground-truth geometry and show the ceiling of a method.
"""
import argparse, json, math, os, time
from collections import defaultdict
import numpy as np
from scipy import ndimage as ndi

import props as PR
from methods import normal_to_slopes, slopes_to_normal, robust_clip, hybrid_slopes, glow_mask, baseline_sobel, frankot_chellappa
from data import Shards
from evaluate import best_strength, average_precision, NetRunner

TARGET_SLOPE = 0.35


# ------------------------------------------------------------------ metrics
def pearson(a, b, m=None):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if m is not None:
        a, b = a[m.ravel()], b[m.ravel()]
    if a.size < 3 or a.std() < 1e-9 or b.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def fit_mae(pred, gt, m=None):
    p, g = pred.ravel().astype(np.float64), gt.ravel().astype(np.float64)
    if m is not None:
        p, g = p[m.ravel()], g[m.ravel()]
    A = np.stack([p, np.ones_like(p)], 1)
    c, *_ = np.linalg.lstsq(A, g, rcond=None)
    return float(np.abs(A @ c - g).mean())


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def boundary_pr(pred, gt, tol=2):
    """Precision / recall of boundary pixels with a distance tolerance."""
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0, 0.0
    dg = ndi.distance_transform_edt(~gt)
    dp = ndi.distance_transform_edt(~pred)
    return float((dg[pred] <= tol).mean()), float((dp[gt] <= tol).mean())


def thin_edges(e):
    """Non-maximum suppression-lite: keep local maxima across 3x3 so thick edge maps compare fairly."""
    return e >= ndi.maximum_filter(e, 3) - 1e-6


def orient_err(theta_p, theta_g):
    d = np.angle(np.exp(2j * (theta_p - theta_g))) / 2
    return np.degrees(np.abs(d))


def circ_err_deg(a, b, period=360.0):
    d = (a - b + period / 2) % period - period / 2
    return abs(d)


def instance_f1(pred, gt, thr=0.3):
    """Greedy one-to-one matching of instances by IoU."""
    pids, gids = [i for i in np.unique(pred) if i], [i for i in np.unique(gt) if i]
    if not gids and not pids:
        return 1.0, 1.0, 0
    pairs = []
    for g in gids:
        gm = gt == g
        cand = np.unique(pred[gm])
        for p in cand:
            if p:
                pm = pred == p
                pairs.append((iou(pm, gm), p, g))
    pairs.sort(reverse=True)
    up, ug, tp = set(), set(), 0
    for v, p, g in pairs:
        if v >= thr and p not in up and g not in ug:
            up.add(p); ug.add(g); tp += 1
    prec = tp / max(1, len(pids))
    rec = tp / max(1, len(gids))
    return prec, rec, len(pids) - len(gids)


def covering(seg, gt, min_area=64):
    """Area-weighted best IoU of each ground-truth part with any predicted segment."""
    tot, acc = 0, 0.0
    for g in np.unique(gt):
        gm = gt == g
        a = gm.sum()
        if a < min_area:
            continue
        cand, cnt = np.unique(seg[gm], return_counts=True)
        best = 0.0
        for s, c in zip(cand, cnt):
            sm = seg == s
            best = max(best, c / (a + sm.sum() - c))
        tot += a
        acc += a * best
    return acc / max(1, tot)


# ------------------------------------------------------------------ base estimates (the shipped pipeline)
def base_estimates(img, net):
    n_nn, alb, emi = net(img)
    lp, lq = robust_clip(*normal_to_slopes(n_nn))
    p, q, z = hybrid_slopes(img, lp, lq)
    ms = np.mean(np.sqrt(p ** 2 + q ** 2)) + 1e-9
    p, q, z = p * TARGET_SLOPE / ms, q * TARGET_SLOPE / ms, z * TARGET_SLOPE / ms
    n = slopes_to_normal(p, q)
    support = np.clip(ndi.maximum_filter(emi, 9) * 3 - 0.3, 0, 1)
    glow = np.maximum(emi * (emi > 0.3), glow_mask(img) * support)
    return dict(n=n, z=z, p=p, q=q, albedo=alb, emissive=emi, glow=glow)


def grey_height(img):
    p, q = robust_clip(*baseline_sobel(img))
    ms = np.mean(np.sqrt(p ** 2 + q ** 2)) + 1e-9
    return frankot_chellappa(p * TARGET_SLOPE / ms, q * TARGET_SLOPE / ms)


# ------------------------------------------------------------------ main loop
def run(test, base_path, learned_path=None, limit=0, sheet_dir=None):
    ts = Shards(test, limit=limit or None)
    if not ts.has_props():
        raise SystemExit("evaluate_props.py needs property shards (data_gen.py --props)")
    base = NetRunner(base_path)
    learned = None
    if learned_path:
        import torch, model_torch as MT
        ck = torch.load(learned_path, map_location="cpu")
        c = ck["config"]
        learned = MT.UNet(cues=c["cues"], width=c["width"] if isinstance(c["width"], str) else tuple(c["width"]), norm=c["norm"], props=c.get("props", False))
        learned.load_state_dict(ck.get("ema") or ck["model"])
        learned.eval()
        if not learned.props:
            learned = None
    R = defaultdict(lambda: defaultdict(list))        # property -> method -> per-image values (dicts)
    pooled = defaultdict(lambda: defaultdict(lambda: ([], [])))   # AP pooling: scores, labels
    t0 = time.time()
    examples = []
    for j in range(len(ts)):
        s = ts.sample(j)
        img, h_true, n_true = s["render"], s["height"], s["normal"]
        az_t, el_t = math.radians(s["meta"]["az"]), math.radians(s["meta"]["el"])
        B = base_estimates(img, base)
        L = PR.predict_learned(learned, img) if learned is not None else None
        z = B["z"]
        k_or = best_strength(B["p"], B["q"], n_true)              # how far the unknown height scale is off
        zg = grey_height(img)

        # ---------------- AO
        gt_ao = s["ao"]
        cands = {
            "true height (ceiling)": PR.ao(h_true),
            "hybrid height, radius 32 (default)": PR.ao(z),
            "hybrid height, radius 8": PR.ao(z, radius=8),
            "hybrid height, radius 64": PR.ao(z, radius=64),
            "hybrid height, 16 directions": PR.ao(z, dirs=16),
            "hybrid height, bias 10 deg": PR.ao(z, bias_deg=10),
            "hybrid height, power 2": PR.ao(z, power=2.0),
            "hybrid height, multi-scale 4+32": PR.ao_multiscale(z),
            "hybrid height x oracle scale": PR.ao(z * k_or),
            "grey = height (standard tools)": PR.ao(zg),
            "from the picture (darkness)": PR.ao_from_image(img),
        }
        if L is not None:
            cands["learned head"] = L["ao"]
        occl = gt_ao < 0.8
        for m, a in cands.items():
            R["ao"][m].append(dict(r=pearson(a, gt_ao), fit_mae=fit_mae(a, gt_ao)))
            sc, lb = pooled["ao"][m]
            sc.append((1 - a)[::2, ::2].ravel()); lb.append(occl[::2, ::2].ravel())

        # ---------------- cavity / convexity (ground truth from the true height)
        lap_t = ndi.gaussian_laplace(h_true, 1.5)
        lap_t4 = ndi.gaussian_laplace(h_true, 4.0) * 4
        cav_gt, cvx_gt = lap_t > 0.12, lap_t < -0.12
        cav_gt4 = lap_t4 > 0.12
        cs = PR.cavity_scores(img, z, B["albedo"])
        xs = PR.convex_scores(img, z, B["albedo"])
        cs["true height, sigma 2 (ceiling)"] = PR.pos_norm(ndi.gaussian_laplace(h_true, 2.0))
        xs["true height, sigma 2 (ceiling)"] = PR.pos_norm(-ndi.gaussian_laplace(h_true, 2.0))
        cs["grey = height laplacian"] = PR.pos_norm(PR.curvature(zg, 1.5))
        if L is not None:
            cs["learned head"] = np.clip(L["curv"], 0, 1)
            xs["learned head"] = np.clip(-L["curv"], 0, 1)
            cs["learned x shading"] = np.sqrt(np.clip(L["curv"], 0, 1) * (0.25 + 0.75 * cs["shading_dark"]))
        for m, a in cs.items():
            R["cavity"][m].append(dict(spearman=pearson(PR.equalize(a), PR.equalize(np.maximum(lap_t, 0)))))
            for key, gtm in (("cavity", cav_gt), ("cavity_wide", cav_gt4)):
                sc, lb = pooled[key][m]
                sc.append(a[::2, ::2].ravel()); lb.append(gtm[::2, ::2].ravel())
        for m, a in xs.items():
            sc, lb = pooled["convex"][m]
            sc.append(a[::2, ::2].ravel()); lb.append(cvx_gt[::2, ::2].ravel())

        # ---------------- light direction
        az_e, el_e, conf = PR.light_from_shading(img, B["n"], B["albedo"], B["glow"])
        az_g, el_g, _ = PR.light_from_shading(img, n_true, s["albedo"], None)
        ax = PR.light_axis(img)
        lres = {
            "shading fit, hybrid normals + albedo": (az_e, el_e),
            "shading fit, true normals + albedo (ceiling)": (az_g, el_g),
            "structure tensor axis (sign unknown)": (ax, None),
        }
        if L is not None:
            Lv = L["light"]
            lres["learned head"] = (math.atan2(Lv[1], Lv[0]), math.asin(np.clip(Lv[2], -1, 1)))
        for m, (a, e) in lres.items():
            d = dict(az_err=circ_err_deg(math.degrees(a), math.degrees(az_t), 180.0 if e is None else 360.0))
            if e is not None:
                d["el_err"] = abs(math.degrees(e) - math.degrees(el_t))
            R["light"][m].append(d)

        # ---------------- cast shadow (ground truth: shadow pass < 0.5)
        sh_gt = s["shadow"] < 0.5
        if sh_gt.mean() > 0.002:
            Hz = PR.horizons(z, 8, tuple(range(1, 9)) + (10, 13, 16, 20, 25, 31, 39, 48))
            shc = {
                "geometric, hybrid height, estimated light": 1 - PR.cast_shadow(z, az_e, el_e),
                "geometric, hybrid height, true light": 1 - PR.cast_shadow(z, az_t, el_t),
                "geometric, hybrid height x oracle scale, true light": 1 - PR.cast_shadow(z * k_or, az_t, el_t),
                "horizon map (8 dirs), hybrid height, true light": 1 - PR.shadow_from_horizons(Hz, az_t, el_t),
                "ratio, estimated light": PR.shadow_ratio(img, B["albedo"], B["n"], az_e, el_e, glow=B["glow"]),
                "ratio, true light": PR.shadow_ratio(img, B["albedo"], B["n"], az_t, el_t, glow=B["glow"]),
            }
            shc["ratio x geometric, estimated light"] = np.sqrt(shc["ratio, estimated light"] *
                                                                (0.3 + 0.7 * shc["geometric, hybrid height, estimated light"]))
            if L is not None:
                shc["learned head"] = L["shadow"]
            for m, a in shc.items():
                R["shadow"][m].append(dict(iou=iou(a > 0.5, sh_gt)))
                sc, lb = pooled["shadow"][m]
                sc.append(a[::2, ::2].ravel()); lb.append(sh_gt[::2, ::2].ravel())

        # ---------------- emitters
        eg = s["emit"]
        if eg.max() > 0:
            for m, g, split in (("network emissive", B["emissive"], False), ("network emissive, colour split", B["emissive"], True),
                                ("fused glow (network + brightness)", B["glow"], False), ("brightness heuristic", glow_mask(img), False)):
                lab, _ = PR.emitter_instances(g, img, split_colour=split)
                p_, r_, cnt = instance_f1(lab, eg)
                R["emitters"][m].append(dict(precision=p_, recall=r_, f1=2 * p_ * r_ / max(1e-9, p_ + r_), count_err=abs(cnt)))

        # ---------------- parts
        part = s["part"]
        bgt = np.zeros(part.shape, bool)
        dh, dv = part[:, :-1] != part[:, 1:], part[:-1] != part[1:]
        bgt[:, :-1] |= dh; bgt[:-1] |= dv
        ed = {
            "albedo colour + relief creases": PR.part_edges(img, B["albedo"], z),
            "albedo colour only": PR.part_edges(img, B["albedo"], z, w_relief=0),
            "relief creases only": PR.part_edges(img, B["albedo"], z, w_colour=0),
            "image colour + relief (no de-lighting)": PR.part_edges(img, None, z),
        }
        if L is not None:
            ed["learned head"] = L["edges"]
            ed["learned + albedo colour"] = np.maximum(L["edges"], 0.8 * ed["albedo colour only"])
        for m, e in ed.items():
            rec = {}
            for thr in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                pb = (e > thr) & thin_edges(e)
                rec[thr] = boundary_pr(pb, bgt)
            seg = PR.segments(e, thresh=0.25 if "learned" not in m else 0.35)
            R["parts"][m].append(dict(pr=rec, covering=covering(seg, part), n_segments=int(seg.max()), n_parts=int(len(np.unique(part)))))

        # ---------------- flow
        fm = s["flow_m"] > 0.5
        if fm.sum() > 50:
            th_g = np.mod(0.5 * np.arctan2(s["flow_s"], s["flow_c"]), np.pi)
            lum = np.log(PR.luminance_lin(img) + 1e-3)
            fl = {
                "structure tensor: luminance": PR.flow_orientation([lum]),
                "structure tensor: hybrid height": PR.flow_orientation([z]),
                "structure tensor: luminance + height": PR.flow_orientation([lum, z]),
                "structure tensor: albedo + height": PR.flow_orientation([np.log(PR.luminance_lin(B["albedo"]) + 1e-3), z]),
            }
            if L is not None:
                fc, fs = L["flow"][..., 0], L["flow"][..., 1]
                fl["learned head"] = (np.mod(0.5 * np.arctan2(fs, fc), np.pi), np.clip(np.hypot(fc, fs), 0, 1))
            for m, (th, coh) in fl.items():
                err = orient_err(th[fm], th_g[fm])
                top = coh[fm] >= np.median(coh[fm])
                R["flow"][m].append(dict(err_mean=float(err.mean()), within15=float((err < 15).mean()),
                                         err_confident_half=float(err[top].mean()) if top.any() else float("nan")))
                sc, lb = pooled["flow_mask"][m]
                sc.append(coh[::2, ::2].ravel()); lb.append(fm[::2, ::2].ravel())

        # ---------------- thickness
        tube = s["radius"] > 0
        if tube.sum() > 50:
            rad_gt = s["radius"]
            tk = {"local thickness, hybrid height": PR.thickness(z)[0],
                  "local thickness, true height (ceiling)": PR.thickness(h_true)[0]}
            if L is not None:
                tk["learned head"] = L["thick"]
            for m, r_ in tk.items():
                R["thickness"][m].append(dict(r=pearson(r_, rad_gt, tube), mae_px=float(np.abs(r_[tube] - rad_gt[tube]).mean()),
                                              object_iou=iou(r_ > 0.5, tube)))

        # ---------------- roughness / metal
        if L is not None:
            R["rough"]["learned head"].append(dict(mae=float(np.abs(L["rough"] - s["rough"]).mean())))
            R["metal"]["learned head"].append(dict(iou=iou(L["metal"] > 0.5, s["metal"] > 0.5),
                                                  mae=float(np.abs(L["metal"] - s["metal"]).mean())))
            sc, lb = pooled["metal"]["learned head"]
            sc.append(L["metal"][::2, ::2].ravel()); lb.append((s["metal"] > 0.5)[::2, ::2].ravel())
        R["rough"]["constant 0.55"].append(dict(mae=float(np.abs(0.55 - s["rough"]).mean())))
        R["metal"]["constant (metal fraction)"].append(dict(mae=float(np.abs(0.3 - s["metal"]).mean())))

        # ---------------- derived masks: estimated geometry vs true geometry
        der = {
            "snow / dust order": (PR.snow_order(B["n"], z), PR.snow_order(n_true, h_true)),
            "wet order": (PR.wet_order(z, B["n"]), PR.wet_order(h_true, n_true)),
            "dissolve order": (PR.dissolve_order(z), PR.dissolve_order(h_true)),
            "rim": (PR.rim(B["n"]), PR.rim(n_true)),
            "edge wear (convex)": (PR.pos_norm(-PR.curvature(z, 1.5)), PR.pos_norm(-PR.curvature(h_true, 1.5))),
            "low fog": (PR.smoothstep(0.55, 0.15, PR.norm01(ndi.gaussian_filter(z, 2))),
                        PR.smoothstep(0.55, 0.15, PR.norm01(ndi.gaussian_filter(h_true, 2)))),
        }
        for m, (e, g) in der.items():
            R["derived"][m].append(dict(r=pearson(e, g)))

        if sheet_dir and len(examples) < 4 and s["emit"].max() > 0 and fm.sum() > 2000:
            examples.append(dict(img=img, gt_ao=gt_ao, ao=cands["hybrid height, radius 32 (default)"], ao_l=cands.get("learned head"),
                                 cav_gt=np.maximum(lap_t, 0), cav=cs.get("lap_x_shading"), cav_l=cs.get("learned head"),
                                 sh_gt=sh_gt.astype(np.float32), sh=shc.get("ratio x geometric, estimated light") if sh_gt.mean() > 0.002 else None,
                                 sh_l=shc.get("learned head") if sh_gt.mean() > 0.002 else None,
                                 flow_gt=(th_g, fm.astype(np.float32)), flow=fl["structure tensor: luminance + height"], flow_l=fl.get("learned head"),
                                 part=part, edges=ed["albedo colour + relief creases"], edges_l=ed.get("learned head"),
                                 rad=s["radius"], thick=PR.thickness(z)[0], thick_l=L["thick"] if L is not None else None))
        if (j + 1) % 25 == 0:
            print(f"  {j + 1}/{len(ts)} images, {(time.time() - t0) / (j + 1):.2f} s/image", flush=True)
    return summarise(R, pooled), examples


def summarise(R, pooled):
    S = {}
    for prop, meths in R.items():
        S[prop] = {}
        for m, recs in meths.items():
            if prop == "parts":
                thr = sorted(recs[0]["pr"])
                best = None
                for t in thr:
                    P = np.mean([r["pr"][t][0] for r in recs]); Rc = np.mean([r["pr"][t][1] for r in recs])
                    F = 2 * P * Rc / max(1e-9, P + Rc)
                    if best is None or F > best[0]:
                        best = (F, P, Rc, t)
                S[prop][m] = dict(boundary_f=best[0], precision=best[1], recall=best[2], threshold=best[3],
                                  covering=float(np.mean([r["covering"] for r in recs])),
                                  segments_per_part=float(np.mean([r["n_segments"] / max(1, r["n_parts"]) for r in recs])), n=len(recs))
                continue
            keys = recs[0].keys()
            S[prop][m] = {k: float(np.nanmean([r[k] for r in recs if k in r])) for k in keys}
            if prop == "light":
                S[prop][m]["az_err_median"] = float(np.median([r["az_err"] for r in recs]))
                S[prop][m]["az_within_30"] = float(np.mean([r["az_err"] < 30 for r in recs]))
            S[prop][m]["n"] = len(recs)
    for prop, meths in pooled.items():
        S.setdefault(prop, {})
        for m, (sc, lb) in meths.items():
            S[prop].setdefault(m, {})["ap"] = average_precision(np.concatenate(sc), np.concatenate(lb))
    return S


def to_markdown(S):
    cols = {
        "ao": ["r", "fit_mae", "ap", "n"], "cavity": ["ap", "spearman", "n"], "cavity_wide": ["ap"], "convex": ["ap"],
        "shadow": ["iou", "ap", "n"], "light": ["az_err", "az_err_median", "az_within_30", "el_err", "n"],
        "emitters": ["precision", "recall", "f1", "count_err", "n"],
        "parts": ["boundary_f", "precision", "recall", "threshold", "covering", "segments_per_part", "n"],
        "flow": ["err_mean", "within15", "err_confident_half", "n"], "flow_mask": ["ap"],
        "thickness": ["r", "mae_px", "object_iou", "n"], "rough": ["mae", "n"], "metal": ["iou", "mae", "ap", "n"],
        "derived": ["r", "n"],
    }
    md = []
    for prop, meths in S.items():
        cs = cols.get(prop, sorted({k for v in meths.values() for k in v}))
        md += [f"### {prop}", "", "| method | " + " | ".join(cs) + " |", "|---|" + "---|" * len(cs)]
        for m, v in meths.items():
            md.append(f"| {m} | " + " | ".join(("%.3f" % v[c]) if isinstance(v.get(c), float) else str(v.get(c, "–")) for c in cs) + " |")
        md.append("")
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--base", default="models/pbr_net_v2_jax.pkl")
    ap.add_argument("--learned", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    S, ex = run(a.test, a.base, a.learned, a.limit, sheet_dir=os.path.dirname(a.out))
    json.dump(S, open(a.out, "w"), indent=1, default=float)
    open(os.path.splitext(a.out)[0] + ".md", "w").write(to_markdown(S))
    np.save(os.path.splitext(a.out)[0] + "_examples.npy", np.array(ex, dtype=object), allow_pickle=True)
    print(to_markdown(S))


if __name__ == "__main__":
    main()
