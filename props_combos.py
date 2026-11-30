"""Second-round tests: combinations suggested by the first evaluation (light, shadow, AO, cavity, parts)."""
import sys, math, json, numpy as np
from scipy import ndimage as ndi
import torch
import props as PR
import model_torch as MT
from data import Shards
from evaluate import NetRunner, average_precision
from evaluate_props import base_estimates, pearson, iou, circ_err_deg, boundary_pr, thin_edges, covering

test = sys.argv[1] if len(sys.argv) > 1 else "data/props/test/shard_*"
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 150
ts = Shards(test, limit=limit)
base = NetRunner("models/pbr_net_v2_jax.pkl")
ck = torch.load("runs/props/v3/ckpt_best.pt", map_location="cpu")
m = MT.UNet(cues="both", width="xs", norm=True, props=True); m.load_state_dict(ck.get("ema") or ck["model"]); m.eval()
R = {}
pool = {}
def add(k, v): R.setdefault(k, []).append(v)
def addp(k, s, l): pool.setdefault(k, ([], [])); pool[k][0].append(s[::2, ::2].ravel()); pool[k][1].append(l[::2, ::2].ravel())
for j in range(len(ts)):
    s = ts.sample(j)
    img = s["render"]
    B = base_estimates(img, base)
    L = PR.predict_learned(m, img)
    az_t, el_t = math.radians(s["meta"]["az"]), math.radians(s["meta"]["el"])
    # light: azimuth from the shading fit, elevation from the network; and fits on the v3 normals
    az_s, el_s, conf = PR.light_from_shading(img, B["n"], B["albedo"], B["glow"])
    Lv = L["light"]; az_l, el_l = math.atan2(Lv[1], Lv[0]), math.asin(np.clip(Lv[2], -1, 1))
    az_s3, el_s3, _ = PR.light_from_shading(img, L["normal"], L["albedo"], np.clip(L["emissive"], 0, 1))
    for name, a, e in (("fit az + net el", az_s, el_l), ("fit on v3 normals", az_s3, el_s3), ("fit v3 az + net el", az_s3, el_l),
                       ("net", az_l, el_l), ("fit (v2)", az_s, el_s)):
        add(f"light/{name}/az", circ_err_deg(math.degrees(a), math.degrees(az_t)))
        add(f"light/{name}/el", abs(math.degrees(e) - math.degrees(el_t)))
        if el_t < math.radians(60):
            add(f"light/{name}/az_el<60", circ_err_deg(math.degrees(a), math.degrees(az_t)))
    # shadow combos
    sh_gt = s["shadow"] < 0.5
    if sh_gt.mean() > 0.002:
        ratio = PR.shadow_ratio(img, B["albedo"], B["n"], az_s, el_l)
        geo = 1 - PR.cast_shadow(B["z"], az_s, el_l)
        cands = {"net": L["shadow"], "net max ratio": np.maximum(L["shadow"], ratio), "net mean ratio": 0.5 * (L["shadow"] + ratio),
                 "ratio x geo (fit az + net el)": np.sqrt(ratio * (0.3 + 0.7 * geo))}
        for k, v in cands.items():
            addp(f"shadow/{k}", v, sh_gt)
            best = max(iou(v > t, sh_gt) for t in (0.2, 0.3, 0.4, 0.5))
            add(f"shadow/{k}/iou_best_thr", best)
            add(f"shadow/{k}/iou_0.3", iou(v > 0.3, sh_gt))
    # AO combos
    gt = s["ao"]
    hao = PR.ao(B["z"]); z3 = None
    add("ao/net", pearson(L["ao"], gt)); add("ao/blend", pearson(0.5 * (L["ao"] + hao), gt)); add("ao/height", pearson(hao, gt))
    add("ao/net x height", pearson(L["ao"] * hao, gt))
    # cavity combos (ground truth as in evaluate_props)
    lap_t = ndi.gaussian_laplace(s["height"], 1.5)
    cav_gt = lap_t > 0.12
    lap = PR.pos_norm(PR.curvature(B["z"], 1.5))
    cn = np.clip(L["curv"], 0, 1)
    for k, v in (("net", cn), ("net + laplacian", 0.5 * (cn + lap)), ("sqrt(net x laplacian)", np.sqrt(cn * lap)), ("max", np.maximum(cn, lap))):
        addp(f"cavity/{k}", v, cav_gt)
    # parts: learned edges threshold for segments
    part = s["part"]
    for thr in (0.25, 0.35, 0.5):
        seg = PR.segments(L["edges"], thresh=thr)
        add(f"parts/learned segments thr {thr}/covering", covering(seg, part))
        add(f"parts/learned segments thr {thr}/seg_per_part", seg.max() / max(1, len(np.unique(part))))
    seg = PR.segments(PR.part_edges(img, None, B["z"]), thresh=0.25)
    add("parts/classical image colour + relief/covering", covering(seg, part))
out = {k: float(np.nanmean(v)) for k, v in R.items()}
for k in [k for k in R if k.startswith("light/") and k.endswith("/az")]:
    out[k + "_median"] = float(np.median(R[k]))
for k, (sc, lb) in pool.items():
    out[k + "/ap"] = average_precision(np.concatenate(sc), np.concatenate(lb))
for k in sorted(out):
    print(f"{k:60s} {out[k]:.3f}")
json.dump(out, open("results/props/combos.json", "w"), indent=1)
