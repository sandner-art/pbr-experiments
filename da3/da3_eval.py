"""What scene depth adds to the generator: low fog, large-scale height, normals (broad shape from depth), and the
ground fit, with perfect, degraded or Depth Anything 3 depth.

    # ceilings and robustness, no depth model needed (runs on a CPU)
    python da3/da3_eval.py --depth perfect   --out results/da3/perfect.json
    python da3/da3_eval.py --depth blurred:4 --out results/da3/blurred.json
    python da3/da3_eval.py --depth warped:0.5 --out results/da3/warped.json
    # the real thing (NVIDIA GPU): textures + your backgrounds as contact sheets
    python da3/da3_eval.py --depth da3:depth-anything/DA3MONO-LARGE --images path/to/backgrounds --sheets results/da3/sheets
    python da3/da3_eval.py --depth onnx:da3mono_large_504x280.onnx                  # the exported model, as Unity runs it
    python da3/da3_eval.py --summary results/da3                                     # one table over the result files

Depth sources
    perfect      the true height as camera depth: d = D0 - h, a top-down camera with a 60 deg field of view (D0 from it)
    blurred:S    perfect, Gaussian-blurred by S px of a 256-px-wide image (fine relief and occlusion steps lost, like a
                 depth model at lower resolution)
    warped:A     blurred:4 plus a smooth error field in log depth with A x the depth's own log spread (sigma = 1/6 of
                 the image): the low-frequency scale error of monocular depth (A = 0.1 is roughly a 10 % relative
                 error on a scene whose log depth spreads by 1)
    da3:<id>     Depth Anything 3 through the official package (da3_maps.TorchDA3), --process-res
    onnx:<path>  an exported model (fixed size) through ONNX Runtime

Sections
    textures   the procedural property test set (data/props/test): ground truth height and normals. The base estimates
               are the shipped pipeline's (network + hybrid relief). Reported per height-like map: low fog r and IoU
               against fog from the true height (the generator's FogLow mask), large-scale height r (sigma = W/16), and
               the normal angular error at the best strength with "Broad shape from depth" 0 / 0.5 / 1.
    scenes     synthetic perspective scenes (384 x 216; ground + boxes + sky, camera pitch 5-89 deg, field of view 40-80):
               ground tilt error, top-down classification, and ground height (above the plane, and in the local-ground
               mode) and low fog against what perfect depth gives. Depth only, so for perfect / blurred / warped.
    images     --images with a model source: contact sheets (image, nearness, sky, ground height, depth edges, low fog
               from the relief vs from depth, distance fog) and timings / peak VRAM.
"""
import argparse, glob, json, math, os, sys, time
from collections import defaultdict
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)

import depth_tools as DT
from props import norm01
from methods import slopes_to_normal, frankot_chellappa
from evaluate import NetRunner, ang_err, best_strength

FOV_TEX = 60.0


# ------------------------------------------------------------------ helpers
def pearson(a, b, m=None):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if m is not None:
        a, b = a[m.ravel()], b[m.ravel()]
    if a.size < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum())) if (a | b).any() else float("nan")


def height_to_unit(z):
    """Maps.HeightToUnit: the relief high-passed at sigma = W/8, robust to 0..1 (what the shipped masks use)."""
    H, W = z.shape
    t = z - ndi.gaussian_filter(z, max(W, H) / 8.0, mode="reflect")
    lo, hi = np.percentile(t, 0.5), np.percentile(t, 99.5)
    return np.clip((t - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)


def smooth_field(shape, sigma, rng):
    n = ndi.gaussian_filter(rng.normal(size=shape), sigma, mode="reflect")
    return (n - n.mean()) / max(n.std(), 1e-12)


def degrade(depth, mode, rng, sky=None):
    """perfect / blurred:S / warped:A on a depth map (larger = farther). Sky pixels are filled first, as Prepare does."""
    d = depth.astype(np.float64).copy()
    if sky is not None and (sky >= 0.3).any():
        d[sky >= 0.3] = np.percentile(d[sky < 0.3], 99)
    kind, _, arg = mode.partition(":")
    if kind == "perfect":
        return d.astype(np.float32)
    H, W = d.shape
    k = max(W, H) / 256.0                                    # sizes are pixels of a 256-pixel-wide image
    if kind == "blurred":
        return ndi.gaussian_filter(d, float(arg or 4) * k, mode="reflect").astype(np.float32)
    if kind == "warped":
        A = float(arg or 0.5)
        l = np.log(np.maximum(ndi.gaussian_filter(d, 4.0 * k, mode="reflect"), 1e-9))
        l = l + A * l.std() * smooth_field(d.shape, max(W, H) / 6.0, rng)
        return np.exp(l).astype(np.float32)
    raise ValueError(mode)


class ModelDepth:
    def __init__(self, spec, process_res):
        import da3_maps as M
        kind, _, arg = spec.partition(":")
        self.M, self.res = M, process_res
        self.r = M.OnnxDA3(arg) if kind == "onnx" else M.TorchDA3(arg)
        self.name, self.times = self.r.name, []

    def __call__(self, img01):
        rgb = (np.clip(img01, 0, 1) * 255 + 0.5).astype(np.uint8)
        out = self.r(rgb, self.res)
        self.times.append(out["seconds"])
        return out

    def peak_vram_mb(self):
        r = self.r
        if hasattr(r, "torch") and r.dev.type == "cuda":
            return r.torch.cuda.max_memory_allocated() / 2 ** 20
        return None


def scene_from(out, W, H, fov_deg):
    """Model output -> DepthTools scene at (W, H) (bilinear, as DepthTools.Prepare resizes)."""
    def rs(a):
        return ndi.zoom(a, (H / a.shape[0], W / a.shape[1]), order=1, mode="nearest", grid_mode=True).astype(np.float32)
    sky = rs(out["sky"]) if out.get("sky") is not None else None
    fov = float(out["fov"][0]) if out.get("fov") is not None else 0.0
    sc = DT.prepare(rs(out["depth"]), True, sky, fov_v=fov, fallback_fov_deg=fov_deg)
    DT.fit_ground(sc)
    return sc


# ------------------------------------------------------------------ textures
def eval_textures(test, base_path, depth_mode, model, limit, rng):
    from data import Shards
    from evaluate_props import base_estimates
    ts = Shards(test, limit=limit or None)
    net = NetRunner(base_path)
    R = defaultdict(lambda: defaultdict(list))
    flags = defaultdict(list)
    t0 = time.time()
    for j in range(len(ts)):
        s = ts.sample(j)
        img, h, n_true = s["render"], s["height"].astype(np.float32), s["normal"]
        Hh, Ww = h.shape
        B = base_estimates(img, net)
        z, p, q = B["z"], B["p"], B["q"]
        if model is None:
            D0 = (Ww / 2) / math.tan(math.radians(FOV_TEX) / 2)
            d = degrade(D0 - h, depth_mode, rng)
            sc = DT.prepare(d, True, None, fov_v=math.radians(FOV_TEX))
            DT.fit_ground(sc)
        else:
            sc = scene_from(model(img), Ww, Hh, FOV_TEX)
        g01 = sc.get("ground01")
        flags["ground fitted"].append(g01 is not None)
        flags["top-down"].append(bool(sc.get("top_down", False)))
        hl = g01 if g01 is not None else sc["near01"]

        # broad shape from depth on the base slopes (the generator applies it to top-down art)
        shaped = {}
        for amt in (0.5, 1.0):
            p2, q2, sca = DT.shape_from_depth(p, q, hl, amt)
            shaped[amt] = (p2, q2, sca)
        flags["shape applied"].append(shaped[1.0][2] > 0)
        z_shaped = frankot_chellappa(*shaped[1.0][:2]) if shaped[1.0][2] > 0 else z
        p_t, q_t, _ = DT.shape_from_depth(p, q, h, 1.0)

        cands = {
            "relief, as shipped (high-passed)": height_to_unit(z),
            "relief, full band": norm01(z),
            "depth: nearness": sc["near01"],
            "depth: height above ground": hl,
            "relief + broad shape from depth": norm01(z_shaped),
        }
        gt_fog = DT.fog_low(norm01(h))
        gt_ls = ndi.gaussian_filter(h, Ww / 16.0, mode="reflect")
        for k, c in cands.items():
            f = DT.fog_low(c)
            R["low fog r"][k].append(pearson(f, gt_fog))
            R["low fog IoU"][k].append(iou(f > 0.5, gt_fog > 0.5))
            R["large-scale height r"][k].append(pearson(ndi.gaussian_filter(c, Ww / 16.0, mode="reflect"), gt_ls))
            R["height r (full band)"][k].append(pearson(c, h))

        def err(pp, qq):
            k_ = best_strength(pp, qq, n_true)
            return float(ang_err(slopes_to_normal(pp, qq, k_), n_true).mean())
        R["normal error (deg)"]["broad shape 0 (off)"].append(err(p, q))
        R["normal error (deg)"]["broad shape 0.5"].append(err(*shaped[0.5][:2]))
        R["normal error (deg)"]["broad shape 1"].append(err(*shaped[1.0][:2]))
        R["normal error (deg)"]["broad shape 1 from the true height (ceiling)"].append(err(p_t, q_t))
        if (j + 1) % 25 == 0:
            print(f"  textures {j + 1}/{len(ts)}, {(time.time() - t0) / (j + 1):.2f} s/image", flush=True)
    S = {m: {k: float(np.nanmean(v)) for k, v in d.items()} for m, d in R.items()}
    S["flags"] = {k: float(np.mean(v)) for k, v in flags.items()}
    S["images"] = len(ts)
    return S


# ------------------------------------------------------------------ scenes
def render_scene(W, H, fov_deg, pitch_deg, cam_h=1.5, boxes=()):
    """Depth (z along the view axis) of a camera at cam_h pitched down by pitch_deg over the ground y = 0 with boxes
    (x0, x1, z0, z1, height); returns depth, sky score, true height above ground (nan for sky)."""
    f = (H / 2) / math.tan(math.radians(fov_deg) / 2)
    th = math.radians(pitch_deg)
    v, u = np.mgrid[0:H, 0:W] + 0.5
    dc = np.stack([(u - W / 2) / f, -(v - H / 2) / f, np.ones_like(u)], -1)
    R = np.array([[1, 0, 0], [0, math.cos(th), -math.sin(th)], [0, math.sin(th), math.cos(th)]])
    dw = dc @ R.T
    o = np.array([0, cam_h, 0.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dw[..., 1] < -1e-9, -cam_h / dw[..., 1], np.inf)
    for (x0, x1, z0, z1, bh) in boxes:
        tmin = np.zeros(u.shape); tmax = np.full(u.shape, np.inf)
        for ax, lo, hi in ((0, x0, x1), (1, 0.0, bh), (2, z0, z1)):
            dd = dw[..., ax]
            inside = (o[ax] >= lo) & (o[ax] <= hi)
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (lo - o[ax]) / dd, (hi - o[ax]) / dd
            a, b = np.minimum(t1, t2), np.maximum(t1, t2)
            par = np.abs(dd) < 1e-12
            tmin = np.maximum(tmin, np.where(par, np.where(inside, -np.inf, np.inf), a))
            tmax = np.minimum(tmax, np.where(par, np.where(inside, np.inf, -np.inf), b))
        hit = (tmax >= tmin) & (tmin > 0) & (tmin < t)
        t = np.where(hit, tmin, t)
    pw = o + dw * t[..., None]
    hh = np.where(np.isfinite(t), pw[..., 1], np.nan)
    sky = (~np.isfinite(t)).astype(np.float32)
    return np.where(np.isfinite(t), t, 0.0).astype(np.float32), sky, hh


def random_scene(rng, W=384, H=216):
    pitch = float(rng.uniform(5, 89))
    fov = float(rng.uniform(40, 80))
    reach = 1.5 / math.tan(math.radians(max(pitch, 8)))
    boxes = []
    for _ in range(int(rng.integers(2, 7))):
        cz = rng.uniform(0.5, 2.5) * max(reach, 0.6)
        cx = rng.uniform(-0.6, 0.6) * cz * math.tan(math.radians(fov / 2)) * W / H
        sx, sz = rng.uniform(0.1, 0.5) * cz * 0.4, rng.uniform(0.1, 0.5) * cz * 0.4
        boxes.append((cx - sx, cx + sx, cz - sz, cz + sz, float(rng.uniform(0.1, 0.8)) * min(1.0, cz * 0.4)))
    return pitch, fov, boxes


def eval_scenes(n, depth_mode, seed, W=384, H=216):
    """Each scene's reference is what perfect depth gives (true height above the ground / its 99th percentile, sky = 1),
    so the scores measure how much of that survives the degraded depth. Scenes and errors come from their own seed, so
    every depth source sees the same scenes. Ground height and low fog are scored for the default (auto: the plane for
    top-down views, the local ground for perspective) and for both modes forced."""
    rng = np.random.default_rng(1000 + seed)
    rows = []
    for i in range(n):
        pitch, fov, boxes = random_scene(rng, W, H)
        d, sky, hh = render_scene(W, H, fov, pitch, boxes=boxes)
        has_sky = sky.mean() > 0.002
        dd = degrade(d, depth_mode, rng, sky if has_sky else None)
        sc = DT.prepare(dd, True, sky if has_sky else None, fov_v=math.radians(fov))
        ok = DT.fit_ground(sc)                                   # the default (auto)
        alt = {}
        for m in ("plane", "local"):
            alt[m] = DT.prepare(dd, True, sky if has_sky else None, fov_v=math.radians(fov))
            DT.fit_ground(alt[m], mode=m)
        true_tilt = 90 - pitch
        valid = np.isfinite(hh) & (sky < 0.5)
        ht = np.where(valid, hh, 0.0)
        g_ref = np.clip(ht / max(np.percentile(ht[valid], 99), 1e-9), 0, 1)
        if has_sky:
            g_ref = np.maximum(g_ref, DT.smooth32(0.2, 0.4, sky))
        f_r = DT.fog_low(g_ref.astype(np.float32))
        if ok:
            r = pearson(sc["ground01"], g_ref, valid)
            r_m = {m: pearson(alt[m]["ground01"], g_ref, valid) for m in alt}
            fog_m = {m: pearson(DT.fog_low(alt[m]["ground01"]), f_r, valid) for m in alt}
            f_e = DT.fog_low(sc["ground01"])
            fog_r, fog_iou = pearson(f_e, f_r, valid), iou((f_e > 0.5) & valid, (f_r > 0.5) & valid)
        else:
            r = fog_r = fog_iou = float("nan")
            r_m = fog_m = {"plane": float("nan"), "local": float("nan")}
        rows.append(dict(pitch=pitch, fov=fov, ok=ok, tilt_err=abs(sc["tilt_deg"] - true_tilt) if ok else float("nan"),
                         top_down_ok=(sc.get("top_down", False) == (true_tilt < DT.TOP_DOWN_DEG)) if ok else False, r=r, r_plane=r_m["plane"], r_local=r_m["local"], fog_plane=fog_m["plane"], fog_local=fog_m["local"],
                         fog_r=fog_r, fog_iou=fog_iou, sky=float(sky.mean())))
    a = lambda k: np.array([x[k] for x in rows], np.float64)
    te = a("tilt_err")
    return {"scenes": n, "ground fitted": float(a("ok").mean()), "tilt error median (deg)": float(np.nanmedian(te)),
            "tilt error 90th pct (deg)": float(np.nanpercentile(te, 90)), "top-down flag correct": float(a("top_down_ok").mean()),
            "ground height r (median)": float(np.nanmedian(a("r"))), "ground height r (10th pct)": float(np.nanpercentile(a("r"), 10)),
            "ground height r mean": float(np.nanmean(a("r"))),
            "ground height r, plane (median)": float(np.nanmedian(a("r_plane"))), "ground height r, local (median)": float(np.nanmedian(a("r_local"))),
            "low fog r (median)": float(np.nanmedian(a("fog_r"))), "low fog IoU (median)": float(np.nanmedian(a("fog_iou"))),
            "low fog r mean": float(np.nanmean(a("fog_r"))),
            "low fog r, plane (median)": float(np.nanmedian(a("fog_plane"))), "low fog r, local (median)": float(np.nanmedian(a("fog_local")))}


# ------------------------------------------------------------------ images (contact sheets)
def eval_images(paths, model, base_path, sheet_dir, fov_deg, max_side=768):
    from PIL import Image
    from evaluate_props import base_estimates
    net = NetRunner(base_path) if base_path else None
    os.makedirs(sheet_dir, exist_ok=True)
    out = []
    for path in paths:
        im = Image.open(path).convert("RGB")
        s = min(1.0, max_side / max(im.size))
        im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS) if s < 1 else im
        img = np.asarray(im, np.float32) / 255.0
        H, W = img.shape[:2]
        r = model(img)
        sc = scene_from(r, W, H, fov_deg)
        tiles = [("image", img), ("nearness", sc["near01"]), ("sky", sc["sky01"] if sc["sky01"] is not None else np.zeros((H, W))),
                 ("height above ground", sc.get("ground01", sc["near01"])), ("depth edges", DT.edges(sc))]
        if net is not None:
            B = base_estimates(img, net)
            tiles.append(("low fog: relief (shipped)", DT.fog_low(height_to_unit(B["z"]))))
        tiles.append(("low fog: ground height", DT.fog_low(sc.get("ground01", sc["near01"]))))
        tiles.append(("distance fog", DT.smooth32(0.3, 0.9, sc["dist01"])))
        name = os.path.splitext(os.path.basename(path))[0]
        sheet(tiles, os.path.join(sheet_dir, name + "_depth_sheet.jpg"))
        out.append(dict(image=path, tilt_deg=sc.get("tilt_deg"), top_down=sc.get("top_down"), sky=float((sc["sky01"] > 0.5).mean()) if sc["sky01"] is not None else 0.0,
                        fov_v_deg=math.degrees(sc["fov_v"])))
        print(f"  {path}: tilt {sc.get('tilt_deg', float('nan')):.1f} deg, top-down {sc.get('top_down')}, sky {out[-1]['sky']:.0%}", flush=True)
    return out


def sheet(tiles, path, cols=4, tw=384):
    from PIL import Image, ImageDraw
    h0, w0 = tiles[0][1].shape[:2]
    th = max(1, round(tw * h0 / w0))
    rows = (len(tiles) + cols - 1) // cols
    S = Image.new("RGB", (cols * tw, rows * (th + 18)), (24, 24, 24))
    dr = ImageDraw.Draw(S)
    for i, (label, a) in enumerate(tiles):
        a = np.asarray(a, np.float32)
        a = np.repeat(a[..., None], 3, 2) if a.ndim == 2 else a
        t = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((tw, th), Image.BILINEAR)
        x, y = (i % cols) * tw, (i // cols) * (th + 18)
        S.paste(t, (x, y + 18))
        dr.text((x + 4, y + 3), label, fill=(230, 230, 230))
    S.save(path, quality=90)


# ------------------------------------------------------------------ report
def markdown(S):
    L = [f"# Scene depth evaluation: {S['depth']}", ""]
    if "textures" in S:
        T = S["textures"]
        L += [f"## Textures ({T['images']} procedural test images)", "",
              "ground fitted {:.0%}, top-down {:.0%}, broad shape applied {:.0%}".format(T["flags"]["ground fitted"], T["flags"]["top-down"], T["flags"]["shape applied"]), ""]
        keys = list(T["low fog r"].keys())
        L += ["| height-like map | low fog r | low fog IoU | large-scale height r | height r |", "|---|---|---|---|---|"]
        for k in keys:
            L.append(f"| {k} | {T['low fog r'][k]:.3f} | {T['low fog IoU'][k]:.3f} | {T['large-scale height r'][k]:.3f} | {T['height r (full band)'][k]:.3f} |")
        L += ["", "| normals | mean angular error (deg, best strength) |", "|---|---|"]
        for k, v in T["normal error (deg)"].items():
            L.append(f"| {k} | {v:.2f} |")
        L.append("")
    if "scenes" in S:
        L += ["## Synthetic perspective scenes", "", "| metric | value |", "|---|---|"]
        for k, v in S["scenes"].items():
            L.append(f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |")
        L.append("")
    if "model" in S:
        L += ["## Model", "", "```", json.dumps(S["model"], indent=1), "```", ""]
    return "\n".join(L)


def summary(folder):
    """One table across the result files in a folder (perfect, blurred:S, warped:A, model runs)."""
    G = "depth: height above ground"
    runs = []
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        try:
            S = json.load(open(f))
        except Exception:
            continue
        if "depth" in S:
            runs.append(S)
    order = lambda S: (0 if S["depth"] == "perfect" else 1 if S["depth"].startswith("blurred") else 2 if S["depth"].startswith("warped") else 3,
                       float((S["depth"].split(":") + ["0"])[1]) if S["depth"].split(":")[0] in ("blurred", "warped") else 0)
    runs.sort(key=order)
    L = ["# Scene depth: what it adds", "",
         "From `da3/da3_eval.py`: 150 procedural test textures with true height and normals, 300 synthetic perspective scenes.",
         "Depth sources: the truth, the truth blurred by S px of a 256-px image, or warped by a smooth error of A x its log",
         "spread (A = 0.1 is roughly a 10 % relative error), and model runs (`da3:` / `onnx:`) where present.", ""]
    T0 = next((S["textures"] for S in runs if "textures" in S), None)
    if T0:
        rel = T0["low fog r"]["relief, as shipped (high-passed)"]
        rel_ls = T0["large-scale height r"]["relief, as shipped (high-passed)"]
        L += [f"Relief only (the shipped low fog): low fog r {rel:.3f}, large-scale height r {rel_ls:.3f}, normal error "
              f"{T0['normal error (deg)']['broad shape 0 (off)']:.2f} deg.", ""]
    L += ["Scenes: medians over the scenes; auto (the default) uses the plane for top-down views and the local ground for",
          "perspective ones. Textures are top-down, so they use the plane.", "",
          "| depth | textures: low fog r | low fog IoU | large-scale height r | normal error, broad shape 0.5 / 1 (deg) |"
          " scenes: tilt error median / 90 % (deg) | ground height r: auto (plane / local) | low fog r: auto (plane / local) | low fog IoU |",
          "|---|---|---|---|---|---|---|---|---|"]
    for S in runs:
        T, C = S.get("textures"), S.get("scenes")
        t = (f"{T['low fog r'][G]:.3f} | {T['low fog IoU'][G]:.3f} | {T['large-scale height r'][G]:.3f} | "
             f"{T['normal error (deg)']['broad shape 0.5']:.2f} / {T['normal error (deg)']['broad shape 1']:.2f}") if T else "— | — | — | —"
        c = (f"{C['tilt error median (deg)']:.2f} / {C['tilt error 90th pct (deg)']:.2f} | {C['ground height r (median)']:.3f} "
             f"({C.get('ground height r, plane (median)', float('nan')):.3f} / {C.get('ground height r, local (median)', float('nan')):.3f}) | "
             f"{C['low fog r (median)']:.3f} ({C.get('low fog r, plane (median)', float('nan')):.3f} / {C.get('low fog r, local (median)', float('nan')):.3f}) | "
             f"{C['low fog IoU (median)']:.3f}") if C else "— | — | — | —"
        L.append(f"| {S['depth']} | {t} | {c} |")
    L += ["", "Model runs:", ""]
    for S in runs:
        if "model" in S:
            L.append("- " + json.dumps(S["model"]))
    if not any("model" in S for S in runs):
        L.append("- none yet (run `--depth da3:depth-anything/DA3MONO-LARGE` on a GPU)")
    md = "\n".join(L) + "\n"
    open(os.path.join(folder, "DA3_RESULTS.md"), "w").write(md)
    print(md)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--summary":
        return summary(sys.argv[2])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", default="perfect", help="perfect | blurred:S | warped:A | da3:<model id> | onnx:<path>")
    ap.add_argument("--test", default=os.path.join(ROOT, "data/props/test/shard_*"))
    ap.add_argument("--base", default=os.path.join(ROOT, "models/pbr_net_v3.onnx"), help="the shipped base network")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--scenes", type=int, default=200, help="synthetic perspective scenes (depth-only sources)")
    ap.add_argument("--images", nargs="*", default=[], help="backgrounds (files / folders) for contact sheets (model sources)")
    ap.add_argument("--sheets", default=os.path.join(ROOT, "results/da3/sheets"))
    ap.add_argument("--process-res", type=int, default=504)
    ap.add_argument("--fov", type=float, default=60.0, help="fallback field of view for model sources without a camera head")
    ap.add_argument("--skip-textures", action="store_true")
    ap.add_argument("--merge", action="store_true", help="with --out: keep the other sections of an existing result file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    is_model = a.depth.split(":")[0] in ("da3", "onnx")
    model = ModelDepth(a.depth, a.process_res) if is_model else None
    S = dict(depth=a.depth)
    if not a.skip_textures:
        S["textures"] = eval_textures(a.test, a.base, a.depth, model, a.limit, rng)
    if not is_model and a.scenes:
        S["scenes"] = eval_scenes(a.scenes, a.depth, a.seed)
    if is_model and a.images:
        import da3_maps as M
        S["images"] = eval_images(M.gather(a.images), model, a.base, a.sheets, a.fov)
    if is_model:
        t = np.array(model.times[1:] or model.times)
        S["model"] = dict(name=model.name, precision=model.r.precision, process_res=a.process_res,
                          ms_per_image_median=float(np.median(t) * 1000), peak_vram_mb=model.peak_vram_mb())
    if a.merge and a.out and os.path.exists(a.out):
        old = json.load(open(a.out))
        old.update({k: v for k, v in S.items() if k != "depth"})
        S = old
    md = markdown(S)
    print(md)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(S, open(a.out, "w"), indent=1)
        open(os.path.splitext(a.out)[0] + ".md", "w").write(md)


if __name__ == "__main__":
    main()
