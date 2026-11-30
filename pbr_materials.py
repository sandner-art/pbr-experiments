"""
Real PBR materials -> shards with ground truth, by relighting them with the same renderer as synth.py.

Each material's own normal map is the ground truth; its displacement (scaled to agree with the normal map)
casts the shadows and AO; base colour is the albedo. This gives a test set (and optional training data) made
of real, scanned or artist-made surfaces instead of procedural ones.

With --props (the default) the shards also carry the property targets the multi-head network trains on: the
material's own roughness and metalness, the renderer's cast shadow and AO, and the curvature of the height;
part ids, emitter ids, flow and tube radius are not known for a material, so they are stored as zeros and
listed as unknown per sample ("known" in meta.json); train.py leaves them out of the loss for those samples.

  # folders of materials (ambientCG, Poly Haven, your own): one sub-folder per material
  python pbr_materials.py --src ~/materials --out data/test_pbr --split test --crops 4 --res 512

  # MatSynth from Hugging Face (streams; keeps CC0 by default)
  python pbr_materials.py --hf gvecchio/MatSynth --hf-split test --out data/test_matsynth --limit 300

  # training shards for the material heads (train.py --train ... --train-weights ...)
  python pbr_materials.py --src data/mats/train --out data/props_mat/train --split train --crops 8 --res 256

File names are matched case-insensitively: basecolor|albedo|diffuse|color, normal (normalgl / normaldx),
height|displacement|disp, roughness|rough, metallic|metalness|metal, emission|emissive.
The normal-map convention (OpenGL / DirectX) is detected per material from its height map when there is one.
"""
import argparse, glob, json, math, os, re
import numpy as np
from PIL import Image

import synth
from methods import frankot_chellappa, grad
from data import ShardWriter, encode_props, PROP_NAMES

PATTERNS = {
    "basecolor": r"(base_?colou?r|albedo|diffuse|_col(or)?[_.]|_color)",
    "normal": r"(normal|_nrm|_nor[_.])",
    "height": r"(height|displacement|_disp)",
    "roughness": r"(roughness|_rough)",
    "metallic": r"(metallic|metalness|_metal)",
    "emission": r"(emission|emissive)",
}
EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr")


def find_maps(folder):
    files = [f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(EXT)]
    out = {}
    for kind, pat in PATTERNS.items():
        hits = [f for f in files if re.search(pat, os.path.basename(f).lower())]
        if kind == "normal":
            gl = [f for f in hits if "gl" in os.path.basename(f).lower()]
            hits = gl or hits
            if hits:
                out["normal_dx_hint"] = "dx" in os.path.basename(hits[0]).lower() and not gl
        if kind == "basecolor":
            hits = [f for f in hits if not re.search(PATTERNS["normal"], os.path.basename(f).lower())]
        if hits:
            out[kind] = sorted(hits, key=len)[0]
    return out


def load(path, mode):
    im = Image.open(path)
    if mode == "grey":
        a = np.asarray(im).astype(np.float32)
        if a.ndim == 3:
            a = a[..., 0]
        return a / (65535.0 if a.max() > 255 else 255.0)
    return np.asarray(im.convert("RGB")).astype(np.float32) / 255.0


def resize(a, size):
    if a.ndim == 2:
        return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize((size, size), Image.BILINEAR))
    return np.stack([resize(a[..., c], size) for c in range(a.shape[-1])], -1)


def decode_normal(rgb, dx):
    n = rgb * 2 - 1
    if dx:
        n[..., 1] *= -1
    n[..., 2] = np.clip(n[..., 2], 1e-3, None)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def height_from(normal, disp):
    """Height in pixel units consistent with the normal map: the displacement map scaled by the least-squares
    factor that matches its gradient to the normal map's slopes (integrated normals if there is no map)."""
    nz = np.clip(normal[..., 2], 1e-3, None)
    p, q = -normal[..., 0] / nz, normal[..., 1] / nz
    if disp is None:
        return frankot_chellappa(p, q), None
    gp, gq = grad(disp)
    k = float((p * gp + q * gq).sum() / ((gp * gp + gq * gq).sum() + 1e-12))
    return disp * k, k


def detect_dx(normal_rgb, disp):
    """True when the normal map's green channel disagrees with the height map (DirectX convention)."""
    if disp is None:
        return None
    n = normal_rgb * 2 - 1
    _, gq = grad(disp)
    return float((n[..., 1] * gq).mean()) < 0


def material_crops(maps, name, res, crops, rng, dx_hint=False, metal_missing="zero", relief_px=None):
    """Unlit crops of one material at res px: albedo, normal, height (px), roughness, metal, emission, known."""
    base = load(maps["basecolor"], "rgb")
    nrm = load(maps["normal"], "rgb")
    disp = load(maps["height"], "grey") if "height" in maps else None
    rough = load(maps["roughness"], "grey") if "roughness" in maps else None
    metal = load(maps["metallic"], "grey") if "metallic" in maps else None
    emis = load(maps["emission"], "rgb") if "emission" in maps else None
    S = min(base.shape[0], base.shape[1], nrm.shape[0], nrm.shape[1])
    for c in range(crops):
        # random scale (texel density) and position
        size = int(rng.uniform(res, max(res, S)))
        cs = int(round(S * res / size)) if size > res else S
        cs = max(16, min(cs, S))
        y0, x0 = rng.integers(0, base.shape[0] - cs + 1), rng.integers(0, base.shape[1] - cs + 1)
        crop = lambda a: None if a is None else resize(a[y0:y0 + cs, x0:x0 + cs], res)
        b, nr, d, r, m, e = map(crop, (base, nrm, disp, rough, metal, emis))
        d_px = d                                          # unitless; height_from fits the scale to the normals
        dx = detect_dx(nr, d_px)
        dx = dx_hint if dx is None else dx
        n = decode_normal(nr, dx)
        h, k = height_from(n, d_px)
        if d_px is None:
            # integrated normals drift at large scales (and across atlas seams): keep the local relief only, so
            # the cast shadows and AO come from the surface's own bumps
            from scipy import ndimage as ndi
            h = h - ndi.gaussian_filter(h, relief_px or res / 16.0, mode="reflect")
        rr = np.clip(r if r is not None else np.full((res, res), 0.6, np.float32), 0.05, 1)
        mm = ((m if m is not None else np.zeros((res, res), np.float32)) > 0.5).astype(np.float32)
        known = ["shadow", "ao", "curv", "light"] + (["rough"] if r is not None else []) + \
                (["metal"] if (m is not None or metal_missing == "zero") else []) + (["emissive"] if e is not None else [])
        em = (e * 4.0) if e is not None else np.zeros((res, res, 3), np.float32)
        yield dict(albedo=b.astype(np.float32), normal=n.astype(np.float32), height=(h - h.mean()).astype(np.float32), rough=rr.astype(np.float32),
                   metal=mm, emis=em.astype(np.float32), known=known,
                   meta=dict(material=name, crop=c, kind="pbr", directx=bool(dx), height_scale=k, crop_px=int(cs)))


def render_sample(c, rng):
    """Light one (crop or mosaic) material with the synthetic renderer -> a shard sample with property targets."""
    res = c["albedo"].shape[0]
    out = synth.render(c["height"], c["albedo"], c["rough"], c["metal"], c["emis"], rng, normal=c["normal"])
    albedo = out.pop("albedo_srgb", c["albedo"])                  # the painted base colour when stylized
    bd = c.get("backdrop")
    if bd is not None and bd.any():
        # a painted backdrop is not lit by the scene: its pixels stay as painted, with no shadow and no occlusion
        out["render"] = np.where(bd[..., None], c["albedo"], out["render"]).astype(np.float32)
        albedo = np.where(bd[..., None], c["albedo"], albedo).astype(np.float32)
        out["shadow"] = np.where(bd, 0, out["shadow"]).astype(np.float32)
        out["ao"] = np.where(bd, 1, out["ao"]).astype(np.float32)
    z = np.zeros((res, res), np.float32)
    gt = dict(theta=z, flow=z, part=z.astype(np.int32), emit=z.astype(np.int32), radius=z)
    return dict(render=out["render"], albedo=albedo, normal=c["normal"], emissive=np.clip(c["emis"].max(-1) / 2, 0, 1), height=c["height"],
                extras=encode_props(out["shadow"], out["ao"], c["rough"], c["metal"], gt),
                meta=dict(c["meta"], el=math.degrees(out["light"]["el"]), az=math.degrees(out["light"]["az"]), known=c["known"],
                          **({"style": out["style"]} if "style" in out else {})))


def material_samples(maps, name, res, crops, rng, dx_hint=False, metal_missing="zero", relief_px=None):
    for c in material_crops(maps, name, res, crops, rng, dx_hint, metal_missing, relief_px):
        yield render_sample(c, rng)


def region_labels(res, k, rng):
    """k regions over a res x res grid: warped Voronoi cells (organic) or nested axis-aligned splits (panels)."""
    from scipy import ndimage as ndi
    if rng.random() < 0.5:
        yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
        warp = [ndi.gaussian_filter(rng.normal(size=(res, res)).astype(np.float32), res / 10) for _ in range(2)]
        warp = [w / (np.abs(w).max() + 1e-6) * res * rng.uniform(0.02, 0.12) for w in warp]
        pts = rng.uniform(0, res, (k, 2))
        d = np.stack([(yy + warp[0] - py) ** 2 + (xx + warp[1] - px) ** 2 for py, px in pts])
        return d.argmin(0)
    lab = np.zeros((res, res), np.int64)
    boxes = [(0, 0, res, res, 0)]
    for i in range(1, k):
        j = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
        y0, x0, y1, x1, l = boxes.pop(j)
        if (y1 - y0) > (x1 - x0):
            cut = int(rng.uniform(0.3, 0.7) * (y1 - y0)) + y0
            boxes += [(y0, x0, cut, x1, l), (cut, x0, y1, x1, i)]
        else:
            cut = int(rng.uniform(0.3, 0.7) * (x1 - x0)) + x0
            boxes += [(y0, x0, y1, cut, l), (y0, cut, y1, x1, i)]
    for y0, x0, y1, x1, l in boxes:
        lab[y0:y1, x0:x1] = l
    return lab


def hsv(h, s, v):
    import colorsys
    return np.array(colorsys.hsv_to_rgb(h % 1.0, float(np.clip(s, 0, 1)), float(np.clip(v, 0, 1))), np.float32)


def backdrop(res, rng):
    """A painted backdrop (sRGB) that is no material: a sky gradient with a sun glow, soft haze / clouds, dust or stars
    over a gradient, or a flat UI panel. The networks called such areas metal in game art (sky, haze, card frames)."""
    from scipy import ndimage as ndi
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    kind = ["sky", "haze", "dust", "panel"][int(rng.integers(0, 4))]
    h0 = rng.random()
    c1 = hsv(h0, rng.uniform(0.15, 0.8), rng.uniform(0.05, 0.85))
    c2 = hsv(h0 + rng.uniform(-0.25, 0.25), rng.uniform(0.1, 0.8), rng.uniform(0.05, 0.95))
    ang = rng.uniform(-0.4, 0.4) + (np.pi / 2 if kind == "sky" else rng.uniform(0, 2 * np.pi))
    t = np.clip((xx - 0.5) * np.cos(ang) + (yy - 0.5) * np.sin(ang) + 0.5, 0, 1) ** rng.uniform(0.6, 1.8)
    img = c1 * (1 - t[..., None]) + c2 * t[..., None]

    def fbm(scales, amp=1.0):
        f = sum(ndi.gaussian_filter(rng.normal(size=(res, res)).astype(np.float32), res / sc) * (1 / i) for i, sc in enumerate(scales, 1))
        return (f - f.min()) / (f.max() - f.min() + 1e-6) * amp

    if kind == "sky":
        if rng.random() < 0.6:                                   # a sun or moon glow
            cy, cx, r = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.05, 0.4)
            g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))[..., None]
            img = img + g * hsv(rng.uniform(0.02, 0.15), rng.uniform(0.1, 0.6), 1.0) * rng.uniform(0.3, 1.0)
        img = img + (fbm([3, 6]) - 0.5)[..., None] * rng.uniform(0.0, 0.08)
    elif kind == "haze":
        f = fbm([2, 4, 8, 16])[..., None]
        c3 = hsv(h0 + rng.uniform(-0.1, 0.1), rng.uniform(0.0, 0.4), rng.uniform(0.3, 1.0))
        img = img * (1 - f * rng.uniform(0.3, 0.9)) + c3 * f * rng.uniform(0.3, 0.9)
    elif kind == "dust":
        img = img * rng.uniform(0.2, 0.8)
        dots = np.zeros((res, res), np.float32)
        n = int(rng.integers(20, 400))
        dots[rng.integers(0, res, n), rng.integers(0, res, n)] = rng.uniform(0.3, 1.0, n)
        dots = ndi.gaussian_filter(dots, rng.uniform(0.5, 1.5)) * rng.uniform(4, 12)
        if rng.random() < 0.5:                                   # a few soft out-of-focus motes
            big = np.zeros((res, res), np.float32)
            m = int(rng.integers(3, 25))
            big[rng.integers(0, res, m), rng.integers(0, res, m)] = 1
            dots = dots + ndi.gaussian_filter(big, rng.uniform(3, 10)) * rng.uniform(30, 120)
        img = img + np.clip(dots, 0, 1)[..., None] * hsv(rng.uniform(0, 1), rng.uniform(0, 0.4), 1.0)
    else:                                                        # a UI panel: flat, maybe a frame and an inset
        img = c1 * (1 - 0.25 * t[..., None]) + c2 * 0.25 * t[..., None]
        if rng.random() < 0.7:
            w = int(rng.integers(1, 4)); m = int(rng.integers(2, max(3, res // 8)))
            frame = np.zeros((res, res), bool)
            frame[m:res - m, m:m + w] = frame[m:res - m, res - m - w:res - m] = True
            frame[m:m + w, m:res - m] = frame[res - m - w:res - m, m:res - m] = True
            img = np.where(frame[..., None], np.clip(img * rng.uniform(1.3, 2.2) + 0.05, 0, 1), img)
        if rng.random() < 0.4:
            m = int(rng.integers(res // 6, res // 3))
            img[m:res - m, m:res - m] = img[m:res - m, m:res - m] * rng.uniform(0.6, 1.3)
    return np.clip(img, 0, 1).astype(np.float32), kind


def mosaic(pool, k, rng, backdrops=0.0):
    """One material made of k crops from different materials, so metal sits next to paint under the same light.
    With probability `backdrops` one region is a painted backdrop instead (flat, rough, never metal, not lit)."""
    idx = rng.choice(len(pool), size=k, replace=False)
    parts = [pool[i] for i in idx]
    res = parts[0]["albedo"].shape[0]
    lab = region_labels(res, k, rng)
    bd_kind = None
    if backdrops > 0 and rng.random() < backdrops:
        jb = int(rng.integers(0, k))
        img, bd_kind = backdrop(res, rng)
        p0 = parts[jb]
        flat = np.zeros_like(p0["normal"]); flat[..., 2] = 1
        low = np.percentile(np.concatenate([p["height"].ravel() for p in parts]).astype(np.float32), 5)
        parts[jb] = dict(p0, albedo=img.astype(p0["albedo"].dtype), normal=flat, height=np.full_like(p0["height"], low),
                         rough=np.ones_like(p0["rough"]), metal=np.zeros_like(p0["metal"]), emis=np.zeros_like(p0["emis"]),
                         meta=dict(p0["meta"], material=f"backdrop:{bd_kind}"))
    out = {}
    for key in ("albedo", "normal", "height", "rough", "metal", "emis"):
        a = parts[0][key].copy()
        for j in range(1, k):
            m = lab == j
            a[m] = parts[j][key][m]
        out[key] = a
    known = sorted(set.intersection(*[set(p["known"]) for p in parts]))
    out["known"] = known
    if bd_kind is not None:
        out["backdrop"] = lab == jb
    out["meta"] = dict(material="+".join(p["meta"]["material"] for p in parts), crop=-1, kind="pbr_mosaic", directx=False,
                       height_scale=None, crop_px=0)
    return out


def iter_folders(src):
    for folder in sorted(glob.glob(os.path.join(os.path.expanduser(src), "*"))):
        if os.path.isdir(folder):
            maps = find_maps(folder)
            if "basecolor" in maps and "normal" in maps:
                yield os.path.basename(folder), maps


def iter_hf(name, split, licences, limit, tmp):
    """Streams MatSynth-style rows (image columns basecolor, normal, height|displacement, roughness, metallic)."""
    from datasets import load_dataset
    ds = load_dataset(name, split=split, streaming=True)
    k = 0
    for row in ds:
        meta = row.get("metadata") or {}
        lic = str(meta.get("license", "")).lower() if isinstance(meta, dict) else ""
        if licences and not any(l in lic for l in licences):
            continue
        mname = str(row.get("name", f"hf_{k}"))
        d = os.path.join(tmp, re.sub(r"[^A-Za-z0-9_-]", "_", mname))
        os.makedirs(d, exist_ok=True)
        maps = {}
        for key, cols in (("basecolor", ("basecolor", "albedo", "diffuse")), ("normal", ("normal",)),
                          ("height", ("height", "displacement")), ("roughness", ("roughness",)), ("metallic", ("metallic",))):
            for col in cols:
                if row.get(col) is not None:
                    p = os.path.join(d, key + ".png")
                    row[col].save(p)
                    maps[key] = p
                    break
        if "basecolor" in maps and "normal" in maps:
            yield mname, maps
            k += 1
            if limit and k >= limit:
                return


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", help="folder with one sub-folder per material")
    ap.add_argument("--hf", help="Hugging Face dataset name, e.g. gvecchio/MatSynth")
    ap.add_argument("--hf-split", default="test")
    ap.add_argument("--licences", default="cc0", help="comma-separated licence substrings to keep (HF); empty = all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--crops", type=int, default=4, help="crops (each with its own lighting) per material")
    ap.add_argument("--split", choices=["train", "test", "val"], default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard-size", type=int, default=500)
    ap.add_argument("--lights", choices=["colour", "white"], default="colour")
    ap.add_argument("--no-props", action="store_true", help="only the base arrays (no property targets)")
    ap.add_argument("--env", action="store_true", help="environment reflections in the renderer (synth.py env)")
    ap.add_argument("--mosaic", type=int, default=0, help="also write this many mosaics: 2-4 crops of different materials in one "
                    "sample (warped Voronoi cells or panel splits), lit together; needs --crops >= 1 for the crop pool")
    ap.add_argument("--mosaic-only", action="store_true", help="write only the mosaics")
    ap.add_argument("--style", type=float, default=0.0, help="share of the pictures repainted in a painted-art style (stylize.py)")
    ap.add_argument("--seed", type=int, default=0, help="another random stream (other crops and lights from the same materials)")
    ap.add_argument("--backdrops", type=float, default=0.0, help="share of the mosaics with one region a painted backdrop "
                    "(sky, haze, dust / stars, UI panel): flat, rough, never metal, not lit")
    ap.add_argument("--metal-missing", choices=["zero", "unknown"], default="zero",
                    help="a material without a metalness map: non-metal (ambientCG ships one only for metals) or unknown")
    a = ap.parse_args()
    synth.configure(lights=a.lights, env=a.env, style=a.style)
    rng = np.random.default_rng({"train": 0, "test": 10_000_000, "val": 20_000_000}[a.split] + 7 + a.seed * 1_000_003)
    os.makedirs(a.out, exist_ok=True)
    if a.hf:
        src = iter_hf(a.hf, a.hf_split, [l for l in a.licences.lower().split(",") if l], a.limit, os.path.join(a.out, "_hf_cache"))
    elif a.src:
        src = iter_folders(a.src)
    else:
        ap.error("give --src or --hf")
    state = dict(shard=0, w=None)

    def write(s):
        if state["w"] is None:
            state["w"] = ShardWriter(os.path.join(a.out, f"shard_{state['shard']:05d}"), a.res, "pbr",
                                     dict(lights=a.lights, renderer="numpy", props=not a.no_props, env=a.env), keep_height=not a.no_props)
        w = state["w"]
        w.add(s["render"], s["albedo"], s["normal"], s["emissive"], None, s["height"],
              extras=None if a.no_props else s["extras"], **(s["meta"] if not a.no_props else {k: v for k, v in s["meta"].items() if k != "known"}))
        if len(w.items) >= a.shard_size:
            w.close(); state["shard"] += 1; state["w"] = None

    n_mat, pool = 0, []
    for name, maps in src:
        if a.limit and n_mat >= a.limit:
            break
        try:
            for c in material_crops(maps, name, a.res, a.crops, rng, maps.get("normal_dx_hint", False), a.metal_missing):
                if a.mosaic:
                    pool.append({k: (v.astype(np.float16) if isinstance(v, np.ndarray) and k != "metal" else v) for k, v in c.items()})
                if not a.mosaic_only:
                    write(render_sample(c, rng))
            n_mat += 1
            print(f"{name}: ok", flush=True)
        except Exception as e:      # a broken material should not stop the run
            print(f"{name}: skipped ({e})", flush=True)
    if a.mosaic and len(pool) >= 2:
        for i in range(a.mosaic):
            m = mosaic(pool, int(rng.integers(2, 5)) if len(pool) >= 4 else 2, rng, a.backdrops)
            m = {k: (v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype != bool else v) for k, v in m.items()}
            write(render_sample(m, rng))
        print(f"{a.mosaic} mosaics", flush=True)
    if state["w"] is not None and state["w"].items:
        state["w"].close()
    print(f"{n_mat} materials -> {a.out}")


if __name__ == "__main__":
    main()
