"""
Cleans up the metal map and finds the glows the networks miss: a prototype of a post-process for the generator.

    python refine_maps.py --images G:\\art --model runs\\local\\full\\m\\ckpt_last.pt --out results\\refine
    python refine_maps.py --images G:\\art --maps G:\\art_maps --out results\\refine      # maps made earlier
    python refine_maps.py --images G:\\art --model ... --da3 G:\\art_da3 --out ...          # sky from Depth Anything 3

What it changes:
  metal      x (1 - sky) x (1 - glow). The sky comes from Depth Anything 3 (the <name>_da3_sky.f32 files the Unity
             window or da3/da3_maps.py write; looked for next to each picture, in --maps and in --da3). Without
             them, a picture-only estimate of soft, featureless backdrop (sky, haze, smoke, blurred background, flat
             dark backgrounds) that touches the picture's edge is used at --backdrop strength (0 = off: use that
             for textures and close-up materials, where smooth metal looks like sky to it).
  roughness  sky / backdrop is matte (the docs/labeling.md rule).
  glow       the generator's current glow (its brightness heuristic where the network supports it) plus a detector
             for painted lights: pixels several stops brighter than the natural light around them, near-clipped in
             some channel, kept per connected light when the light is coloured (neon, eyes, screens, LEDs, energy),
             a long thin tinted line (lightning, lasers) or a flat white emitter (signs, crosses), and only with a
             halo around it; paint, hazard stripes, textured white highlights, sky and lit surfaces are left out.
             Meant for pictures: on tileable texture crops it costs precision (saturated paint).

Writes, per picture <p> (folder mode of the viewer: Open pictures... = --images, + Maps folder... = before and after):
  <out>/before/<p>_*.png      the maps as they were (with --model: the network's maps; glow = the generator's
                              current fusion of its brightness heuristic and the network)
  <out>/after/<p>_*.png       the same set with the refined _metallic, _roughness and _glow
  <out>/masks/<p>_sky.png, <p>_glowscore.png   what was used (sky: Depth Anything 3 or the estimate)
  <out>/compare.jpg           picture | metal before | after | glow before | after | sky used
  <out>/scores.md             with --labels: metal AP, metal false positives, glow F1 before / after on the labelled
                              pixels of <p>_metal.png / <p>_glow.png next to the pictures (docs/labeling.md)
"""
import argparse, glob, json, os, shutil, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
PICTURE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".tga", ".bmp", ".tif", ".tiff")
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)
WORK = 1024                                     # the generator's working size: thresholds in pixels scale with it


# ------------------------------------------------------------------ small helpers
def lin(c):
    c = np.clip(np.asarray(c, np.float32), 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def smooth(e0, e1, x):
    t = np.clip((np.asarray(x, np.float32) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def resize(a, size, resample=Image.BILINEAR):
    """Float array (H, W) or (H, W, C) to size (w, h)."""
    a = np.asarray(a, np.float32)
    if a.shape[1] == size[0] and a.shape[0] == size[1]:
        return a
    if a.ndim == 2:
        return np.asarray(Image.fromarray(a).resize(size, resample))
    return np.stack([np.asarray(Image.fromarray(a[..., c]).resize(size, resample)) for c in range(a.shape[2])], -1)


def fill_transparent(img, alpha):
    """Colours under transparent pixels from the opaque ones nearby (so rounded card corners are no edge)."""
    if alpha is None or alpha.min() > 0.5:
        return img
    m = (alpha > 0.5).astype(np.float32)
    out, done = img.copy(), m > 0.5
    for s in (2, 4, 8, 16, 32, 64, 128):
        wb = ndi.gaussian_filter(m, s)
        need = ~done & (wb > 0.02)
        if need.any():
            for c in range(3):
                out[..., c][need] = ndi.gaussian_filter(img[..., c] * m, s)[need] / wb[need]
            done |= need
    return out


def floor_light(ch, frac=0.08, pct=35):
    """The natural light level around each pixel: a low percentile over a large window (lights are small and bright,
    so they hardly move it), smoothed."""
    H, W = ch.shape
    r = frac * max(H, W)
    f = max(1, int(r / 8))
    small = resize(ch, (max(1, W // f), max(1, H // f)), Image.BOX)
    p = ndi.percentile_filter(small, pct, size=int(2 * r / f) | 1, mode="nearest")
    p = ndi.gaussian_filter(p, r / f / 3, mode="nearest")
    return resize(p, (W, H))


def per_label(v, lab, n, q):
    """q-quantile of v inside each label 1..n."""
    m = lab > 0
    l, x = lab[m], v[m]
    o = np.lexsort((x, l))
    l, x = l[o], x[o]
    k = np.arange(1, n + 1)
    s, e = np.searchsorted(l, k), np.searchsorted(l, k, side="right")
    return x[np.clip((s + (e - s - 1) * q).astype(int), 0, len(x) - 1)]


# ------------------------------------------------------------------ the generator's current glow (for "before")
def glow_heuristic_current(img, s=0.5):
    """Extras.GlowHeuristic: brightness ratio to the neighbourhood and a luminance percentile."""
    L = lin(img)
    Y = L @ LUM
    mx, mn = L.max(-1), L.min(-1)
    sat = (mx - mn) / (mx + 1e-4)
    local = ndi.gaussian_filter(Y, 6, mode="nearest")
    m = np.where((Y / (local + 1e-4) > 5 - 4 * s) & (Y > np.percentile(Y, 99.5 - 5 * s)), np.clip(0.5 + sat, 0, 1), 0)
    return np.minimum(1, np.maximum(m, ndi.gaussian_filter(m, 1.0, mode="nearest") * 1.5)).astype(np.float32)


def glow_fuse_current(heur, learned, s=0.5):
    """Extras.Glow without halo: the network decides where lights are, the heuristic only sharpens them there."""
    if learned is None:
        return np.where(heur > 1 - s, heur, 0).astype(np.float32)
    mx = ndi.maximum_filter(learned, 9, mode="nearest")
    support = np.clip(mx * (1 + 4 * s) - (0.6 - 0.6 * s), 0, 1)
    return np.maximum(np.where(learned > 0.55 - 0.5 * s, learned, 0), heur * support).astype(np.float32)


# ------------------------------------------------------------------ the new glow detector
def glow_detect(img, sensitivity=0.5, debug=None, ref=None):
    """Painted lights in an sRGB picture (H, W, 3) at working size -> 0..1.

    A light is brighter than any lit surface around it can be: candidates are pixels at least 2 stops above the
    natural light of their neighbourhood (floor_light) and near-clipped (sRGB max channel >= 0.88), grown into
    their brighter-than-1.2-stops surroundings. Each connected candidate is then kept when it is
      coloured   (saturation as painted, 75th percentile, 0.5-0.75) and 2.5-3.5 stops above the floor at its
                 brightest: neon, eyes, screens, LEDs, energy, fire, lightning (white core, coloured rim), or
      white      very bright (90th percentile 3.3-4 stops up) and flat inside: a sign or symbol, not a highlight,
      a line     thin (cores under 0.3 % half-width) but long (over 0.2 % of the picture), tinted (saturation over
                 0.25-0.4) and 3-3.5 stops up: pale lightning, lasers, neon tubes,
    and has a halo: just outside its core the picture is still 0.5-1.1 stops above the natural light (paint, hazard
    stripes and lit edges drop straight to their surroundings). Lights whose cores are large and thick (over 3 % of the picture, over 0.8 % half-width: a lit wall, sunlit
    sand) need a brighter core. Values fade with the stops above the floor,
    so the core is 1 and the grown rim less."""
    s = float(np.clip(sensitivity, 0, 1))
    d = (s - 0.5) * 2                               # -1 .. 1: shifts every threshold by about half a stop
    L = lin(img)
    H, W = L.shape[:2]
    Y, V = L @ LUM, L.max(-1)
    sref = float(ref or max(H, W))                  # ref: the size of the whole picture when img is a tile of it
    Fc = np.stack([floor_light(L[..., c], 0.08 * sref / max(H, W)) for c in range(3)], -1)
    FY, FV = Fc @ LUM, Fc.max(-1)
    pk = np.maximum(np.log2((Y + 0.005) / (FY + 0.005)), np.log2((V + 0.005) / (FV + 0.005)))
    Vs = img.max(-1)
    seed = (pk > 2.0 - 0.5 * d) & (Vs > 0.88 - 0.05 * d)
    grow = (pk > 1.2 - 0.3 * d) & (Vs > 0.65 - 0.05 * d)
    lab, n = ndi.label(grow)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[seed])] = True
    keep[0] = False
    lab, n = ndi.label(keep[lab])
    out = np.zeros((H, W), np.float32)
    if debug is not None:
        debug.update(pk=pk, labels=lab)
    if n == 0:
        return out
    idx = np.arange(1, n + 1)
    mx, mn = img.max(-1), img.min(-1)                # saturation as painted (sRGB): linear light calls lit skin "vivid"
    sat = (mx - mn) / (mx + 1e-3)
    sat_c = per_label(sat, lab, n, 0.75)             # a light's saturated rim counts, so white-hot cores still qualify
    pk_max = ndi.maximum(pk, lab, idx)
    pk_90 = per_label(pk, lab, n, 0.9)
    lg = np.log(Y + 0.003)
    tex = per_label(np.hypot(ndi.sobel(lg, 0), ndi.sobel(lg, 1)) / 8, lab, n, 0.5)
    core = seed & (lab > 0)                          # size and width from the cores, not the grown bloom
    area = ndi.sum(core.astype(np.float32), lab, idx) / (H * W if ref is None else sref * sref)
    thick = per_label(np.where(core, ndi.distance_transform_edt(core), 0), lab, n, 0.9) / sref   # half-width
    coloured = smooth(0.5, 0.75, sat_c) * smooth(2.5 - 0.5 * d, 3.5 - 0.5 * d, pk_max)
    white = (1 - smooth(0.5, 0.75, sat_c)) * smooth(3.3 - 0.5 * d, 4.0 - 0.5 * d, pk_90) * smooth(0.08, 0.04, tex)
    # bloom: just outside a light's core the picture stays brighter than the natural light (the halo); paint, stripes
    # and lit edges drop straight to their surroundings
    a = max(2.0, 0.005 * sref)
    dist, (iy, ix) = ndi.distance_transform_edt(~core, return_indices=True)
    ring = (dist > 0.5) & (dist <= a)
    near = np.where(ring, lab[iy, ix], 0)
    ring_pk = np.nan_to_num(ndi.median(pk, near, idx), nan=0.0)
    line = (smooth(0.25, 0.4, sat_c) * smooth(3.0 - 0.5 * d, 3.5 - 0.5 * d, pk_max) * smooth(0.002, 0.006, area)
            * (thick <= 0.003))                      # long thin tinted lights: lightning, lasers, neon tubes, arcs
    big = (area > 0.03) & (thick > 0.008)          # a large, thick bright area (lit wall, sunlit sand): needs more
    score = (np.maximum(np.maximum(coloured, white), line) * np.where(big, smooth(3.5, 4.5, pk_90), 1.0)
             * smooth(0.5, 1.1, ring_pk))
    score = np.concatenate([[0], score]).astype(np.float32)
    out = score[lab] * smooth(1.2 - 0.3 * d, 2.2 - 0.3 * d, pk)
    out = np.maximum(out, np.clip(ndi.gaussian_filter(out, 1.0) * 1.5, 0, 1) * (lab > 0))
    if debug is not None:
        debug.update(score=score, sat_c=sat_c, pk_max=pk_max, pk_90=pk_90, tex=tex, area=area, thick=thick, ring_pk=ring_pk)
    return out.astype(np.float32)


# ------------------------------------------------------------------ sky / backdrop
def backdrop_estimate(img):
    """Picture-only stand-in for a sky mask: soft, featureless areas (sky, haze, smoke, blurred background, flat
    dark backgrounds) that are connected to the picture's edge. 0..1 at working size."""
    H, W = img.shape[:2]
    s = max(H, W)
    L = lin(img)
    lg = np.log(L @ LUM + 0.004)
    g = np.hypot(ndi.sobel(lg, 0), ndi.sobel(lg, 1)) / 8
    detail = ndi.gaussian_filter(g, 0.006 * s)
    soft = smooth(0.06, 0.025, detail)
    m = soft > 0.5
    if m.mean() > 0.6:                              # mostly smooth: a polished material or flat-shaded art, no scene
        return np.zeros((H, W), np.float32)
    m = ndi.binary_opening(m, iterations=max(1, int(0.004 * s)))
    lab, n = ndi.label(m)
    if n == 0:
        return np.zeros((H, W), np.float32)
    edge = np.zeros_like(m)
    b = max(2, int(0.03 * s))
    edge[:b], edge[-b:], edge[:, :b], edge[:, -b:] = True, True, True, True
    area = ndi.sum(np.ones((H, W)), lab, np.arange(1, n + 1)) / (H * W)
    touches = np.zeros(n + 1, bool)
    touches[np.unique(lab[edge & m])] = True
    ok = np.concatenate([[False], area > 0.01]) & touches
    ok[0] = False
    B = (ok[lab]).astype(np.float32)
    B = ndi.gaussian_filter(B, 0.004 * s) * soft
    return np.clip(B * 1.2, 0, 1).astype(np.float32)


def read_da3(folders, stem, size):
    """(sky 0..1, distance 0..1) from <stem>_da3.json / _da3_depth.f32 / _da3_sky.f32 in the first folder that has
    them, at size (w, h); (None, None) when there are none."""
    for d in folders:
        if not d:
            continue
        meta = os.path.join(d, stem + "_da3.json")
        if not os.path.exists(meta):
            continue
        j = json.load(open(meta))
        w, h = int(j["width"]), int(j["height"])
        sky = dist = None
        sp = os.path.join(d, stem + "_da3_sky.f32")
        if os.path.exists(sp):
            sky = smooth(0.2, 0.4, resize(np.fromfile(sp, np.float32).reshape(h, w), size))   # DepthTools.Prepare
        dp = os.path.join(d, stem + "_da3_depth.f32")
        if os.path.exists(dp):
            v = resize(np.fromfile(dp, np.float32).reshape(h, w), size)
            if not j.get("larger_is_farther", True):
                v = -v
            lo, hi = np.percentile(v, [1, 99])
            dist = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)
        return sky, dist
    return None, None


# ------------------------------------------------------------------ refine one picture
def refine(img, alpha, metal, rough, glow_before, learned, sky=None, backdrop=0.8, sensitivity=0.5, debug=None):
    """All float arrays at the same (working) size. -> dict(metal, rough, glow, sky_used, glow_new)."""
    filled = fill_transparent(img, alpha)
    g_new = glow_detect(filled, sensitivity, debug)
    if glow_before is None:
        glow_before = np.zeros_like(g_new) if learned is None else np.where(learned > 0.55 - 0.5 * sensitivity, learned, 0)
    glow = np.maximum(g_new, glow_before)
    if sky is None:
        sky_used = backdrop_estimate(filled) * backdrop
    else:
        sky_used = sky
    if alpha is not None:
        glow = glow * alpha
    lights = smooth(0.3, 0.7, glow)
    m2 = None if metal is None else metal * (1 - sky_used) * (1 - lights)
    r2 = None if rough is None else rough + (1 - rough) * sky_used
    return dict(metal=m2, rough=r2, glow=glow.astype(np.float32), sky_used=sky_used.astype(np.float32), glow_new=g_new)


# ------------------------------------------------------------------ inputs and outputs
def list_pictures(folder):
    out = []
    for dirpath, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for f in sorted(files):
            stem, ext = os.path.splitext(f)
            if ext.lower() in PICTURE_EXT and not looks_like_map(stem):
                out.append(os.path.join(dirpath, f))
    return out


MAP_SUFFIXES = ("_normal", "_normal_hybrid", "_solid_normal", "_albedo", "_roughness", "_rough", "_metallic", "_metal",
                "_ao", "_emission", "_glow", "_material", "_orm", "_relief", "_height", "_depth", "_metallic_smoothness",
                "_mask_map", "_sky", "_glowscore", "_da3_near", "_da3_sky")


def looks_like_map(stem):
    return stem.lower().endswith(MAP_SUFFIXES)


def load_rgba(path):
    a = np.asarray(Image.open(path).convert("RGBA"), np.float32) / 255
    return a[..., :3], a[..., 3]


def load_grey(path, size, channel=None):
    im = Image.open(path)
    if channel is None:
        a = np.asarray(im.convert("L"), np.float32) / 255
    else:
        a = np.asarray(im.convert("RGBA"), np.float32)[..., channel] / 255
    return resize(a, size)


def find_maps(folder, stem):
    """{suffix: path} for the map files of a picture in a folder (any image extension)."""
    out = {}
    if not folder:
        return out
    for f in glob.glob(os.path.join(glob.escape(folder), "**", glob.escape(stem) + "_*"), recursive=True):
        s, ext = os.path.splitext(os.path.basename(f))
        if ext.lower() in PICTURE_EXT or ext.lower() == ".json":
            out.setdefault(s[len(stem):].lower(), f)
    return out


def maps_from_folder(found, size):
    """metal, rough, glow (or None) from a map set: _metallic / _metal / _material (channel from the _maps.json
    sidecar's packs, else G), _roughness / _rough / _material R, _glow (max channel)."""
    packs = {}
    if "_maps" in found and found["_maps"].endswith(".json"):
        try:
            packs = json.load(open(found["_maps"])).get("packs", {})
        except Exception:
            pass

    def chan(suf, kind, d):
        k = [x.lower() for x in packs.get(suf, [])]
        return k.index(kind) if kind in k else d

    metal = rough = glow = None
    for suf in ("_metallic", "_metal"):
        if suf in found:
            metal = load_grey(found[suf], size)
            break
    else:
        if "_material" in found:
            metal = load_grey(found["_material"], size, chan("_material", "metal", 1))
    for suf in ("_roughness", "_rough"):
        if suf in found:
            rough = load_grey(found[suf], size)
            break
    else:
        if "_material" in found:
            rough = load_grey(found["_material"], size, chan("_material", "roughness", 0))
    if "_glow" in found:
        g = np.asarray(Image.open(found["_glow"]).convert("RGB"), np.float32).max(-1) / 255
        glow = resize(g, size)
    return metal, rough, glow


def save_grey(path, a, size=None):
    a = np.clip(a, 0, 1)
    if size is not None:
        a = resize(a, size)
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(path)


def save_rgb(path, a, size=None):
    a = np.clip(a, 0, 1)
    if size is not None:
        a = resize(a, size)
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(path)


def work_size(w, h):
    s = min(1.0, WORK / max(w, h))
    return max(16, round(w * s)), max(16, round(h * s))


def sheet_row(img, alpha, before, after, tile=300):
    vis = np.ones(img.shape[:2], np.float32) if alpha is None else np.clip(alpha, 0, 1)

    def g(a):
        a = np.clip(a if a is not None else np.zeros(img.shape[:2]), 0, 1) * vis
        return np.repeat((a * 255).astype(np.uint8)[..., None], 3, -1)
    pic = (img * 255).astype(np.uint8)
    sky = after["sky_used"] * vis
    tint = (img * 0.5 * 255).astype(np.uint8).copy()
    tint[..., 2] = np.clip(tint[..., 2] + sky * 200, 0, 255).astype(np.uint8)
    tiles = [pic, g(before["metal"]), g(after["metal"]), g(before["glow"]), g(after["glow"]), tint]
    hh = round(tile * img.shape[0] / img.shape[1])
    return np.concatenate([np.asarray(Image.fromarray(t).resize((tile, hh), Image.LANCZOS)) for t in tiles], 1)


def label_bar(width, labels, h=28):
    from PIL import ImageDraw
    im = Image.new("RGB", (width, h), (24, 24, 24))
    d = ImageDraw.Draw(im)
    step = width // len(labels)
    for i, t in enumerate(labels):
        d.text((i * step + 8, 8), t, fill=(230, 230, 230))
    return np.asarray(im)


def write_scores(pool, n_pictures, a, path):
    """Pooled scores on the labelled pixels: metal AP, the share of not-metal pixels called metal (the sky mistake)
    and of metal pixels kept; glow F1 at 0.5, precision, recall."""
    sys.path.insert(0, HERE)
    from evaluate import average_precision
    lines = [f"# refine_maps.py scores on {n_pictures} labelled pictures", "",
             f"Maps: {a.model or a.maps}; sky: Depth Anything 3 where its files were found, else the backdrop estimate x "
             f"{a.backdrop:g}; glow sensitivity {a.sensitivity:g}.", "",
             "| | before | after |", "|---|---|---|"]
    if pool["mg"]:
        g = np.concatenate(pool["mg"])
        b, af = np.concatenate(pool["mb"]), np.concatenate(pool["ma"])
        lines.append(f"| metal AP ({g.mean():.0%} of {len(g)} labelled pixels are metal) | {average_precision(b, g):.3f} | "
                     f"{average_precision(af, g):.3f} |")
        fp = lambda p: ((p > 0.5) & ~g).sum() / max((~g).sum(), 1)
        tp = lambda p: ((p > 0.5) & g).sum() / max(g.sum(), 1)
        lines.append(f"| not-metal pixels called metal (lower is better) | {fp(b):.3f} | {fp(af):.3f} |")
        lines.append(f"| metal pixels called metal (higher is better) | {tp(b):.3f} | {tp(af):.3f} |")
    if pool["gg"]:
        g = np.concatenate(pool["gg"])
        def f1(p):
            t = p > 0.5
            tp_, fp_, fn_ = (t & g).sum(), (t & ~g).sum(), (~t & g).sum()
            return 2 * tp_ / max(2 * tp_ + fp_ + fn_, 1), tp_ / max(tp_ + fp_, 1), tp_ / max(tp_ + fn_, 1)
        fb, fa = f1(np.concatenate(pool["gb"])), f1(np.concatenate(pool["ga"]))
        lines.append(f"| glow F1 at 0.5 ({g.mean():.1%} of {len(g)} labelled pixels glow) | {fb[0]:.3f} | {fa[0]:.3f} |")
        lines.append(f"| glow precision | {fb[1]:.3f} | {fa[1]:.3f} |")
        lines.append(f"| glow recall | {fb[2]:.3f} | {fa[2]:.3f} |")
    if not pool["mg"] and not pool["gg"]:
        lines.append("| (no labels found next to the pictures) | | |")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="a folder of pictures (sub-folders too) or one picture")
    ap.add_argument("--model", default=None, help="a checkpoint (.pt) whose maps are refined")
    ap.add_argument("--maps", default=None, help="instead of --model: a folder with maps made earlier (<name>_metallic / "
                                                  "_material, _roughness, _glow ...); default: next to the pictures")
    ap.add_argument("--da3", default=None, help="a folder with <name>_da3*.f32 from Depth Anything 3 (also looked for next "
                                                 "to the pictures and in --maps)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backdrop", type=float, default=0.8, help="strength of the picture-only sky estimate when there is "
                                                                  "no Depth Anything 3 sky (0 = off)")
    ap.add_argument("--sensitivity", type=float, default=0.5, help="glow: 0 = only the strongest lights, 1 = more")
    ap.add_argument("--labels", action="store_true", help="score before / after against hand labels next to the pictures "
                                                         "(<name>_metal.png, <name>_glow.png as docs/labeling.md describes; the "
                                                         "label tool's folders); writes <out>/scores.md")
    a = ap.parse_args()
    if a.labels and not a.model and not a.maps:
        raise SystemExit("--labels: the maps must come from --model or a separate --maps folder (next to the pictures, "
                         "<name>_metal.png and <name>_glow.png are the labels)")

    pics = [a.images] if os.path.isfile(a.images) else list_pictures(a.images)
    if not pics:
        raise SystemExit(f"no pictures in {a.images}")
    model = None
    if a.model:
        sys.path.insert(0, HERE)
        from evaluate_materials import load_model
        model = load_model(a.model)
        print(f"model: {a.model}", flush=True)
    for sub in ("before", "after", "masks") if model is not None else ("after", "masks"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    pic_root = a.images if os.path.isdir(a.images) else os.path.dirname(a.images)
    rows, pool = [], {k: [] for k in ("mg", "mb", "ma", "gg", "gb", "ga")}
    n_lab = 0
    for k, p in enumerate(pics, 1):
        stem = os.path.splitext(os.path.basename(p))[0]
        img_full, alpha_full = load_rgba(p)
        size = (img_full.shape[1], img_full.shape[0])
        ws = work_size(*size)
        img, alpha = np.clip(resize(img_full, ws, Image.LANCZOS), 0, 1), np.clip(resize(alpha_full, ws), 0, 1)
        has_alpha = alpha.min() < 0.99
        before = {}
        if model is not None:
            import torch
            import model_torch as MT
            with torch.no_grad():
                o = MT.predict_all(model, fill_transparent(img, alpha))
            learned = np.clip(o["emissive"], 0, 1)
            before = dict(metal=o["metal"], rough=o["rough"],
                          glow=glow_fuse_current(glow_heuristic_current(img), learned) * (alpha if has_alpha else 1))
            extra = dict(albedo=np.clip(o["albedo"], 0, 1), normal=o["normal"], ao=o["ao"])
            found = {}
        else:
            found = find_maps(a.maps or pic_root, stem)
            metal, rough, glow = maps_from_folder(found, ws)
            if metal is None and glow is None:
                print(f"[{k}/{len(pics)}] {stem}: no maps found (looked for {stem}_metallic / _material / _glow in "
                      f"{a.maps or pic_root}), skipped", flush=True)
                continue
            learned = glow
            before = dict(metal=metal, rough=rough, glow=glow)
            extra = None
        sky, _ = read_da3([os.path.dirname(p), a.maps, a.da3], stem, ws)
        dbg = {}
        after = refine(img, alpha if has_alpha else None, before.get("metal"), before.get("rough"), before.get("glow"),
                       learned, sky=sky, backdrop=a.backdrop, sensitivity=a.sensitivity, debug=dbg)
        # ---- write
        bdir, adir, mdir = (os.path.join(a.out, s) for s in ("before", "after", "masks"))
        if extra is not None:
            for d, mm in ((bdir, before), (adir, after)):
                save_rgb(os.path.join(d, stem + "_albedo.png"), extra["albedo"], size)
                save_rgb(os.path.join(d, stem + "_normal.png"), extra["normal"] * 0.5 + 0.5, size)
                save_grey(os.path.join(d, stem + "_ao.png"), extra["ao"], size)
                save_grey(os.path.join(d, stem + "_metallic.png"), mm["metal"], size)
                save_grey(os.path.join(d, stem + "_roughness.png"), mm["rough"], size)
                save_grey(os.path.join(d, stem + "_glow.png"), mm["glow"], size)
        else:
            for suf, f in found.items():                     # the "after" set: every map, refined ones replaced
                if suf in ("_metallic", "_metal", "_roughness", "_rough", "_glow", "_maps"):
                    continue
                shutil.copy2(f, os.path.join(adir, os.path.basename(f)))
            if after["metal"] is not None:
                save_grey(os.path.join(adir, stem + "_metallic.png"), after["metal"], size)
            if after["rough"] is not None:
                save_grey(os.path.join(adir, stem + "_roughness.png"), after["rough"], size)
            save_grey(os.path.join(adir, stem + "_glow.png"), after["glow"], size)
        save_grey(os.path.join(mdir, stem + "_sky.png"), after["sky_used"], size)
        save_grey(os.path.join(mdir, stem + "_glowscore.png"), after["glow_new"], size)
        src = "Depth Anything 3 sky" if sky is not None else f"backdrop estimate x {a.backdrop:g}"
        dm = (np.mean(before["metal"]) - np.mean(after["metal"])) if before.get("metal") is not None else 0
        print(f"[{k}/{len(pics)}] {stem}: sky from {src} ({np.mean(after['sky_used'] > 0.5):.0%} of the picture), "
              f"metal mean -{dm:.3f}, glow {np.mean(before['glow'] > 0.5) if before.get('glow') is not None else 0:.2%} -> "
              f"{np.mean(after['glow'] > 0.5):.2%} of pixels", flush=True)
        if a.labels:
            from art_labels import read_label
            got = False
            for kind, keys in (("metal", ("mg", "mb", "ma")), ("glow", ("gg", "gb", "ga"))):
                lp = os.path.join(os.path.dirname(p), stem + f"_{kind}.png")
                if not os.path.exists(lp) or before.get(kind) is None:
                    continue
                v, known = read_label(lp, ws, kind)
                if has_alpha:
                    known &= alpha > 0.5
                if known.sum() < 16:
                    continue
                got = True
                pool[keys[0]].append(v[known] > 0.5)
                pool[keys[1]].append(before[kind][known])
                pool[keys[2]].append(after[kind][known])
            n_lab += got
        if before.get("metal") is not None:
            rows.append(sheet_row(img * (alpha[..., None] if has_alpha else 1), alpha if has_alpha else None, before, after))
    if rows:
        wd = max(r.shape[1] for r in rows)
        bar = label_bar(wd, ["picture", "metal before", "metal after", "glow before", "glow after", "sky used (blue)"])
        Image.fromarray(np.concatenate([bar] + rows, 0)).save(os.path.join(a.out, "compare.jpg"), quality=88)
        print(f"wrote {os.path.join(a.out, 'compare.jpg')}")
    if a.labels:
        write_scores(pool, n_lab, a, os.path.join(a.out, "scores.md"))
    before_dir = os.path.join(a.out, "before") if model is not None else (a.maps or pic_root)
    print(f"viewer: open viewer/viewer.html -> Open pictures... = {a.images}; + Maps folder... = {before_dir} "
          f"(before) and {os.path.join(a.out, 'after')} (after)")


if __name__ == "__main__":
    main()
