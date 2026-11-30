"""
Labels from generated pairs: the same picture twice, once with the lights off and once on (or clean and worn, painted
and bare metal), made with a generative model. The difference says where the change is; this writes the label files
docs/labeling.md describes, for both pictures, so they can go straight into the label tool for a check and then into
training (art_labels.py).

    python pair_labels.py --pairs G:\\pairs --out G:\\art_labels\\train\\pairs                     # glow (default)
    python pair_labels.py --pairs G:\\pairs --out G:\\art_labels\\train\\wear --layer metal --b-value 255 --a-value 0
    python pair_labels.py --a G:\\pairs\\robot_off.png --b G:\\pairs\\robot_on.png --out G:\\art_labels\\train\\pairs

Pairs in --pairs: <name>_a.<ext> (before: lights off, clean, painted) and <name>_b.<ext> (after: lights on, worn,
bare metal), optionally <name>_mask.png (white = where the generator was allowed to change things: the inpainting
mask).

What happens:
  1. B is scaled to A's size and, unless the pair came from inpainting (a mask: then nothing moved), aligned to A:
     a global shift, then a smooth local flow of at most --max-shift pixels (generators redraw edges a little).
  2. B's colours are matched to A's on the unchanged pixels (versions drift in overall brightness and tint).
  3. The change: pixels whose colour differs by more than --threshold. glow: where B got brighter, the bright core of
     each changed area is the light (white in B's label, black in A's: the same thing unlit); its fainter rim (bloom)
     is left unlabelled. metal / rough: the whole changed area gets --b-value in B and --a-value in A.
  4. Specks under --min-area pixels are dropped; a band of --band pixels around every change, edges that still
     differ after alignment, and B's border after the shift stay unlabelled (transparent) in both: a slightly wrong
     edge then costs nothing, while a wrongly labelled one would teach the network that edges glow.
  5. Everything else is unlabelled, unless --rest-a / --rest-b say what it is (e.g. --rest-a 0 --rest-b 0: nothing
     else in these pictures glows).

Writes to --out: <name>_a.png, <name>_a_<layer>.png, <name>_b.png (aligned to A, or with --paste A outside the mask),
<name>_b_<layer>.png, and .checks/<name>_check.jpg (A | B aligned | change | B's label over B | A's label over A; red =
glow / metal / matte, blue = not, dim = unlabelled).

Check the generator's terms before training on its pictures: some do not allow using outputs to train a model.
"""
import argparse, glob, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

PICTURE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".tga", ".bmp", ".tif", ".tiff")
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def lin(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def load(path, size=None):
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im, np.float32) / 255


def grey(img):
    return (img @ LUM).astype(np.float32)


def align(A, B, max_shift):
    """B warped onto A: a global shift (phase correlation), then a smooth local flow clamped to max_shift pixels.
    -> (B aligned, valid mask, shift magnitude per pixel)"""
    from skimage.registration import phase_cross_correlation, optical_flow_ilk
    from skimage.transform import warp
    H, W = A.shape[:2]
    ga, gb = grey(A), grey(B)
    shift, _, _ = phase_cross_correlation(ga, gb, upsample_factor=4)
    if np.abs(shift).max() > max(H, W) * 0.1:                   # implausible: not the same picture framing
        shift = np.zeros(2)
    s = min(1.0, 512 / max(H, W))
    small = lambda g: np.asarray(Image.fromarray(g).resize((max(8, int(W * s)), max(8, int(H * s))), Image.BOX))
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    gb0 = warp(gb, np.array([rr - shift[0], cc - shift[1]]), mode="edge", order=1).astype(np.float32)
    v, u = optical_flow_ilk(small(ga), small(gb0), radius=max(3, int(10 * s)))
    v, u = (ndi.gaussian_filter(x, 3) for x in (v, u))
    v, u = (np.asarray(Image.fromarray(x.astype(np.float32)).resize((W, H), Image.BILINEAR)) / s for x in (v, u))
    mag = np.hypot(u, v)
    k = np.minimum(1.0, max_shift / np.maximum(mag, 1e-6))
    v, u = v * k, u * k
    coords = np.array([rr + v - shift[0], cc + u - shift[1]])
    Bw = np.stack([warp(B[..., c], coords, mode="edge", order=1) for c in range(3)], -1).astype(np.float32)
    valid = (coords[0] >= 0) & (coords[0] <= H - 1) & (coords[1] >= 0) & (coords[1] <= W - 1)
    return Bw, valid, np.hypot(*shift) + np.hypot(u, v)


def match_colours(A, B, keep):
    """B's channels mapped to A's (gain and offset per channel, fitted on the pixels in keep)."""
    out = B.copy()
    for c in range(3):
        a, b = A[..., c][keep], B[..., c][keep]
        if len(a) < 100:
            continue
        M = np.stack([b, np.ones_like(b)], 1)
        g, o = np.linalg.lstsq(M, a, rcond=None)[0]
        out[..., c] = np.clip(B[..., c] * g + o, 0, 1)
    return out


def pair_labels(A, B, mask=None, layer="glow", threshold=0.12, band=4, min_area=24, max_shift=6, a_value=0, b_value=255,
                rest_a=None, rest_b=None, align_pair=True):
    """-> dict(B=B aligned, change, label_a, label_b (RGBA uint8)), all at A's size."""
    H, W = A.shape[:2]
    valid = np.ones((H, W), bool)
    if align_pair:
        B, valid, _ = align(A, B, max_shift)
        valid = ndi.binary_erosion(valid, iterations=2)
    allowed = np.ones((H, W), bool) if mask is None else ndi.binary_dilation(mask > 0.5, iterations=2)
    # colour drift: fit on the pixels that are clearly unchanged, twice
    d0 = np.sqrt(((B - A) ** 2).sum(-1))
    keep = valid & (d0 < np.percentile(d0[valid], 80))
    Bm = match_colours(A, B, keep)
    d = np.sqrt(((Bm - A) ** 2).sum(-1))
    keep = valid & (d < threshold * 0.5)
    Bm = match_colours(A, B, keep)
    d = ndi.median_filter(np.sqrt(((Bm - A) ** 2).sum(-1)), 3)
    changed = (d > threshold) & valid & allowed
    if layer == "glow":
        dy = grey(lin(Bm)) - grey(lin(A))
        changed &= dy > 0                                       # the light was added in B
    changed = ndi.binary_closing(changed, iterations=1)
    lab, n = ndi.label(changed)
    if n:
        size = np.bincount(lab.ravel())
        ok = size >= min_area
        ok[0] = False
        changed = ok[lab]
        lab, n = ndi.label(changed)
    label = changed.copy()
    if layer == "glow" and n:                                   # the bright core is the light; its bloom stays unlabelled
        dy = grey(lin(Bm)) - grey(lin(A))
        idx = np.arange(1, n + 1)
        top = ndi.labeled_comprehension(dy, lab, idx, lambda v: np.percentile(v, 95), np.float32, 0)
        top = np.concatenate([[np.inf], top])
        vb = Bm.max(-1)
        strong = np.percentile(dy[changed], 99) if changed.any() else 1.0
        # the light itself: the brightest part of its change, bright in B, not light spilled on nearby surfaces
        label = changed & (dy >= 0.4 * top[lab]) & (dy >= 0.2 * strong) & (vb >= 0.6)
    # unlabelled: a band around every change and the bloom, edges that still differ, B's lost border
    unsure = ndi.binary_dilation(changed, iterations=band) & ~label
    ga = grey(A)
    edges = np.hypot(ndi.sobel(ga, 0), ndi.sobel(ga, 1)) / 8 > 0.08
    unsure |= ndi.binary_dilation(edges & (d > threshold * 0.5) & ~changed, iterations=max(1, band // 2))
    unsure |= ~valid
    if mask is not None:
        unsure |= ~allowed & (d > threshold)                   # changed outside the mask: the paste-back failed there

    def rgba(val_in, rest):
        out = np.zeros((H, W, 4), np.uint8)
        known = label.copy()
        if rest is not None:
            known |= ~unsure & ~label
        v = np.where(label, val_in, rest if rest is not None else 0)
        out[..., :3] = np.clip(v, 0, 255).astype(np.uint8)[..., None]
        out[..., 3] = np.where(known & ~(unsure & ~label), 255, 0)
        return out
    return dict(B=B, change=d, changed=changed, label=label, unsure=unsure,
                label_a=rgba(a_value, rest_a), label_b=rgba(b_value, rest_b))


def overlay(img, lab_rgba, high_is="red"):
    base = img * 0.35
    a = lab_rgba[..., 3] > 0
    v = lab_rgba[..., 0] / 255.0
    col = np.stack([v, np.zeros_like(v), 1 - v], -1)
    out = base.copy()
    out[a] = img[a] * 0.4 + col[a] * 0.6
    return out


def find_pairs(folder):
    out = []
    for f in sorted(glob.glob(os.path.join(glob.escape(folder), "**", "*"), recursive=True)):
        stem, ext = os.path.splitext(f)
        if ext.lower() in PICTURE_EXT and stem.lower().endswith("_a"):
            name = stem[:-2]
            b = [g for g in (name + "_b" + e for e in PICTURE_EXT + tuple(x.upper() for x in PICTURE_EXT)) if os.path.exists(g)]
            m = [g for g in (name + "_mask" + e for e in PICTURE_EXT) if os.path.exists(g)]
            if b:
                out.append((os.path.basename(name), f, b[0], m[0] if m else None))
            else:
                print(f"[pairs] {f}: no {os.path.basename(name)}_b next to it, skipped")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=None, help="a folder of <name>_a / <name>_b (/ <name>_mask) pictures")
    ap.add_argument("--a", default=None)
    ap.add_argument("--b", default=None)
    ap.add_argument("--mask", default=None)
    ap.add_argument("--out", required=True, help="where the pictures and labels go (a folder under your labels' train/ or test/)")
    ap.add_argument("--layer", default="glow", choices=["glow", "metal", "rough"])
    ap.add_argument("--a-value", type=int, default=0, help="the label of the changed area in A (0 = not glow / not metal / glossy)")
    ap.add_argument("--b-value", type=int, default=255, help="the label of the changed area in B (255 = glow / metal / matte)")
    ap.add_argument("--rest-a", type=int, default=None, help="label the unchanged pixels of A with this value (default: unlabelled)")
    ap.add_argument("--rest-b", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=0.12, help="colour difference (0..1.7, sRGB) that counts as changed")
    ap.add_argument("--band", type=int, default=4, help="unlabelled pixels around each change (at the picture's size)")
    ap.add_argument("--min-area", type=int, default=24)
    ap.add_argument("--max-shift", type=float, default=6, help="largest local alignment shift, pixels")
    ap.add_argument("--no-align", action="store_true", help="the pair is pixel-aligned already (inpainting with paste-back)")
    ap.add_argument("--paste", action="store_true", help="with a mask: B outside the mask is replaced by A (feathered), so "
                                                         "only the masked area differs")
    a = ap.parse_args()
    if a.pairs:
        pairs = find_pairs(a.pairs)
    elif a.a and a.b:
        pairs = [(os.path.splitext(os.path.basename(a.a))[0].removesuffix("_a").removesuffix("_off"), a.a, a.b, a.mask)]
    else:
        raise SystemExit("--pairs FOLDER, or --a and --b")
    if not pairs:
        raise SystemExit(f"no <name>_a / <name>_b pairs in {a.pairs}")
    os.makedirs(a.out, exist_ok=True)
    for name, pa, pb, pm in pairs:
        A = load(pa)
        size = (A.shape[1], A.shape[0])
        B = load(pb, size)
        M = None if pm is None else np.asarray(Image.open(pm).convert("L").resize(size, Image.BILINEAR), np.float32) / 255
        if M is not None and a.paste:
            f = ndi.gaussian_filter(M, 2)[..., None]
            B = A * (1 - f) + B * f
        R = pair_labels(A, B, M, a.layer, a.threshold, a.band, a.min_area, a.max_shift, a.a_value, a.b_value, a.rest_a, a.rest_b,
                        align_pair=not a.no_align and M is None)
        save = lambda arr, fn: Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(a.out, fn))
        save(A, f"{name}_a.png")
        save(R["B"], f"{name}_b.png")
        Image.fromarray(R["label_a"]).save(os.path.join(a.out, f"{name}_a_{a.layer}.png"))
        Image.fromarray(R["label_b"]).save(os.path.join(a.out, f"{name}_b_{a.layer}.png"))
        ch = np.repeat(np.clip(R["change"] / (a.threshold * 3), 0, 1)[..., None], 3, -1)
        tiles = [A, R["B"], ch, overlay(R["B"], R["label_b"]), overlay(A, R["label_a"])]
        h = 300
        w = round(h * A.shape[1] / A.shape[0])
        sheet = np.concatenate([np.asarray(Image.fromarray((np.clip(t, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.LANCZOS)) for t in tiles], 1)
        os.makedirs(os.path.join(a.out, ".checks"), exist_ok=True)       # a dot-folder: the label tool skips it
        Image.fromarray(sheet).save(os.path.join(a.out, ".checks", f"{name}_check.jpg"), quality=88)
        lb = R["label_b"]
        print(f"{name}: changed {R['changed'].mean():.2%} of the picture, labelled in B: {(lb[..., 3] > 0).mean():.2%} "
              f"({((lb[..., 3] > 0) & (lb[..., 0] > 127)).mean():.2%} {a.layer}), unlabelled band {R['unsure'].mean():.2%}", flush=True)
    print(f"wrote {len(pairs)} pair(s) to {a.out} (sheets in {os.path.join(a.out, '.checks')}); check them in the label tool (label_tool.py --root <your labels>) before training")


if __name__ == "__main__":
    sys.exit(main())
