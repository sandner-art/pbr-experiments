"""
Classical estimators for the extra maps, written as reference implementations (the Unity package ports the
ones that win the tests in evaluate_props.py to C#).

Conventions: images are (row, col) with row 0 at the top; normals are OpenGL tangent space (x right, y up);
light direction L = (cos el cos az, cos el sin az, sin el) in the same space; orientations (flow) are angles in
[0, pi) counter-clockwise from +x with y up; heights are in the pipeline's units (pixels at strength 1).
"""
import numpy as np
import cv2
from scipy import ndimage as ndi

from methods import srgb_to_lin, LUMA, grad, chroma_weight

EPS = 1e-6


def norm01(a, lo=1.0, hi=99.0):
    a = np.asarray(a, np.float32)
    l, h = np.percentile(a, lo), np.percentile(a, hi)
    return np.clip((a - l) / (h - l + EPS), 0, 1)


def pos_norm(a, pct=99.0):
    """Positive part scaled so the given percentile of the positive values is 1."""
    a = np.maximum(np.asarray(a, np.float32), 0)
    nz = a[a > 0]
    s = np.percentile(nz, pct) if nz.size > 16 else (a.max() + EPS)
    return np.clip(a / (s + EPS), 0, 1)


def shift(a, dc, dr):
    """a sampled at (row + dr, col + dc), bilinear in float, edges clamped (same as the C# sampler)."""
    H, W = a.shape
    fx0, fy0 = np.floor(dc), np.floor(dr)
    tx, ty = np.float32(dc - fx0), np.float32(dr - fy0)
    xs = np.arange(W) + int(fx0)
    ys = np.arange(H) + int(fy0)
    xa, xb = np.clip(xs, 0, W - 1), np.clip(xs + 1, 0, W - 1)
    ya, yb = np.clip(ys, 0, H - 1), np.clip(ys + 1, 0, H - 1)
    a = a.astype(np.float32)
    top = a[ya][:, xa] * (1 - tx) + a[ya][:, xb] * tx
    bot = a[yb][:, xa] * (1 - tx) + a[yb][:, xb] * tx
    return top * (1 - ty) + bot * ty


def luminance_lin(img):
    return srgb_to_lin(img[..., :3]) @ LUMA


# ====================================================================== horizons, AO, cast shadows
def horizons(z, dirs=8, radii=(1, 2, 4, 8, 16, 32)):
    """Horizon elevation angle (radians, may be negative) per direction: (dirs, H, W). Direction k points at
    angle 2*pi*k/dirs (counter-clockwise from +x, y up)."""
    out = np.empty((dirs,) + z.shape, np.float32)
    for k in range(dirs):
        a = 2 * np.pi * k / dirs
        hor = np.full(z.shape, -np.pi / 2, np.float32)
        for r in radii:
            hor = np.maximum(hor, np.arctan2(shift(z, np.cos(a) * r, -np.sin(a) * r) - z, r))
        out[k] = hor
    return out


def radii_up_to(rmax, start=1.0, factor=2.0):
    r, out = start, []
    while r <= rmax + 1e-6:
        out.append(r)
        r *= factor
    return tuple(out)


def ao(z, radius=32, dirs=8, strength=1.0, bias_deg=0.0, power=1.0, hor=None):
    """Horizon AO. radius: longest ray (px). bias: horizons lower than this are ignored (keeps gentle slopes from
    greying out flat areas). power > 1 darkens creases more than open areas."""
    H = horizons(z, dirs, radii_up_to(radius)) if hor is None else hor
    b = np.radians(bias_deg)
    occ = np.sin(np.clip(H - b, 0, None)).mean(0)
    a = np.clip(1 - strength * occ, 0, 1)
    return a ** power


def ao_multiscale(z, dirs=8, small=4, large=32, w_small=0.5, gain_small=2.0, strength=1.0):
    """Crevice AO (short rays) and broad AO (long rays) blended: crevices stay crisp, big shapes still read."""
    occ_s = np.zeros(z.shape, np.float32)
    occ_l = np.zeros(z.shape, np.float32)
    for k in range(dirs):
        a = 2 * np.pi * k / dirs
        hor = np.zeros(z.shape, np.float32)
        hs = None
        for r in radii_up_to(large):
            hor = np.maximum(hor, np.arctan2(shift(z, np.cos(a) * r, -np.sin(a) * r) - z, r))
            if r <= small:
                hs = hor.copy()
        occ_s += np.sin(hs if hs is not None else hor)
        occ_l += np.sin(hor)
    occ = w_small * gain_small * occ_s / dirs + (1 - w_small) * occ_l / dirs
    return np.clip(1 - strength * occ, 0, 1)


def ao_from_image(img, scales=(2, 4, 8, 16)):
    """'AO from the picture' as image tools do it: locally dark = occluded (no geometry involved)."""
    l = np.log(luminance_lin(img) + 1e-3)
    d = sum(np.maximum(ndi.gaussian_filter(l, s) - l, 0) for s in scales) / len(scales)
    return 1 - 0.8 * pos_norm(d)


def cast_shadow(z, az, el, steps=48, softness_deg=4.0):
    """Height-field shadow for a directional light (1 = lit), marching toward the light."""
    dc, dr = np.cos(az), -np.sin(az)
    worst = np.full(z.shape, -1e9, np.float32)
    t = 1.0
    while t <= steps:
        worst = np.maximum(worst, np.arctan2(shift(z, dc * t, dr * t) - z, t))
        t = t + 1.0 if t < 8 else t * 1.25
    s = np.radians(softness_deg)
    return smoothstep(-s, s, el - worst)


def shadow_from_horizons(H, az, el, softness_deg=4.0):
    """Cast shadow from a precomputed horizon map (what a 2D-light shader can do with an RGBA horizon texture)."""
    dirs = H.shape[0]
    f = (az % (2 * np.pi)) / (2 * np.pi) * dirs
    k0 = int(np.floor(f)) % dirs
    k1 = (k0 + 1) % dirs
    w = f - np.floor(f)
    hor = H[k0] * (1 - w) + H[k1] * w
    s = np.radians(softness_deg)
    return smoothstep(-s, s, el - hor)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a + 1e-12), 0, 1)
    return t * t * (3 - 2 * t)


# ====================================================================== light direction
def light_from_shading(img, n, albedo=None, glow=None, sigma=4.0):
    """Key-light direction that best explains the image's shading with the given normals:
    high-passed log shading ~ a*nx + b*ny + c*nz  ->  L ~ (a, b, c). Returns (az, el) in radians and a
    confidence (fraction of shading variance explained)."""
    Y = luminance_lin(img)
    l = np.log(Y + 1e-3)
    if albedo is not None:
        l = l - np.log(luminance_lin(albedo) + 1e-3)
    hp = lambda a: a - ndi.gaussian_filter(a, sigma)
    lh = hp(l)
    X = np.stack([hp(n[..., 0]), hp(n[..., 1]), hp(n[..., 2])], -1).reshape(-1, 3)
    w = chroma_weight(img).ravel() * ((Y > 0.002) & (Y < 0.95)).ravel()
    if glow is not None:
        w = w * (1 - np.clip(ndi.maximum_filter(glow, 7), 0, 1)).ravel()
    Wx = X * w[:, None]
    coef, *_ = np.linalg.lstsq(Wx.T @ X + 1e-6 * np.eye(3), Wx.T @ lh.ravel(), rcond=None)
    a, b, c = coef
    az = float(np.arctan2(b, a))
    el = float(np.clip(np.arctan2(c, np.hypot(a, b)), np.radians(5), np.radians(88)))
    pred = X @ coef
    conf = float(1 - np.sum(w * (lh.ravel() - pred) ** 2) / (np.sum(w * (lh.ravel() - np.average(lh.ravel(), weights=w + EPS)) ** 2) + EPS))
    return az, el, conf


def light_axis(img):
    """Structure-tensor light axis (sign ambiguous): the older classical estimate."""
    l = np.log(luminance_lin(img) + 1e-3)
    b = ndi.gaussian_filter(l, 1.0) - ndi.gaussian_filter(l, 4.0)
    gc, gr = grad(b)
    T = np.array([[np.mean(gc * gc), np.mean(gc * -gr)], [np.mean(gc * -gr), np.mean(gr * gr)]])
    w, v = np.linalg.eigh(T)
    u = v[:, 1]
    return float(np.arctan2(u[1], u[0]))


# ====================================================================== shadows from the picture
def shadow_ratio(img, albedo, n, az, el, ambient=0.25, glow=None):
    """Shadowed where the observed shading is much darker than the normals predict for the key light.
    Returns a shadow score 0..1 (1 = in shadow)."""
    L = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], np.float32)
    S = np.log(luminance_lin(img) + 1e-3) - np.log(luminance_lin(albedo) + 1e-3)
    P = np.log(ambient + (1 - ambient) * np.clip(n @ L, 0, None) + 1e-3)
    r = S - P
    r = r - ndi.gaussian_filter(r, max(img.shape[:2]) / 16)
    sc = smoothstep(0.15, 0.9, -r)
    if glow is not None:
        sc = sc * (1 - np.clip(glow, 0, 1))
    return sc.astype(np.float32)


# ====================================================================== cavity / convexity
def curvature(z, sigma=1.5):
    """Laplacian of the smoothed height: positive = concave (creases), negative = convex (edges).
    Gaussian (reflect) then the 5-point Laplacian (edges clamped), exactly as the C# port."""
    return ndi.laplace(ndi.gaussian_filter(z.astype(np.float32), sigma, mode="reflect"), mode="nearest").astype(np.float32)


def curvature_multiscale(z, sigmas=(1.0, 2.0, 4.0)):
    """Scale-normalised curvature summed over scales (thin creases and wide grooves both count)."""
    return sum(curvature(z, s) * s for s in sigmas) / len(sigmas)


def cavity_scores(img, z, albedo=None, sigma=1.5):
    """Several cavity detectors (higher = more cavity), for the comparison in evaluate_props.py."""
    l = np.log(luminance_lin(img) + 1e-3)
    out = {
        "laplacian": pos_norm(curvature(z, sigma)),
        "laplacian_ms": pos_norm(curvature_multiscale(z)),
        "ao_small": 1 - ao(z, radius=4),
        "darkness": pos_norm(ndi.gaussian_filter(l, 3) - ndi.gaussian_filter(l, 0.7)),
    }
    if albedo is not None:
        s = l - np.log(luminance_lin(albedo) + 1e-3)            # shading layer: paint is divided out
        out["shading_dark"] = pos_norm(ndi.gaussian_filter(s, 3) - ndi.gaussian_filter(s, 0.7))
        out["lap_x_shading"] = np.sqrt(out["laplacian"] * (0.25 + 0.75 * out["shading_dark"]))
    out["lap_x_ao"] = np.sqrt(out["laplacian"] * (0.25 + 0.75 * pos_norm(out["ao_small"])))
    return out


def convex_scores(img, z, albedo=None, sigma=1.5):
    l = np.log(luminance_lin(img) + 1e-3)
    out = {
        "laplacian": pos_norm(-curvature(z, sigma)),
        "laplacian_ms": pos_norm(-curvature_multiscale(z)),
        "brightness": pos_norm(ndi.gaussian_filter(l, 0.7) - ndi.gaussian_filter(l, 3)),
    }
    if albedo is not None:
        s = l - np.log(luminance_lin(albedo) + 1e-3)
        out["shading_bright"] = pos_norm(ndi.gaussian_filter(s, 0.7) - ndi.gaussian_filter(s, 3))
        out["lap_x_shading"] = np.sqrt(out["laplacian"] * (0.25 + 0.75 * out["shading_bright"]))
    return out


# ====================================================================== emitters
def emitter_instances(glow, img=None, thresh=0.5, min_area=2, split_colour=False, hue_gap=0.15):
    """Connected glowing blobs -> instance label map (0 = none) and a list of dicts (id, centroid, area, colour).
    split_colour separates touching lights of clearly different, saturated hue (each part >= 30 % of the blob)."""
    m = (glow > thresh).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros(lab.shape, np.int32)
    items, nid = [], 0
    hsv = None
    if split_colour and img is not None:
        hsv = cv2.cvtColor((np.clip(img[..., :3], 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        sel = lab == i
        groups = [sel]
        if hsv is not None and sel.sum() >= 12:
            sat = hsv[..., 1] / 255 > 0.3
            s2 = sel & sat
            if s2.sum() >= 8:
                ang = np.exp(2j * np.pi * hsv[..., 0][s2] / 180)
                # 2-means on the hue circle
                c = [ang[np.argmin(ang.real)], ang[np.argmax(ang.real)]]
                for _ in range(5):
                    d0, d1 = np.abs(ang - c[0]), np.abs(ang - c[1])
                    g = d1 < d0
                    if g.all() or (~g).all():
                        break
                    c = [ang[~g].mean(), ang[g].mean()]
                gap = abs(np.angle(c[0] / (c[1] + 1e-9))) / (2 * np.pi)
                if gap > hue_gap and 0.3 <= g.mean() <= 0.7:
                    allh = np.exp(2j * np.pi * hsv[..., 0] / 180)
                    side = np.abs(allh - c[1]) < np.abs(allh - c[0])
                    groups = [sel & ~side, sel & side]
        for g in groups:
            if g.sum() < min_area:
                continue
            nid += 1
            out[g] = nid
            rr, cc = np.nonzero(g)
            col = img[g].mean(0).tolist() if img is not None else None
            items.append(dict(id=nid, x=float(cc.mean()), y=float(rr.mean()), area=int(g.sum()), colour=col))
    return out, items


def instance_values(lab, seed=0):
    """Per-instance random value in (0, 1] (0 = no instance): lets a shader give every LED its own blink phase."""
    rng = np.random.default_rng(seed)
    lut = np.concatenate([[0.0], rng.uniform(0.05, 1.0, lab.max() + 1)])
    return lut[lab].astype(np.float32)


# ====================================================================== parts
def srgb_to_lab(img):
    """sRGB 0..1 -> CIE L*a*b* (D65), L in 0..100."""
    lin = srgb_to_lin(np.clip(img[..., :3], 0, 1))
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1).astype(np.float32)


def part_edges(img, albedo, z, w_colour=1.0, w_relief=1.0):
    """Boundary strength 0..1 between parts: colour edges of the de-lit albedo and concave creases of the relief."""
    src = albedo if albedo is not None else img
    lab = srgb_to_lab(src)
    g = 0
    for c in range(3):
        a, b = grad(ndi.gaussian_filter(lab[..., c], 0.8))
        g = g + a * a + b * b
    e_col = pos_norm(np.sqrt(g), 98)
    e_rel = pos_norm(curvature(z, 1.0), 98)
    return np.clip(np.maximum(w_colour * e_col, w_relief * e_rel), 0, 1)


def segments(edges, thresh=0.25, min_area=24):
    """Regions from an edge map: seeds are connected areas well away from edges (4-connected, eroded 3x3),
    then a priority flood over the edge strength (a watershed) labels every pixel. Same algorithm as the C# port."""
    import heapq
    H, W = edges.shape
    core = ndi.binary_erosion(edges < thresh, np.ones((3, 3), bool), border_value=1)
    lab, n = ndi.label(core, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = sizes >= min_area
    keep[0] = False
    remap = np.zeros(n + 1, np.int32)
    remap[keep] = np.arange(1, keep.sum() + 1)
    lab = remap[lab]
    out = lab.ravel().copy()
    e = edges.ravel()
    heap, cnt = [], 0
    seeded = np.nonzero(out)[0]
    for i in seeded:
        r, c = divmod(int(i), W)
        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= rr < H and 0 <= cc < W and out[rr * W + cc] == 0:
                heapq.heappush(heap, (float(e[rr * W + cc]), cnt, rr * W + cc, int(out[i]))); cnt += 1
    while heap:
        v, _, j, l = heapq.heappop(heap)
        if out[j]:
            continue
        out[j] = l
        r, c = divmod(j, W)
        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= rr < H and 0 <= cc < W and out[rr * W + cc] == 0:
                heapq.heappush(heap, (max(v, float(e[rr * W + cc])), cnt, rr * W + cc, l)); cnt += 1
    return out.reshape(H, W)


# ====================================================================== flow / anisotropy
def structure_tensor(a, sigma_d=1.0, sigma_i=3.0):
    a = ndi.gaussian_filter(a.astype(np.float32), sigma_d)
    gc, gr = grad(a)
    gy = -gr                                    # y up
    return ndi.gaussian_filter(gc * gc, sigma_i), ndi.gaussian_filter(gc * gy, sigma_i), ndi.gaussian_filter(gy * gy, sigma_i)


def flow_orientation(sources, sigma_d=1.0, sigma_i=3.0):
    """Line orientation (along stripes, grooves, cables) and coherence 0..1 from the summed, energy-normalised
    structure tensors of the given 2D arrays. Returns (theta in [0, pi), coherence)."""
    Jxx = Jxy = Jyy = 0
    for a in sources:
        xx, xy, yy = structure_tensor(a, sigma_d, sigma_i)
        e = np.percentile(xx + yy, 95) + EPS
        Jxx, Jxy, Jyy = Jxx + xx / e, Jxy + xy / e, Jyy + yy / e
    phi = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)        # gradient orientation
    theta = np.mod(phi + np.pi / 2, np.pi)            # lines run across the gradient
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (Jxx + Jyy + 1e-4)
    return theta.astype(np.float32), np.clip(coh, 0, 1).astype(np.float32)


def flow_map_rg(theta, conf):
    """Encode for a texture: RG = conf * (cos theta, sin theta) * 0.5 + 0.5 (direction, sign chosen with x >= 0)."""
    return np.stack([conf * np.cos(theta), conf * np.sin(theta)], -1) * 0.5 + 0.5


# ====================================================================== thickness
def local_thickness(mask, rmax=16):
    """Radius of the largest inscribed disc covering each pixel of the mask (Hildebrand-Ruegsegger), with exact
    Euclidean distances: centres of discs of radius >= R are pixels R or more away from the outside, and a pixel is
    covered when it lies within R - 0.5 of such a centre."""
    mask = mask.astype(bool)
    dt = ndi.distance_transform_edt(mask)
    r = np.zeros(mask.shape, np.float32)
    for R in range(1, rmax + 1):
        centres = dt >= R
        if not centres.any():
            break
        cover = ndi.distance_transform_edt(~centres) <= R - 0.5
        r[cover & mask] = R
    return r


def thickness(z, sigma_base=6.0, k=0.35, rmax=16):
    """Raised objects (height above a smoothed base) and their local radius in pixels (0 = not raised)."""
    top = z - ndi.gaussian_filter(z, sigma_base)
    mask = top > k * np.std(top)
    mask = ndi.binary_opening(mask, iterations=1)
    return local_thickness(mask, rmax), mask


def translucency(radius, thin_px=3.0):
    """0..1, high on thin raised parts (light passes through tentacle tips, cables, leaves)."""
    return np.where(radius > 0, np.exp(-radius / thin_px), 0).astype(np.float32)


# ====================================================================== orders (masks that grow over time)
def equalize(score, mask=None):
    """Rank-normalise to uniform 0..1, so `order > 1 - c` covers the fraction c of the pixels."""
    s = np.asarray(score, np.float64)
    flat = s.ravel()
    order = np.argsort(flat, kind="stable")
    ranks = np.empty(flat.size, np.float64)
    ranks[order] = np.arange(flat.size)
    out = (ranks / max(1, flat.size - 1)).reshape(s.shape)
    if mask is not None:
        out = out * mask
    return out.astype(np.float32)


def hash_noise(shape, seed=0):
    """Per-pixel value in [-1, 1) from an integer hash of (x, y, seed); identical in the C# port."""
    H, W = shape
    y, x = np.mgrid[0:H, 0:W].astype(np.uint64)
    h = (x * np.uint64(374761393) + y * np.uint64(668265263) + np.uint64(seed) * np.uint64(2246822519)) & np.uint64(0xFFFFFFFF)
    h = ((h ^ (h >> np.uint64(13))) * np.uint64(1274126177)) & np.uint64(0xFFFFFFFF)
    h = h ^ (h >> np.uint64(16))
    return (h.astype(np.float64) / 2 ** 32 * 2 - 1).astype(np.float32)


def noise(shape, seed=0, scale=16.0):
    """Three octaves of blurred hash noise, normalised to 0..1 (breakup for the order maps)."""
    w0 = hash_noise(shape, seed)
    a = sum(ndi.gaussian_filter(w0, scale / 2 ** o, mode="reflect") * 2 ** o for o in range(3))
    return norm01(a, 0.5, 99.5)


def snow_order(n, z, breakup=0.25, seed=0):
    """Where snow / dust settles first: faces pointing up the image, flat tops, creases; with natural breakup."""
    up = smoothstep(-0.2, 0.6, n[..., 1])
    flat = n[..., 2] ** 4
    cav = pos_norm(curvature(z, 2.0))
    s = 0.55 * up + 0.25 * flat + 0.2 * cav
    return equalize(s * (1 - breakup) + breakup * noise(z.shape, seed, max(z.shape) / 32))


def wet_order(z, n, breakup=0.2, seed=1):
    """Where water collects first: low, flat, concave areas."""
    h = norm01(ndi.gaussian_filter(z, max(z.shape) / 256))
    s = 0.5 * (1 - h) + 0.3 * pos_norm(curvature(z, 2.5)) + 0.2 * n[..., 2] ** 8
    return equalize(s * (1 - breakup) + breakup * noise(z.shape, seed, max(z.shape) / 21.3))


def dissolve_order(z, edges=None, breakup=0.5, seed=2):
    """Burn / dissolve order: starts in creases, low areas and along part edges, broken up by noise."""
    s = 0.35 * (1 - norm01(z)) + 0.3 * pos_norm(curvature(z, 1.5))
    if edges is not None:
        s = s + 0.35 * edges
    return equalize(s * (1 - breakup) + breakup * noise(z.shape, seed, max(z.shape) / 42.7))


def rim(n, power=1.0):
    """Tilt of the surface (0 flat, 1 edge-on): a rim mask for 2D rim lights."""
    return np.clip(np.sqrt(np.clip(1 - n[..., 2] ** 2, 0, 1)) / 0.8, 0, 1) ** power


def depth_layers(depth01, k=4, soft=0.04):
    """k soft masks (near ... far) splitting the depth range at its quantiles; they sum to 1."""
    qs = np.quantile(depth01, np.linspace(0, 1, k + 1)[1:-1])[::-1]      # nearness: high = near
    edges = np.concatenate([[np.inf], qs, [-np.inf]])
    layers = []
    for i in range(k):
        hi, lo = edges[i], edges[i + 1]
        a = smoothstep(lo - soft, lo + soft, depth01) if np.isfinite(lo) else np.ones_like(depth01)
        b = 1 - smoothstep(hi - soft, hi + soft, depth01) if np.isfinite(hi) else np.ones_like(depth01)
        layers.append(a * b)
    L = np.stack(layers, 0)
    return (L / (L.sum(0, keepdims=True) + EPS)).astype(np.float32)


def predict_learned(model, img):
    """Every output of a multi-head network (model_torch.UNet with props=True) for one image."""
    import model_torch as MT
    return MT.predict_all(model, img.astype(np.float32), device="cpu")


def dirt(ao_small, cavity, seed=3, breakup=0.4):
    """Weathering dirt (1 = dirty): crevice AO and cavity, broken up by noise (same as Props.Dirt in C#)."""
    nz = noise(ao_small.shape, seed, max(ao_small.shape) / 42.7)
    d = 0.6 * (1 - ao_small) * 1.6 + 0.4 * cavity
    return np.clip(d * (1 - breakup + breakup * 2 * nz), 0, 1).astype(np.float32)


# ====================================================================== v0.4: indices, glow groups, fuel, creep, signed flow
# References for Props.cs v0.4 (parity-tested). Float32 where a threshold decides, to match the C# arithmetic.
def rank_indices(lab, max_index=255, wrap=False):
    """Instance index by area (largest first; ties by the first pixel in raster order), 1..max_index. Past
    max_index: 0 (wrap False: emitters) or 1 + (rank - 1) % max_index (wrap True: parts). Returns (index map, lut)."""
    ids = np.asarray(lab).ravel()
    nl = int(ids.max()) if ids.size else 0
    lut = np.zeros(nl + 1, np.int32)
    if nl == 0:
        return np.zeros_like(lab, dtype=np.int32), lut
    area = np.bincount(ids, minlength=nl + 1)
    first = np.full(nl + 1, ids.size, np.int64)
    np.minimum.at(first, ids, np.arange(ids.size))
    labels = sorted((l for l in range(1, nl + 1) if area[l] > 0), key=lambda l: (-area[l], first[l]))
    for r, l in enumerate(labels, 1):
        lut[l] = r if r <= max_index else ((1 + (r - 1) % max_index) if wrap else 0)
    return lut[lab].astype(np.int32), lut


def hue_deg(r, g, b):
    """HSV hue in degrees (float32 arithmetic as in Props.Hue); 0 for greys."""
    r, g, b = (np.asarray(v, np.float32) for v in (r, g, b))
    mx = np.maximum(r, np.maximum(g, b)); mn = np.minimum(r, np.minimum(g, b)); d = (mx - mn).astype(np.float32)
    ds = np.where(d > 1e-9, d, np.float32(1)).astype(np.float32)
    hr = np.float32(60) * np.fmod((g - b) / ds, np.float32(6))
    hg = np.float32(60) * ((b - r) / ds + np.float32(2))
    hb = np.float32(60) * ((r - g) / ds + np.float32(4))
    h = np.where(mx == r, hr, np.where(mx == g, hg, hb)).astype(np.float32)
    h = np.where(h < 0, h + np.float32(360), h)
    return np.where(d <= 1e-9, np.float32(0), h).astype(np.float32)


def colour_class(r, g, b):
    """0 neutral, 1 warm (hue < 60 or >= 340), 2 cool (160..280); HSV saturation <= 0.25 is neutral."""
    r, g, b = (np.asarray(v, np.float32) for v in (r, g, b))
    mx = np.maximum(r, np.maximum(g, b)); mn = np.minimum(r, np.minimum(g, b))
    s = (mx - mn) / (mx + np.float32(1e-6))
    h = hue_deg(r, g, b)
    c = np.where((h < 60) | (h >= 340), 1, np.where((h >= 160) & (h < 280), 2, 0))
    return np.where(s <= np.float32(0.25), 0, c).astype(np.int32)


def dilate_labels(lab, r=4):
    cur = np.asarray(lab, np.int32).copy()
    for _ in range(r):
        m = ndi.maximum_filter(cur, size=3, mode="nearest")
        cur = np.where(cur == 0, m, cur)
    return cur


def glow_groups(glow, lab, items, img, channel_of=(0, 1, 2)):
    """Glow split into three planes by colour class; items are dicts with 'id' and 'colour' (mean sRGB)."""
    nl = max(int(lab.max()), max([it["id"] for it in items], default=0))
    cls = np.zeros(nl + 1, np.int32)
    for it in items:
        c = it["colour"]
        cls[it["id"]] = int(colour_class(c[0], c[1], c[2]))
    dl = dilate_labels(lab, 4)
    pix = colour_class(img[..., 0], img[..., 1], img[..., 2])
    c = np.where(dl > 0, cls[dl], pix)
    out = np.zeros((3,) + glow.shape, np.float32)
    on = glow > 0
    for k in range(3):
        sel = on & (np.asarray(channel_of)[c] == k)
        out[k][sel] = glow[sel]
    return out


def smooth32(a, b, x):
    """smoothstep in float32, as Props.Smooth."""
    a, b = np.float32(a), np.float32(b)
    t = (np.asarray(x, np.float32) - a) / (b - a + np.float32(1e-12))
    t = np.clip(t, 0, 1).astype(np.float32)
    return (t * t * (np.float32(3) - np.float32(2) * t)).astype(np.float32)


def organic(img):
    """Plant-like colours: hue 25..150 deg (feathered 15), saturation from 0.12, not near black."""
    r, g, b = (img[..., k].astype(np.float32) for k in range(3))
    mx = np.maximum(r, np.maximum(g, b)); mn = np.minimum(r, np.minimum(g, b))
    s = (mx - mn) / (mx + np.float32(1e-6))
    h = hue_deg(r, g, b)
    return smooth32(10, 25, h) * (1 - smooth32(150, 165, h)) * smooth32(0.12, 0.35, s) * smooth32(0.06, 0.15, mx)


def fuel_burnable(img, metal=None, rough=None, glow=None, thin=None, wrap=False):
    sh = img.shape[:2]
    m = np.zeros(sh, np.float32) if metal is None else metal.astype(np.float32)
    ro = np.full(sh, 0.5, np.float32) if rough is None else rough.astype(np.float32)
    g = np.zeros(sh, np.float32) if glow is None else np.clip(glow, 0, 1).astype(np.float32)
    t = np.zeros(sh, np.float32) if thin is None else thin.astype(np.float32)
    f = (1 - m) * smooth32(0.35, 0.7, ro) * (1 - g) * (0.35 + 0.65 * np.maximum(t, organic(img)))
    return np.clip(ndi.gaussian_filter(f.astype(np.float32), 1.0, mode="wrap" if wrap else "reflect"), 0, 1)


def fuel_source_min_area(w, h):
    return max(64, (w * h) // 4000)


def fuel_source(glow, grown_labels, items, min_area, wrap=False):
    """Permanent fire sources: the glow of warm emitters of at least min_area pixels (labels grown by 4 px),
    grown by 2 px more. items: dicts with id, area, colour."""
    nl = max(int(grown_labels.max()), max([it["id"] for it in items], default=0))
    src = np.zeros(nl + 1, bool)
    for it in items:
        c = it["colour"]
        src[it["id"]] = it["area"] >= min_area and int(colour_class(c[0], c[1], c[2])) == 1
    m = np.where((grown_labels > 0) & src[grown_labels], np.clip(glow, 0, 1), 0).astype(np.float32)
    return np.clip(ndi.maximum_filter(m, size=5, mode="wrap" if wrap else "reflect"), 0, 1)


def creep_order(cavity, edges, ao16, breakup=0.4, seed=4):
    """Moss / rust / corruption order: cavities, occluded areas and part seams first, broken up by noise."""
    s = 0.45 * cavity + 0.3 * (1 - ao16) + (0.25 * edges if edges is not None else 0)
    return equalize(s * (1 - breakup) + breakup * noise(cavity.shape, seed, max(cavity.shape) / 32))


def flow_dir(theta, conf, z, lo=0.25, hi=0.6, min_area=16, slope_sigma=3.0, consistent=0.25):
    """Signed flow (the v0.4 _flowdir file): see Props.FlowDir. Returns (4, H, W): RG direction * 0.5 + 0.5,
    B distance from the upstream end / longest side, A strength. Pure Python loops: for tests at small sizes."""
    import heapq
    from collections import deque
    H, W = theta.shape
    A = smooth32(lo, hi, conf)
    ux = np.cos(theta.astype(np.float64)).astype(np.float32)
    uy = np.sin(theta.astype(np.float64)).astype(np.float32)
    zs = ndi.gaussian_filter(z.astype(np.float32), slope_sigma, mode="reflect").astype(np.float32)
    zp = np.pad(zs, 1, mode="edge")
    gx = (zp[1:-1, 2:] - zp[1:-1, :-2]) * np.float32(0.5)
    gy = -(zp[2:, 1:-1] - zp[:-2, 1:-1]) * np.float32(0.5)
    s = -(gx * ux + gy * uy)
    Af, uxf, uyf, sf = A.ravel(), ux.ravel(), uy.ravel(), s.ravel()
    n = H * W
    sign = np.zeros(n, np.int32); region = np.zeros(n, np.int32); keep = np.zeros(n, bool)
    dist = np.full(n, np.inf, np.float32)
    on = Af > np.float32(0.01)
    nreg = 0
    D2, C675 = np.float32(1.41421356), np.float32(0.38268343)
    nb = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    for seed in range(n):
        if region[seed] or not on[seed]:
            continue
        nreg += 1
        members = []
        region[seed] = nreg; sign[seed] = 1
        q = deque([seed])
        while q:
            p = q.popleft(); members.append(p)
            py, px = divmod(p, W)
            for dy, dx in nb:
                qy, qx = py + dy, px + dx
                if qy < 0 or qy >= H or qx < 0 or qx >= W:
                    continue
                k = qy * W + qx
                if region[k] or not on[k]:
                    continue
                region[k] = nreg
                d = np.float32(sign[p]) * (uxf[p] * uxf[k] + uyf[p] * uyf[k])
                sign[k] = 1 if d >= 0 else -1
                q.append(k)
        if len(members) < min_area:
            continue
        mb = np.array(members)
        a64, sg = Af[mb].astype(np.float64), sign[mb].astype(np.float64)
        S = 0.0; T = 0.0; mx = 0.0; my = 0.0
        for a_, s_, g_, x_, y_ in zip(a64, sf[mb].astype(np.float64), sg, uxf[mb].astype(np.float64), uyf[mb].astype(np.float64)):
            S += a_ * s_ * g_; T += a_ * abs(s_); mx += a_ * g_ * x_; my += a_ * g_ * y_
        if T > 1e-12 and abs(S) > consistent * T:
            flip = S < 0
        else:
            mag = np.hypot(mx, my)
            flip = mag > 1e-9 and ((mx < 0) if abs(mx) >= 0.2 * mag else (my < 0))
        if flip:
            sign[mb] = -sign[mb]; mx, my = -mx, -my
        keep[mb] = True
        heap, order = [], 0
        for p in members:
            sx, sy = np.float32(sign[p]) * uxf[p], np.float32(sign[p]) * uyf[p]
            bx = -int(np.sign(sx)) if abs(sx) > C675 else 0
            by = int(np.sign(sy)) if abs(sy) > C675 else 0
            qy, qx = p // W + by, p % W + bx
            if qx < 0 or qx >= W or qy < 0 or qy >= H or region[qy * W + qx] != nreg:
                dist[p] = 0.0; heapq.heappush(heap, (np.float32(0.0), order, p)); order += 1
        while heap:
            dp, _, p = heapq.heappop(heap)
            if dp > dist[p]:
                continue
            py, px = divmod(p, W)
            sx, sy = np.float32(sign[p]) * uxf[p], np.float32(sign[p]) * uyf[p]
            for dy, dx in nb:
                qy, qx = py + dy, px + dx
                if qy < 0 or qy >= H or qx < 0 or qx >= W:
                    continue
                k = qy * W + qx
                if region[k] != nreg:
                    continue
                ln = D2 if (dx and dy) else np.float32(1)
                if (np.float32(dx) * sx - np.float32(dy) * sy) / ln <= np.float32(0.5):
                    continue
                nd = np.float32(dp + ln)
                if nd < dist[k]:
                    dist[k] = nd; heapq.heappush(heap, (nd, order, k)); order += 1
        mag2 = np.hypot(mx, my)
        if mag2 > 1e-9:
            ex, ey = mx / mag2, my / mag2
            t = ex * (mb % W) - ey * (mb // W)
            unreached = np.isinf(dist[mb])
            dist[mb[unreached]] = (t[unreached] - t.min()).astype(np.float32)
        dist[mb[np.isinf(dist[mb])]] = 0.0
    L = np.float32(max(W, H))
    R = np.where(keep, 0.5 + 0.5 * sign * uxf, 0.5); G = np.where(keep, 0.5 + 0.5 * sign * uyf, 0.5)
    B = np.where(keep, np.minimum(1, dist / L), 0); Ao = np.where(keep, Af, 0)
    return np.stack([R, G, B, Ao]).reshape(4, H, W).astype(np.float32)
