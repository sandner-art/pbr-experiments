"""
Albedo from the picture's light: model how the picture was lit, then divide that light out.

The picture is taken as  picture = albedo x shading (+ glow), per colour channel, with

    shading = a * AO  +  k * max(0, N.L) * lit  +  f * max(0, N.F)  +  s * spill

  AO, N, L, lit   the network's AO, normals, key-light direction and cast-shadow mask (lit = 1 - shadow); with a
                  depth map (Depth Anything 3), the shadow can also be cast from the depth (`depth_shadow`)
  F               a fill light from the opposite side
  spill           the light the glows throw on nearby surfaces (the glow map's emission, blurred; with depth, only
                  onto surfaces at a similar depth)
  a, k, f, s      per channel, fitted per picture: neighbouring pixels of the same material have the same albedo, so
                  their brightness ratio is the ratio of their shading. A coloured key light against a differently
                  coloured ambient shows up as different coefficients per channel.

The albedo is then picture / shading. With keep_colour (default) the overall colour of the light is left in the
albedo (painted art: the palette is the design) and only the difference between lit and shadowed parts is removed;
inside glows the albedo is filled in from around them (the light itself goes to the emission map); the sky keeps the
picture. The result is brought to the picture's median brightness.

    from albedo_light import albedo_from_light
    alb, info = albedo_from_light(img, net, glow=glow, depth=None, sky=None)

net: a dict with normal, ao, shadow (1 = in shadow), light (3,), as model_torch.predict_all returns.
"""
import numpy as np
from scipy import ndimage as ndi

LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def lin(c):
    c = np.clip(np.asarray(c, np.float32), 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def srgb(x):
    x = np.clip(np.asarray(x, np.float32), 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def depth_shadow(depth, light, relief=0.05):
    """1 = lit: shadows cast by a depth map (larger = farther) under a directional light, as a height field whose
    relief is `relief` x the picture's size (Depth Anything 3 has no absolute scale)."""
    from synth import soft_shadow
    d = np.asarray(depth, np.float32)
    lo, hi = np.percentile(d, [1, 99])
    h = -(d - lo) / max(hi - lo, 1e-6) * relief * max(d.shape)
    l = np.asarray(light, np.float32) / (np.linalg.norm(light) + 1e-6)
    az, el = np.arctan2(l[1], l[0]), np.arcsin(np.clip(l[2], -1, 1))
    return soft_shadow(h, az, max(el, np.radians(3)))


def terms(net, glow_rgb=None, depth=None, shadow_from_depth=0.0):
    """The shading's building blocks (H, W) each, and the cast-shadow mask used."""
    n = net["normal"] / (np.linalg.norm(net["normal"], axis=-1, keepdims=True) + 1e-6)
    l = np.asarray(net["light"], np.float32)
    l = l / (np.linalg.norm(l) + 1e-6)
    fdir = np.array([-l[0], -l[1], max(0.5, l[2])], np.float32)
    fdir /= np.linalg.norm(fdir)
    lit = 1 - np.clip(net["shadow"], 0, 1)
    if depth is not None and shadow_from_depth > 0:
        lit = lit * (1 - shadow_from_depth) + np.minimum(lit, depth_shadow(depth, l)) * shadow_from_depth
    T = dict(ambient=np.clip(net["ao"], 0, 1), key=np.clip(n @ l, 0, None) * lit, fill=np.clip(n @ fdir, 0, None))
    if glow_rgb is not None and glow_rgb.max() > 0:
        T["spill"] = spill(glow_rgb, depth)
    return T, lit


def spill(glow_rgb, depth=None, radius=0.04):
    """Light from the glows on the surfaces around them: the emission blurred over `radius` x the picture's size;
    with depth, mostly onto surfaces at the depth of the light (six depth slices)."""
    H, W = glow_rgb.shape[:2]
    sig = radius * max(H, W)
    blur = lambda a: np.stack([ndi.gaussian_filter(a[..., c], sig) for c in range(3)], -1)
    if depth is None:
        return blur(glow_rgb)
    d = np.asarray(depth, np.float32)
    lo, hi = np.percentile(d, [1, 99])
    d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    out = np.zeros_like(glow_rgb)
    centres = np.linspace(0, 1, 6)
    for c0 in centres:
        wsrc = np.exp(-((d - c0) / 0.15) ** 2)[..., None]
        out += blur(glow_rgb * wsrc) * np.exp(-((d - c0) / 0.15) ** 2)[..., None]
    return out / (sum(np.exp(-((d - c) / 0.15) ** 2) for c in centres)[..., None] + 1e-6)


def fit(L, T, valid, step=2, max_pairs=60000, seed=0):
    """Per channel, the coefficients with which neighbouring pixels of one material get the same albedo: for pixel
    pairs (x, y) a few pixels apart, log I(x) - log I(y) should equal log S(x) - log S(y). Pairs of the same colour
    (likely the same material) count most, and a robust loss lets material edges go. -> (names, (3, n_terms) >= 0)."""
    from scipy.optimize import least_squares
    names = list(T)
    H, W = L.shape[:2]
    chrom = L / (L.sum(-1, keepdims=True) + 1e-4)
    rng = np.random.default_rng(seed)
    P = []
    for dy, dx in ((0, step), (step, 0), (step, step), (step, -step), (0, 3 * step), (3 * step, 0)):
        y0 = np.arange(0, H - dy)
        x0 = np.arange(max(0, -dx), W - max(dx, 0))
        yy, xx = np.meshgrid(y0, x0, indexing="ij")
        a, b = (yy.ravel(), xx.ravel()), (yy.ravel() + dy, xx.ravel() + dx)
        ok = valid[a] & valid[b]
        P.append((a[0][ok], a[1][ok], b[0][ok], b[1][ok]))
    ay, ax, by, bx = (np.concatenate([p[k] for p in P]) for k in range(4))
    if len(ay) > max_pairs:
        k = rng.choice(len(ay), max_pairs, replace=False)
        ay, ax, by, bx = ay[k], ax[k], by[k], bx[k]
    w = np.exp(-(np.abs(chrom[ay, ax] - chrom[by, bx]).sum(-1) / 0.03) ** 2)
    sw = np.sqrt(w + 1e-3)
    coefs = np.zeros((3, len(names)), np.float32)
    for c in range(3):
        Tc = [T[k] if T[k].ndim == 2 else T[k][..., c] for k in names]
        TA = np.stack([t[ay, ax] for t in Tc], 1).astype(np.float64)
        TB = np.stack([t[by, bx] for t in Tc], 1).astype(np.float64)
        target = np.log(L[ay, ax, c] + 1e-3) - np.log(L[by, bx, c] + 1e-3)
        scale = np.array([max(float(np.mean(t)), 1e-4) for t in Tc])
        eps = 0.02

        def res(v):
            sa, sb = TA @ (v / scale) + eps, TB @ (v / scale) + eps
            return sw * (target - (np.log(sa) - np.log(sb)))
        v0 = np.full(len(names), 1.0 / len(names))
        r = least_squares(res, v0, bounds=(0, np.inf), loss="soft_l1", f_scale=0.1, max_nfev=200)
        v = r.x / scale
        coefs[c] = v / (v.sum() + 1e-12)
    return names, coefs


def albedo_from_light(img, net, glow=None, depth=None, sky=None, alpha=None, keep_colour=True, shadow_from_depth=0.5,
                      use_spill=True, floor=0.12):
    """img: sRGB (H, W, 3) 0..1. glow: the glow map 0..1 (the light itself), optional. depth: larger = farther,
    optional. sky: 0..1, optional. -> (albedo sRGB, info dict with shading and the fitted coefficients)."""
    L = lin(img)
    H, W = L.shape[:2]
    g = np.zeros((H, W), np.float32) if glow is None else np.clip(glow, 0, 1)
    core = g > 0.5
    E = L * g[..., None] if (use_spill and core.any()) else None
    T, lit = terms(net, E, depth, shadow_from_depth if depth is not None else 0.0)
    valid = ~ndi.binary_dilation(core, iterations=3)
    if sky is not None:
        valid &= sky < 0.5
    if alpha is not None:
        valid &= alpha > 0.5
    names, C = fit(L, T, valid)
    S = np.zeros_like(L)
    for i, k in enumerate(names):
        t = T[k] if T[k].ndim == 3 else T[k][..., None]
        S += C[None, None, :, i] * t
    if keep_colour:                     # leave the light's overall colour in the albedo: equal mean shading per channel
        m = np.array([np.median(S[..., c][valid]) for c in range(3)], np.float32)
        S = S / (m[None, None] + 1e-6) * m.mean()
    Sm = np.median((S @ LUM)[valid]) if valid.any() else float(S.mean())
    S = np.maximum(S, floor * Sm)       # no division by near-zero shading (deep shadow, outlines)
    out = finish(L / S, L, img, core, valid, sky)
    return out, dict(shading=S, coefs={k: C[:, i].tolist() for i, k in enumerate(names)}, lit=lit)


def guided(I, p, r, eps=1e-3):
    """He et al.'s guided filter with a grey guide: smooths p, keeps the edges of I."""
    import cv2
    box = lambda x: cv2.blur(x, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)
    mI, mp = box(I), box(p)
    a = (box(I * p) - mI * mp) / (box(I * I) - mI * mI + eps)
    return (box(a) * I + box(mp - a * mI)).astype(np.float32)


def net_shading(L, net_albedo, radius=2):
    """The grey shading the network implies: picture brightness / network-albedo brightness, lightly smoothed."""
    S = np.log((L @ LUM + 1e-3) / (lin(net_albedo) @ LUM + 1e-3)).astype(np.float32)
    return np.exp(guided(srgb(L @ LUM), S, radius)) if radius > 0 else np.exp(S)


def finish(A, L, img, core, valid, sky, min_level=0.08):
    """Fill the lights from around them, match the picture's median brightness (at least min_level, linear: a dark
    painting is dark because of its light, not its colours), soft ceiling, keep the sky."""
    H, W = L.shape[:2]
    if core is not None and core.any():
        import cv2
        top = np.percentile(A, 99.5) + 1e-6
        a8 = (srgb(np.clip(A / top, 0, 1)) * 255).astype(np.uint8)
        filled = cv2.inpaint(a8, ndi.binary_dilation(core, iterations=1).astype(np.uint8), 5, cv2.INPAINT_TELEA)
        A = np.where(core[..., None], lin(filled.astype(np.float32) / 255) * top, A)
    w = valid if valid is not None and valid.any() else np.ones((H, W), bool)
    A = A * (max(float(np.median((L @ LUM)[w])), min_level) / (np.median((A @ LUM)[w]) + 1e-6))
    A = np.where(A > 0.8, 0.8 + 0.2 * (1 - np.exp(-(A - 0.8) / 0.2)), A)
    out = srgb(A)
    if sky is not None:
        out = out * (1 - sky[..., None]) + img * sky[..., None]
    return out


def colour_kept(img, net_albedo, radius=8):
    """The simplest variant: the network's grey shading; the picture keeps its colour (tools/albedo_study.py)."""
    L = lin(img)
    return finish(L / net_shading(L, net_albedo, radius)[..., None], L, img, None, None, None)


def albedo_combined(img, net, glow=None, depth=None, sky=None, alpha=None, shadow_from_depth=0.5, radius=0):
    """How much light: the network's own shading (its albedo head removes shadows well where it was trained).
    What colour of light: the fitted light model (key against ambient, glow spill), so a coloured key light or a lamp's
    tint comes out of the albedo while the picture's overall palette stays. -> (albedo sRGB, info)."""
    L = lin(img)
    H, W = L.shape[:2]
    g = np.zeros((H, W), np.float32) if glow is None else np.clip(glow, 0, 1)
    core = g > 0.5
    if net.get("light") is None:                                    # a network without the light head
        net = dict(net, light=np.array([-0.5, 0.5, 0.7], np.float32))
    T, lit = terms(net, L * g[..., None] if core.any() else None, depth, shadow_from_depth if depth is not None else 0.0)
    valid = ~ndi.binary_dilation(core, iterations=3)
    if sky is not None:
        valid &= sky < 0.5
    if alpha is not None:
        valid &= alpha > 0.5
    names, C = fit(L, T, valid)
    Sl = sum(C[None, None, :, i] * (T[k] if T[k].ndim == 3 else T[k][..., None]) for i, k in enumerate(names))
    m = np.array([np.median(Sl[..., c][valid]) for c in range(3)], np.float32)
    Sl = Sl / (m[None, None] + 1e-6) * m.mean()                      # keep the palette: equal mean per channel
    tint = Sl / ((Sl @ LUM)[..., None] + 1e-4)
    tint = np.clip(tint, 0.25, 4.0)
    S = net_shading(L, net["albedo"], radius)[..., None] * tint
    Sm = np.median((S @ LUM)[valid]) if valid.any() else float(S.mean())
    S = np.maximum(S, 0.05 * Sm)
    return finish(L / S, L, img, core, valid, sky), dict(shading=S, tint=tint, coefs={k: C[:, i].tolist() for i, k in enumerate(names)})
