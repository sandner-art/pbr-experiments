"""
Painted-art looks for the synthetic renders, with the ground truth kept: the networks learned metal and roughness
from physically lit images, while painters show them by convention. stylize() rebuilds a picture from its shading
components with a random mix of those conventions:

  toon         the diffuse light in 2-5 bands (soft or hard band edges)
  highlights   specular highlights as hard-edged painted shapes, streaked along a direction on metals
  chrome       metals reflect a painted "horizon": sky gradient above, a dark horizon band, ground colour below,
               tinted by the metal's colour and softened by roughness (how chrome and gold are usually painted)
  rim          a rim light on the side away from the key light
  catchlights  bright lines on convex edges (painted bevel highlights), on metal and paint alike
  outlines     ink lines at depth / normal breaks
  flat paint   base colour smoothed (edge-preserving) and posterized: the albedo target becomes this painted colour
  painterly    Kuwahara brush filter, brush-stroke texture, posterization, colour grading, glow bloom

Every picture gets a random subset. The labels (metal, roughness, normals, AO) do not change; only the albedo target
follows the flat-paint step. Used by synth.render (data_gen.py / pbr_materials.py --style) and by scenes_to_shards.py
(Blender renders).
"""
import numpy as np
from scipy import ndimage as ndi

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def srgb_to_lin(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a + 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def lum(x):
    return x @ LUMA


def aces(x):
    return np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def hsv(h, s, v):
    import colorsys
    return np.array(colorsys.hsv_to_rgb(h % 1.0, float(np.clip(s, 0, 1)), float(np.clip(v, 0, 1))), np.float32)


# ------------------------------------------------------------------ building blocks
def toon(light, levels, soft, rng):
    """Light (H,W,3, linear) with its brightness quantized into `levels` bands; colour kept."""
    light = ndi.gaussian_filter(light, (rng.uniform(0.5, 2.5),) * 2 + (0,))   # bands follow the broad forms, not the grain
    s = lum(light)
    ref = np.percentile(s, 97) + 1e-6
    x = np.clip(s / ref, 0, 1.5) * levels
    k = np.floor(x)
    f = x - k
    q = (k + smoothstep(0.5 - soft, 0.5 + soft, f)) / levels
    q = np.maximum(q, rng.uniform(0.0, 0.15))                       # painters rarely go fully black in shadow
    return light * (q * ref / (s + 1e-6))[..., None]


def hard_highlights(spec, metal, rng):
    """Specular (H,W,3) -> hard-edged shapes of the same colour; on metals optionally streaked along one direction."""
    s = lum(spec)
    top = np.percentile(s, 99.5) + 1e-6
    t = rng.uniform(0.15, 0.5)
    w = rng.uniform(0.01, 0.08)
    m = smoothstep(t - w, t + w, s / top)
    if rng.random() < 0.6:                                          # streaks: a long thin blur, then re-thresholded
        ang = rng.uniform(0, np.pi)
        length = rng.uniform(2, 8)
        sy, sx = abs(np.sin(ang)) * length + 0.6, abs(np.cos(ang)) * length + 0.6
        st = ndi.gaussian_filter(m, (sy, sx))
        st = smoothstep(0.15, 0.45, st / (st.max() + 1e-6))
        m = np.maximum(m, st * (metal > 0.5))
    colour = spec / (s[..., None] + 1e-6)                           # the highlight's hue (metal-tinted on metal)
    colour = colour / (colour.max(-1, keepdims=True) + 1e-6)
    return m[..., None] * colour * top * rng.uniform(0.6, 1.4)


def view_vectors(H, W, persp):
    """Unit vectors from each pixel toward the eye (view space, z toward the viewer): a pinhole camera with
    tan(half field of view) = persp on the longer side; persp 0 = orthographic."""
    if persp <= 0:
        v = np.zeros((H, W, 3), np.float32); v[..., 2] = 1
        return v
    s = persp / max(H, W) * 2
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v = np.stack([-(xx - W / 2 + 0.5) * s, (yy - H / 2 + 0.5) * s, np.ones((H, W), np.float32)], -1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def chrome(normal, base, rough, rng, key_color, view=None):
    """Painted environment reflection for metals: sky above a dark horizon band, ground below, in reflection space.
    view: per-pixel vectors toward the eye (a flat panel then shows the gradient a perspective view gives it)."""
    if view is None:
        view = view_vectors(*normal.shape[:2], rng.uniform(0, 0.6) if rng.random() < 0.6 else 0.0)
    ndv = (normal * view).sum(-1, keepdims=True)
    R = 2 * ndv * normal - view
    ang = rng.normal(0, 0.25)
    up = np.array([np.sin(ang), np.cos(ang), rng.uniform(-0.3, 0.3)], np.float32)
    up /= np.linalg.norm(up)
    t = R @ up
    h0 = rng.uniform(-0.25, 0.15)                                   # where the horizon sits
    soft = (0.02 + 0.35 * np.clip(rough, 0, 1) ** 1.5)
    warm = rng.random() < 0.5
    sky_top = hsv(rng.uniform(0.52, 0.66), rng.uniform(0.1, 0.6), rng.uniform(0.5, 1.0))
    sky_low = hsv(rng.uniform(0.0, 1.0), rng.uniform(0.0, 0.3), rng.uniform(0.8, 1.0))
    ground = hsv(rng.uniform(0.04, 0.12) if warm else rng.uniform(0.5, 0.7), rng.uniform(0.2, 0.7), rng.uniform(0.15, 0.55))
    band = rng.uniform(0.0, 0.12)
    above = smoothstep(h0 - soft, h0 + soft, t)[..., None]
    g = np.clip((t - h0) / (1 - h0), 0, 1)[..., None]
    sky = sky_low + (sky_top - sky_low) * g ** 0.7
    below = ground * (0.5 + 0.5 * np.clip(-t[..., None] - h0, 0, 1))
    env = below + (sky - below) * above
    bw = rng.uniform(0.03, 0.12) + soft
    dark = np.exp(-((t - (h0 - bw * 0.6)) / bw) ** 2)[..., None]   # the dark line just under the horizon
    env = env * (1 - (1 - band) * dark * rng.uniform(0.6, 1.0))
    env = env * (0.6 + 0.4 * key_color / (key_color.max() + 1e-6))
    return env * base * rng.uniform(0.8, 2.0)


def rim(normal, key_dir, colour, rng):
    """A rim light from behind the subject, on the side away from the key light."""
    d2 = -np.array([key_dir[0], key_dir[1]], np.float32)
    d2 = d2 / (np.linalg.norm(d2) + 1e-6) if np.linalg.norm(d2) > 1e-3 else np.array([1, 0], np.float32)
    side = np.clip(normal[..., 0] * d2[0] + normal[..., 1] * d2[1], 0, 1)
    edge = (1 - np.clip(normal[..., 2], 0, 1)) ** rng.uniform(1.5, 4)
    return (side * edge * rng.uniform(0.6, 2.0))[..., None] * colour


def convex_edges(normal, depth=None):
    """Positive on convex edges: divergence of the normal's xy (image y up), plus silhouette steps when depth is given."""
    dnx = np.gradient(normal[..., 0], axis=1)
    dny = -np.gradient(normal[..., 1], axis=0)
    div = dnx + dny
    return np.clip(div, 0, None)


def outlines(normal, depth, mask, width, rng):
    """Ink where depth jumps, normals break or the subject's silhouette is."""
    e = np.zeros(normal.shape[:2], np.float32)
    if depth is not None:
        gy, gx = np.gradient(depth)
        g = np.hypot(gx, gy)
        e = np.maximum(e, smoothstep(np.percentile(g, 90) * 1.5, np.percentile(g, 99) * 1.5 + 1e-6, g))
    gn = sum(np.hypot(*np.gradient(normal[..., c])) for c in range(3))
    gn = ndi.gaussian_filter(gn, 0.7)
    e = np.maximum(e, smoothstep(np.percentile(gn, rng.uniform(93, 97)), np.percentile(gn, 99.5) + 1e-6, gn))
    if mask is not None:
        m = mask.astype(np.float32)
        e = np.maximum(e, np.hypot(*np.gradient(m)) > 0.1)
    if width > 1:
        e = ndi.grey_dilation(e, size=(width, width))
    return np.clip(ndi.gaussian_filter(e, 0.5), 0, 1)


def kuwahara(img, r):
    """Kuwahara filter (4 overlapping quadrants of (r+1)^2 px, the least varied one wins): flat strokes, crisp edges."""
    if r < 1:
        return img
    chans = img[..., None] if img.ndim == 2 else img
    H, W = chans.shape[:2]
    h = r // 2 + 1
    P = np.pad(chans, ((h, h), (h, h), (0, 0)), mode="reflect")
    L = lum(P) if P.shape[-1] == 3 else P[..., 0]
    box = lambda a: ndi.uniform_filter(a, size=r + 1, mode="reflect")
    means = np.stack([box(P[..., k]) for k in range(P.shape[-1])], -1)
    mL = box(L)
    var = box(L * L) - mL * mL
    best_v = np.full((H, W), np.inf, np.float32)
    out = np.zeros((H, W, chans.shape[-1]), np.float32)
    for dy in (-h, h):
        for dx in (-h, h):
            v = var[h + dy:h + dy + H, h + dx:h + dx + W]
            pick = v < best_v
            best_v = np.where(pick, v, best_v)
            out = np.where(pick[..., None], means[h + dy:h + dy + H, h + dx:h + dx + W], out)
    return out[..., 0] if img.ndim == 2 else out


def brush_texture(shape, rng):
    """Oriented low-contrast noise: brush strokes."""
    n = rng.normal(size=shape).astype(np.float32)
    ang = rng.uniform(0, np.pi)
    sy, sx = abs(np.sin(ang)) * 4 + 0.7, abs(np.cos(ang)) * 4 + 0.7
    n = ndi.gaussian_filter(n, (sy, sx))
    return n / (n.std() + 1e-6)


def grade(img, rng):
    """Saturation and split toning (cool shadows / warm highlights or the reverse), in sRGB."""
    L = lum(img)[..., None]
    img = L + (img - L) * rng.uniform(0.8, 1.6)
    c1 = hsv(rng.uniform(0.5, 0.75), rng.uniform(0.2, 0.6), 1.0)
    c2 = hsv(rng.uniform(0.0, 0.15), rng.uniform(0.2, 0.6), 1.0)
    if rng.random() < 0.3:
        c1, c2 = c2, c1
    a = rng.uniform(0.05, 0.25)
    tone = c1 * (1 - L) + c2 * L
    return np.clip(img * (1 - a) + img * tone * a * 1.6, 0, 1)


# ------------------------------------------------------------------ the recipe
def stylize(c, rng, p=None):
    """c: shading components (linear light unless said otherwise):
         diffuse_color (H,W,3)  the diffuse reflectance (metals: dark)       diffuse_light (H,W,3)  irradiance incl. shadows
         spec (H,W,3)           direct specular radiance                     env (H,W,3) or None    reflection radiance
         emission (H,W,3)       albedo (H,W,3) base colour (linear)          normal (H,W,3) OpenGL, view space
         metal, rough, ao (H,W) depth (H,W) or None (larger = farther)       mask (H,W) foreground or None
         key_color (3,), key_dir (3,) toward the key light, view space       background (H,W,3) sRGB or None (kept as painted)
       Returns dict(image=sRGB, albedo=sRGB target, recipe=list of the steps used)."""
    p = p or {}
    used = []
    dc, dl, spec = c["diffuse_color"], c["diffuse_light"], c["spec"]
    env = c.get("env")
    env = np.zeros_like(spec) if env is None else env
    n, metal, rough = c["normal"], c["metal"], c["rough"]
    base = c["albedo"]
    kc = np.asarray(c.get("key_color", np.ones(3)), np.float32)
    kd = np.asarray(c.get("key_dir", np.array([0.3, 0.5, 0.8])), np.float32)
    H, W = n.shape[:2]
    albedo_t = lin_to_srgb(base)

    # flat paint: the base colour itself is painted (smoothed, posterized); it is the albedo target then
    if rng.random() < p.get("flat", 0.5):
        r = int(rng.integers(1, 4))
        a = kuwahara(albedo_t, r)
        if rng.random() < 0.4:
            lv = int(rng.integers(6, 16))
            a = np.round(a * lv) / lv
        albedo_t = np.clip(a, 0, 1).astype(np.float32)
        new = srgb_to_lin(albedo_t)
        dc = np.clip(dc * new / np.maximum(base, 1e-3), 0, 1)          # keep the diffuse / base ratio (metals stay dark)
        base = new
        used.append(f"flat{r}")

    light = dl
    if rng.random() < p.get("toon", 0.65):
        light = toon(dl, int(rng.integers(2, 6)), rng.uniform(0.01, 0.2), rng)
        used.append("toon")
    diffuse = dc * light

    sp = spec
    if rng.random() < p.get("highlights", 0.6):
        sp = hard_highlights(spec, metal, rng)
        used.append("highlights")

    refl = env
    if rng.random() < p.get("chrome", 0.6) and (metal > 0.5).any():
        ch = chrome(n, base, rough, rng, kc, c.get("view"))
        refl = np.where(metal[..., None] > 0.5, ch * c.get("ao", np.ones((H, W)))[..., None], env * rng.uniform(0.3, 1.0))
        used.append("chrome")

    lin = diffuse + sp + refl + c["emission"]

    if rng.random() < p.get("rim", 0.35):
        rc = hsv(rng.uniform(0, 1), rng.uniform(0.0, 0.6), 1.0) * rng.uniform(0.3, 1.5)
        f0 = np.where(metal[..., None] > 0.5, base, 0.6 + 0.4 * base)
        lin = lin + rim(n, kd, rc, rng) * f0
        used.append("rim")
    if rng.random() < p.get("catchlights", 0.35):
        e = convex_edges(n, c.get("depth"))
        e = smoothstep(np.percentile(e, 90), np.percentile(e, 99.5) + 1e-6, e)
        tint = np.where(metal[..., None] > 0.5, base, 1.0)
        lin = lin + (e * rng.uniform(0.2, 1.0))[..., None] * kc / (kc.max() + 1e-6) * tint
        used.append("catchlights")

    expo = rng.uniform(0.7, 1.6)
    img = lin_to_srgb(aces(lin * expo))

    if c.get("emission") is not None and rng.random() < p.get("bloom", 0.5) and c["emission"].max() > 0:
        img = np.clip(img + lin_to_srgb(aces(ndi.gaussian_filter(c["emission"], (rng.uniform(2, 8),) * 2 + (0,)) * expo)) * 0.6, 0, 1)
        used.append("bloom")
    if rng.random() < p.get("outlines", 0.35):
        w = int(rng.integers(1, 3))
        o = outlines(n, c.get("depth"), c.get("mask"), w, rng)
        ink = hsv(rng.uniform(0, 1), rng.uniform(0, 0.4), rng.uniform(0.0, 0.12))
        img = img * (1 - o[..., None]) + ink * o[..., None]
        used.append("outlines")
    if c.get("background") is not None and c.get("mask") is not None:
        m = np.clip(c["mask"], 0, 1)[..., None]
        img = img * m + c["background"] * (1 - m)
    if rng.random() < p.get("painterly", 0.3):
        r = int(rng.integers(2, 4))
        img = kuwahara(img, r)
        albedo_t = kuwahara(albedo_t, r)
        used.append(f"kuwahara{r}")
    if rng.random() < p.get("brush", 0.3):
        img = np.clip(img * (1 + brush_texture((H, W), rng)[..., None] * rng.uniform(0.02, 0.06)), 0, 1)
        used.append("brush")
    if rng.random() < p.get("grade", 0.6):
        img = grade(img, rng)
        used.append("grade")
    if rng.random() < p.get("posterize", 0.2):
        lv = int(rng.integers(8, 20))
        img = np.round(img * lv) / lv
        used.append(f"posterize{lv}")
    return dict(image=np.clip(img, 0, 1).astype(np.float32), albedo=np.clip(albedo_t, 0, 1).astype(np.float32), recipe=used)
