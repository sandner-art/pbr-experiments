"""
Painted lights, things that look like lights but are not, and painted ink lines, added to training pictures with
exact labels. A research option: does the network learn painted glows, and learn to ignore ink lines instead of
reading them as grooves? (study.py arms glowpaint, lines, paint; train.py --paint-glow / --paint-lines.)

Lights (labelled glow, not metal, roughness unknown; bloom and light spill on the surroundings are not glow):
  lightning   branching bolts, thin white-hot core, coloured bloom
  neon        tubes: rounded rectangles, circles, zigzags, arcs, and outlines along the object's own parts
  dots        eyes, LEDs, rows of indicator lights (bright centre)
  symbols     crosses, triangles, rings, arrows, stars, bars, letters; filled or outlined
  screens     a dim glowing panel with bright text lines (the whole panel glows)
  cores       energy rings and balls with a radial gradient
  fire        flames and embers (yellow-white core, orange-red edge)
  sparks      scattered small dots and streaks
  beams       straight lasers
Look-alikes (labelled not glow, not metal, roughness unknown; the colour becomes the albedo):
  the same shapes painted and lit by the scene, no bloom; hazard stripes; lamps and screens that are off (dark glass
  with a highlight); small white painted highlights.
Ink lines (normals keep the true shape; metal and roughness unknown under the line; the ink becomes the albedo):
  thick on silhouettes and part seams, thin on interior creases, varying along the stroke, heavier on the shadow
  side, sometimes broken; black, a dark tint of the local colour or a coloured ink; sometimes hatching in shadows.

    python paint_fx.py --src "G:\\pbr_data\\proc_style_test\\shard_*" "G:\\pbr_data\\mat_style_test\\shard_*" --out G:\\pbr_data\\paint_glow_test --glow 1 --n 200 --seed 7
    python paint_fx.py --src ... --out G:\\pbr_data\\paint_lines_test --lines 1 --keep-clean --n 200 --seed 8
    python paint_fx.py --src ... --preview paint_examples.jpg --glow 0.7 --lines 0.5 --n 12

--keep-clean also stores the picture without the added effects (render_clean.npy) and the ink coverage (ink.npy):
evaluate_materials.py then measures how much the lines change the predicted normals and metal.
"""
import argparse, glob, json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
SS = 4                                               # supersampling for antialiased shapes
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


# ------------------------------------------------------------------ helpers
def to_lin(x):
    x = np.clip(np.asarray(x, np.float32), 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(x):
    x = np.clip(np.asarray(x, np.float32), 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, np.float32) - a) / (b - a + 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def hsv(h, s, v):
    import colorsys
    return np.array(colorsys.hsv_to_rgb(h % 1.0, s, v), np.float32)


def noise(R, sigma, rng):
    n = ndi.gaussian_filter(rng.standard_normal((R, R)).astype(np.float32), sigma, mode="wrap")
    return n / (n.std() + 1e-6)


def light_colour(rng):
    """Vivid light colours: red, orange, yellow, green, cyan, blue, violet, magenta, or near white."""
    if rng.random() < 0.15:
        return hsv(rng.uniform(0, 1), rng.uniform(0, 0.2), 1.0)
    h = rng.choice([0.0, 0.07, 0.13, 0.33, 0.5, 0.58, 0.66, 0.78, 0.88]) + rng.uniform(-0.03, 0.03)
    return hsv(h, rng.uniform(0.65, 1.0), 1.0)


class Canvas:
    """A supersampled greyscale canvas; .cov() is the antialiased coverage at R x R."""

    def __init__(self, R):
        self.R = R
        self.im = Image.new("L", (R * SS, R * SS), 0)
        self.d = ImageDraw.Draw(self.im)

    def P(self, pts):
        return [(float(x) * SS, float(y) * SS) for x, y in pts]

    def cov(self):
        return np.asarray(self.im.resize((self.R, self.R), Image.BOX), np.float32) / 255


def font(px):
    try:
        return ImageFont.load_default(size=max(6, int(px)))
    except TypeError:                                 # Pillow < 10.1: a fixed bitmap font
        return ImageFont.load_default()


# ------------------------------------------------------------------ shapes (coverage at R x R, profile 0..1)
def bolt(c, p0, p1, rng, w, depth, branch=0.35):
    pts = [np.array(p0, np.float32), np.array(p1, np.float32)]
    disp = np.linalg.norm(pts[1] - pts[0]) * 0.22
    for _ in range(depth):
        out = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            m = (a + b) / 2
            d = b - a
            nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
            out += [m + nrm * rng.normal(0, disp), b]
        pts, disp = out, disp * 0.55
    c.d.line(c.P(pts), fill=255, width=max(1, int(w * SS)), joint="curve")
    if depth > 3:
        for k in rng.choice(len(pts), size=int(rng.integers(0, 4)), replace=False) if rng.random() < branch else []:
            a = pts[k]
            ang = rng.uniform(0, 2 * np.pi)
            L = np.linalg.norm(np.array(p1) - np.array(p0)) * rng.uniform(0.15, 0.4)
            bolt(c, a, a + L * np.array([np.cos(ang), np.sin(ang)]), rng, w * 0.7, depth - 2, branch * 0.5)


def shape(kind, R, rng, part=None):
    """-> (coverage, profile, additive). profile scales the emission inside the shape (bright centres)."""
    c = Canvas(R)
    prof = None
    add = kind in ("lightning", "fire", "sparks", "beams", "cores")
    cx, cy = rng.uniform(0.1, 0.9, 2) * R
    if kind == "lightning":
        for _ in range(int(rng.integers(1, 4))):
            p0 = rng.uniform(0, 1, 2) * R
            ang, L = rng.uniform(0, 2 * np.pi), rng.uniform(0.3, 0.9) * R
            bolt(c, p0, p0 + L * np.array([np.cos(ang), np.sin(ang)]), rng, rng.uniform(0.7, 2.0), int(rng.integers(5, 8)))
    elif kind == "neon":
        w = int(rng.uniform(1.0, 3.5) * SS)
        t = rng.integers(0, 5) if part is None else rng.integers(0, 6)
        s = rng.uniform(0.08, 0.35) * R
        if t == 0:
            c.d.rounded_rectangle(c.P([(cx - s, cy - s * rng.uniform(0.3, 1)), (cx + s, cy + s * rng.uniform(0.3, 1))]), radius=s * SS * 0.3, outline=255, width=w)
        elif t == 1:
            c.d.ellipse(c.P([(cx - s, cy - s), (cx + s, cy + s)]), outline=255, width=w)
        elif t == 2:
            xs = np.linspace(cx - s, cx + s, int(rng.integers(3, 8)))
            c.d.line(c.P([(x, cy + (s * 0.3 if k % 2 else -s * 0.3)) for k, x in enumerate(xs)]), fill=255, width=w, joint="curve")
        elif t == 3:
            a0 = rng.uniform(0, 360)
            c.d.arc(c.P([(cx - s, cy - s), (cx + s, cy + s)]), a0, a0 + rng.uniform(90, 300), fill=255, width=w)
        elif t == 4:
            pts = [(cx + rng.uniform(-s, s), cy + rng.uniform(-s, s)) for _ in range(int(rng.integers(2, 5)))]
            c.d.line(c.P(pts), fill=255, width=w, joint="curve")
        else:                                         # along the object's own part outlines (a glowing trim)
            from data import part_edges_gt
            ids = np.unique(part)
            ids = ids[ids > 0] if (ids > 0).any() else ids
            pid = rng.choice(ids)
            e = part_edges_gt((part == pid).astype(np.int32))
            from skimage.morphology import skeletonize
            e = skeletonize(e > 0)
            e = ndi.binary_dilation(e, iterations=max(0, int(w / SS / 2)))
            if 0.002 < e.mean() < 0.12:                   # noisy part ids would outline everything: then a plain tube
                return ndi.gaussian_filter(e.astype(np.float32), 0.5), None, False
            c.d.rounded_rectangle(c.P([(cx - s, cy - s * 0.6), (cx + s, cy + s * 0.6)]), radius=s * SS * 0.3, outline=255, width=w)
    elif kind == "dots":
        r = rng.uniform(1.2, 6.0)
        t = rng.integers(0, 3)
        if t == 0:                                    # a pair of eyes
            gap = r * rng.uniform(2.5, 5)
            pts = [(cx - gap / 2, cy), (cx + gap / 2, cy + rng.uniform(-0.5, 0.5) * r)]
        elif t == 1:                                  # a row of indicators
            n = int(rng.integers(3, 9))
            ang = rng.uniform(0, np.pi)
            pts = [(cx + k * r * 3 * np.cos(ang), cy + k * r * 3 * np.sin(ang)) for k in range(n)]
        else:
            pts = [(cx, cy)]
        ry = r * rng.uniform(0.5, 1.0)
        for x, y in pts:
            c.d.ellipse(c.P([(x - r, y - ry), (x + r, y + ry)]), fill=255)
        prof = "radial"
    elif kind == "symbols":
        s = rng.uniform(0.04, 0.2) * R
        t = rng.integers(0, 8)
        filled = rng.random() < 0.6
        w = int(rng.uniform(1.5, 4) * SS)
        kw = dict(fill=255) if filled else dict(outline=255, width=w)
        if t == 0:                                    # cross
            a = s * rng.uniform(0.25, 0.4)
            for box in ([(cx - a, cy - s), (cx + a, cy + s)], [(cx - s, cy - a), (cx + s, cy + a)]):
                c.d.rectangle(c.P(box), fill=255)
        elif t == 1:
            c.d.polygon(c.P([(cx, cy - s), (cx + s, cy + s * 0.8), (cx - s, cy + s * 0.8)]), **kw)
        elif t == 2:
            c.d.ellipse(c.P([(cx - s, cy - s), (cx + s, cy + s)]), outline=255, width=w)
        elif t == 3:                                  # arrow
            c.d.polygon(c.P([(cx - s, cy - s * 0.25), (cx + s * 0.2, cy - s * 0.25), (cx + s * 0.2, cy - s * 0.6), (cx + s, cy),
                             (cx + s * 0.2, cy + s * 0.6), (cx + s * 0.2, cy + s * 0.25), (cx - s, cy + s * 0.25)]), **kw)
        elif t == 4:                                  # star
            k = int(rng.integers(4, 7))
            pts = [(cx + (s if j % 2 == 0 else s * 0.45) * np.cos(np.pi * j / k), cy + (s if j % 2 == 0 else s * 0.45) * np.sin(np.pi * j / k)) for j in range(2 * k)]
            c.d.polygon(c.P(pts), **kw)
        elif t == 5:                                  # hexagon
            c.d.regular_polygon((cx * SS, cy * SS, s * SS), 6, rotation=rng.uniform(0, 60), **kw)
        elif t == 6:                                  # bars (energy meter)
            n = int(rng.integers(2, 6))
            for k in range(n):
                c.d.rectangle(c.P([(cx - s, cy - s + k * 2 * s / n), (cx + s, cy - s + (k + 0.6) * 2 * s / n)]), fill=255)
        else:                                         # letters
            txt = "".join(rng.choice(list("ABEFHKLMNOPRSTUXZ0123456789"), int(rng.integers(2, 6))))
            c.d.text((cx * SS - s * SS, cy * SS - s * SS * 0.5), txt, fill=255, font=font(s * SS * 0.9))
    elif kind == "screens":
        w, h = rng.uniform(0.08, 0.35, 2) * R
        c.d.rectangle(c.P([(cx - w, cy - h), (cx + w, cy + h)]), fill=int(rng.uniform(70, 140)))
        for k in range(int(rng.integers(2, 7))):              # bright text lines and graphs
            y = cy - h + (k + 0.6) * 2 * h / 7
            x1 = cx - w * 0.85 + rng.uniform(0.2, 1.6) * w
            if y < cy + h - 1:
                c.d.line(c.P([(cx - w * 0.85, y), (min(x1, cx + w * 0.9), y)]), fill=255, width=max(SS, int(h / 9 * SS)))
        prof = "screen"
    elif kind == "cores":
        r = rng.uniform(0.03, 0.15) * R
        if rng.random() < 0.5:
            c.d.ellipse(c.P([(cx - r, cy - r), (cx + r, cy + r)]), outline=255, width=int(max(1.5, r * rng.uniform(0.15, 0.4)) * SS))
        else:
            c.d.ellipse(c.P([(cx - r, cy - r), (cx + r, cy + r)]), fill=255)
        prof = "radial"
    elif kind == "fire":
        yy, xx = np.mgrid[0:R, 0:R].astype(np.float32)
        s = rng.uniform(0.05, 0.2) * R
        up = (cy - yy) / (s * 2.5)
        d = np.hypot((xx - cx) / s, np.clip(-up, 0, None) * 2.5 + np.clip(up, 0, None) * 0.6)
        f = 1 - d + 0.45 * noise(R, rng.uniform(1.5, 4), rng)
        cov = smoothstep(0.0, 0.25, f)
        return cov.astype(np.float32), np.clip(f, 0, 1).astype(np.float32), True
    elif kind == "sparks":
        for _ in range(int(rng.integers(5, 40))):
            x, y = rng.uniform(0, 1, 2) * R
            L, ang = rng.uniform(0, 6), rng.uniform(0, 2 * np.pi)
            c.d.line(c.P([(x, y), (x + L * np.cos(ang), y + L * np.sin(ang))]), fill=255, width=int(rng.uniform(0.8, 1.8) * SS))
    elif kind == "beams":
        for _ in range(int(rng.integers(1, 3))):
            p0 = rng.uniform(0, 1, 2) * R
            ang = rng.uniform(0, 2 * np.pi)
            c.d.line(c.P([tuple(p0), tuple(p0 + 2 * R * np.array([np.cos(ang), np.sin(ang)]))]), fill=255, width=int(rng.uniform(1, 3.5) * SS))
    cov = c.cov()
    if prof == "radial":
        prof = np.clip(ndi.gaussian_filter(cov, 1.5) * 1.2, 0, 1) ** 1.5 * 0.7 + 0.3
    elif prof == "screen":
        prof = cov.copy()
        cov = (cov > 0.02).astype(np.float32) * smoothstep(0.0, 0.25, ndi.gaussian_filter((cov > 0.02).astype(np.float32), 0.6))
    return cov.astype(np.float32), prof, add


GLOW_KINDS = ["lightning", "neon", "dots", "symbols", "screens", "cores", "fire", "sparks", "beams"]
GLOW_WEIGHTS = [0.14, 0.16, 0.16, 0.14, 0.1, 0.1, 0.08, 0.06, 0.06]
LOOK_KINDS = ["neon", "dots", "symbols", "screens_off", "stripes", "highlights"]


# ------------------------------------------------------------------ painted lights and look-alikes
def shading(L, alb_lin):
    """The scene's light on each pixel, as the picture / albedo luminance ratio (for paint that sits in the scene)."""
    s = (L @ LUMA) / np.maximum(alb_lin @ LUMA, 0.03)
    return np.clip(ndi.gaussian_filter(s, 1.0), 0, 2.5)


def add_glows(L, alb, rng, part=None, n=(1, 4)):
    """Paint lights into a linear picture. -> (L, emissive, core, region, albedo, decal)"""
    R = L.shape[0]
    emis = np.zeros((R, R), np.float32)
    region = np.zeros((R, R), bool)
    core = np.zeros((R, R), np.float32)
    decal = np.zeros((R, R), np.float32)
    alb = alb.copy()
    alb_lin = to_lin(alb)
    bloom_src = np.zeros_like(L)
    for _ in range(int(rng.integers(n[0], n[1] + 1))):
        kind = rng.choice(GLOW_KINDS, p=np.array(GLOW_WEIGHTS) / sum(GLOW_WEIGHTS))
        cov, prof, additive = shape(kind, R, rng, part if (part is not None and (np.unique(part).size > 1)) else None)
        if cov.max() < 0.3 or cov.mean() > 0.3:         # nothing drawn, or a light that would cover the picture
            continue
        col = light_colour(rng)
        I = rng.uniform(1.2, 4.0)
        p = np.ones_like(cov) if prof is None else prof
        E = col[None, None] * (I * p)[..., None]
        if rng.random() < 0.65:                       # white-hot: the middle of the light, deepest inside the shape
            dcore = ndi.distance_transform_edt(cov > 0.5)
            mid = smoothstep(0.0, max(1.2, 0.4 * float(dcore.max())), dcore)
            hot = mid * smoothstep(0.55, 1.0, p) * smoothstep(1.4, 3.5, I) * rng.uniform(0.3, 0.9)
            E = E * (1 - hot[..., None]) + I * hot[..., None]
        if kind == "fire":
            fc = np.stack([np.ones_like(p), 0.25 + 0.7 * p, 0.05 + 0.6 * p ** 3], -1)
            E = fc * (I * (0.4 + 0.6 * p))[..., None]
        if additive:
            L = L + E * cov[..., None]
        else:
            L = L * (1 - cov[..., None]) + E * cov[..., None]
            a_col = col * rng.uniform(0.25, 0.6)          # the emitter's own surface colour, darker
            alb = alb * (1 - cov[..., None]) + to_srgb(to_lin(a_col))[None, None] * cov[..., None]
            decal = np.maximum(decal, cov)
        bloom_src += E * cov[..., None]
        lab = cov > 0.35 if kind != "fire" else (cov * p) > 0.3
        if kind == "screens":
            lab = cov > 0.5
        emis = np.maximum(emis, lab.astype(np.float32))
        core = np.maximum(core, cov)
        region |= ndi.binary_dilation(cov > 0.05, iterations=6)
    if bloom_src.max() > 0 and rng.random() < 0.92:
        k = rng.uniform(0.3, 1.2)
        for sig, w in ((rng.uniform(1, 3), rng.uniform(0.3, 0.8)), (rng.uniform(4, 12), rng.uniform(0.15, 0.5)), (rng.uniform(15, 40), rng.uniform(0, 0.25))):
            L = L + k * w * np.stack([ndi.gaussian_filter(bloom_src[..., c], sig) for c in range(3)], -1)
    if bloom_src.max() > 0 and rng.random() < 0.6:                      # the light falling on nearby surfaces
        spill = np.stack([ndi.gaussian_filter(bloom_src[..., c], rng.uniform(8, 30)) for c in range(3)], -1)
        L = L + alb_lin * spill * rng.uniform(0.3, 1.5)
    return L, emis, core, region, alb, decal


def add_lookalikes(L, alb, rng, part=None, n=(1, 3)):
    """Things that look like lights but are paint, unlit lamps or highlights. -> (L, cov, region, albedo, decal)"""
    R = L.shape[0]
    alb_lin = to_lin(alb)
    S = shading(L, alb_lin)
    alb = alb.copy()
    covall = np.zeros((R, R), np.float32)
    region = np.zeros((R, R), bool)
    for _ in range(int(rng.integers(n[0], n[1] + 1))):
        kind = rng.choice(LOOK_KINDS)
        if kind == "stripes":
            c = Canvas(R)
            cx, cy = rng.uniform(0.1, 0.9, 2) * R
            w, h = rng.uniform(0.08, 0.4) * R, rng.uniform(0.03, 0.12) * R
            c.d.rectangle(c.P([(cx - w, cy - h), (cx + w, cy + h)]), fill=255)
            cov = c.cov()
            yy, xx = np.mgrid[0:R, 0:R]
            per = rng.uniform(5, 14)
            band = (((xx + yy) / per) % 1.0) < 0.5
            pair = [np.array([1.0, 0.82, 0.05]), np.array([0.05, 0.05, 0.05])] if rng.random() < 0.7 else \
                   [np.array([0.9, 0.1, 0.08]), np.array([0.95, 0.95, 0.95])]
            paint = np.where(band[..., None], pair[0], pair[1]).astype(np.float32)
        elif kind == "highlights":
            c = Canvas(R)
            for _ in range(int(rng.integers(1, 6))):
                x, y = rng.uniform(0.05, 0.95, 2) * R
                L_, ang = rng.uniform(2, 14), rng.uniform(0, np.pi)
                c.d.line(c.P([(x, y), (x + L_ * np.cos(ang), y + L_ * np.sin(ang))]), fill=255, width=int(rng.uniform(1, 2.5) * SS))
            cov = c.cov()
            hl = np.ones(3, np.float32) * rng.uniform(0.85, 1.0)
            L = L * (1 - cov[..., None]) + to_lin(hl)[None, None] * cov[..., None] * rng.uniform(1.0, 1.6)
            covall = np.maximum(covall, cov)
            region |= ndi.binary_dilation(cov > 0.05, iterations=3)
            continue                                   # a highlight is light on the surface: the albedo stays
        elif kind == "screens_off":
            cov, prof, _ = shape("screens" if rng.random() < 0.5 else "dots", R, rng)
            glass = light_colour(rng) * rng.uniform(0.04, 0.15)
            paint = np.broadcast_to(glass, (R, R, 3)).astype(np.float32)
        else:
            cov, prof, _ = shape(kind, R, rng, part if (part is not None and np.unique(part).size > 1) else None)
            if cov.mean() > 0.3:
                continue
            col = light_colour(rng) if rng.random() < 0.75 else np.ones(3, np.float32) * rng.uniform(0.8, 0.97)
            paint = np.broadcast_to(col * rng.uniform(0.6, 0.95), (R, R, 3)).astype(np.float32)
        if cov.max() < 0.3:
            continue
        lit = to_lin(paint) * S[..., None]
        L = L * (1 - cov[..., None]) + lit * cov[..., None]
        alb = alb * (1 - cov[..., None]) + paint * cov[..., None]
        if kind == "screens_off" and rng.random() < 0.7:             # a reflection on the glass
            hl = Canvas(R)
            ys, xs = np.nonzero(cov > 0.5)
            if len(xs):
                k = rng.integers(len(xs))
                hl.d.ellipse(hl.P([(xs[k] - 1.5, ys[k] - 1), (xs[k] + 1.5, ys[k] + 1)]), fill=255)
                h = hl.cov() * cov
                L = L + h[..., None] * rng.uniform(0.6, 1.0)
        covall = np.maximum(covall, cov)
        region |= ndi.binary_dilation(cov > 0.05, iterations=3)
    return L, covall, region, alb, covall


def soft_clip(L):
    """Painted lights clip to white: a gentle shoulder above 0.8 (linear)."""
    over = np.clip(L - 0.8, 0, None)
    return np.where(L > 0.8, 0.8 + 0.2 * (1 - np.exp(-over / 0.2)), L)


# ------------------------------------------------------------------ ink lines
def long_strokes(sk, min_len):
    """Skeleton pixels in connected strokes of at least min_len pixels."""
    lab, n = ndi.label(sk, structure=np.ones((3, 3)))
    if n == 0:
        return sk
    size = np.bincount(lab.ravel())
    keep = size >= min_len
    keep[0] = False
    return keep[lab]


def ink_lines(render, alb, normal, height, part, light, rng):
    """Painted outlines with line weight. -> (render, albedo, ink coverage) (sRGB float in / out)."""
    from skimage.morphology import skeletonize
    from data import part_edges_gt
    R = render.shape[0]
    thick = np.zeros((R, R), bool)
    if part is not None and np.unique(part).size > 1:
        thick |= part_edges_gt(part) > 0
    if height is not None:
        hs = ndi.gaussian_filter(np.asarray(height, np.float32), 1.2)
        gy, gx = np.gradient(hs)
        g = np.hypot(gx, gy)
        thick |= g > max(2.0, float(np.percentile(g, 99)))               # steep walls: depth breaks
    ns = np.stack([ndi.gaussian_filter(normal[..., c], 1.0) for c in range(3)], -1)
    gn = sum(np.hypot(*np.gradient(ns[..., c])) for c in range(3))
    thin = gn > max(0.25, float(np.percentile(gn, rng.uniform(93, 97))))
    thin &= ~ndi.binary_dilation(thick, iterations=2)
    sk_t, sk_i = long_strokes(skeletonize(thick), 8), long_strokes(skeletonize(thin), 12)
    if (sk_t | sk_i).mean() > 0.04:                                     # a busy texture: keep the longest strokes
        sk_i = long_strokes(sk_i, 30)
        sk_t = long_strokes(sk_t, 20)
    if not sk_t.any() and not sk_i.any():
        return render, alb, np.zeros((R, R), np.float32)
    wt, wi = rng.uniform(1.5, 5.0), rng.uniform(0.8, 2.4)
    W = np.where(sk_t, wt, wi).astype(np.float32)
    W *= np.clip(1 + rng.uniform(0.2, 0.7) * noise(R, rng.uniform(5, 18), rng), 0.25, 2.0)
    if light is not None and rng.random() < 0.7:                        # heavier on the side away from the light
        ndl = (normal * light[None, None]).sum(-1)
        W *= 1 + rng.uniform(0.3, 1.0) * smoothstep(0.35, -0.2, ndl)
    W = np.clip(W, 0.6, 7.0)
    sk = sk_t | sk_i
    dist, (iy, ix) = ndi.distance_transform_edt(~sk, return_indices=True)
    a = np.clip(W[iy, ix] / 2 + 0.5 - dist, 0, 1)
    if rng.random() < 0.5:                                             # broken, tapered strokes
        a *= smoothstep(-0.9, -0.3, noise(R, rng.uniform(6, 20), rng))
    if rng.random() < 0.25 and light is not None:                      # hatching in the shadows
        ndl = (normal * light[None, None]).sum(-1)
        yy, xx = np.mgrid[0:R, 0:R].astype(np.float32)
        ang = rng.uniform(0, np.pi)
        per = rng.uniform(3, 6)
        u = (xx * np.cos(ang) + yy * np.sin(ang)) / per
        hatch = smoothstep(0.35, 0.15, np.abs(u - np.round(u))) * smoothstep(0.1, -0.3, ndl)
        a = np.maximum(a, hatch * rng.uniform(0.5, 0.9))
    t = rng.random()
    if t < 0.45:
        ink = np.broadcast_to(np.ones(3) * rng.uniform(0.0, 0.1), (R, R, 3))
    elif t < 0.85:
        ink = alb * rng.uniform(0.08, 0.3)
    else:
        ink = np.broadcast_to(hsv(rng.uniform(0, 1), rng.uniform(0.3, 0.8), rng.uniform(0.1, 0.3)), (R, R, 3))
    a = (a * rng.uniform(0.75, 1.0)).astype(np.float32)
    render = render * (1 - a[..., None]) + ink * a[..., None]
    alb = alb * (1 - a[..., None]) + ink * a[..., None]
    return render.astype(np.float32), alb.astype(np.float32), a


# ------------------------------------------------------------------ one raw sample (the training loader's format)
def paint_raw(r, item, rng, glow=0.0, lines=0.0, lookalikes=0.6, keep_clean=False, force=False):
    """r: raw arrays of one sample (data.Shards.raw(j, extra=True)); -> (new arrays, new meta item). Each effect is
    applied with its probability (force: always, for test sets). Adds lmask (bit 1 metal, 2 roughness, 4 glow known)."""
    from data import dec_normal, q8, LMASK_ALL
    do_glow = (force and glow > 0) or rng.random() < glow
    do_look = do_glow and rng.random() < lookalikes
    do_lines = (force and lines > 0) or rng.random() < lines
    if not (do_glow or do_lines):
        return r, item
    r = {k: np.array(v) for k, v in r.items()}
    item = dict(item)
    R = r["render"].shape[0]
    known = item.get("known")
    emi_known = known is None or "emissive" in known
    lm = np.array(r["lmask"]) if "lmask" in r else np.full((R, R), LMASK_ALL, np.uint8)
    if not emi_known:
        lm &= ~np.uint8(4)
    render = r["render"].astype(np.float32) / 255
    alb = r["albedo"].astype(np.float32) / 255
    emis = (r["emissive"].astype(np.float32) / 255) if r["emissive"].dtype == np.uint8 else r["emissive"].astype(np.float32)
    decal = r["decal"].astype(np.float32) / 255
    metal = r["metal"].astype(np.float32) / 255 if "metal" in r else None
    part = r.get("part")
    clean = render.copy()
    used = []
    if do_glow or do_look:
        L = to_lin(render)
        if do_look:
            L, lcov, lreg, alb, ldec = add_lookalikes(L, alb, rng, part)
            decal = np.maximum(decal, ldec)
            emis = emis * (1 - (lcov > 0.35))
            lm[lreg] |= 4                                            # known: these do not glow
            lm[lcov > 0.3] &= ~np.uint8(2)                            # roughness of the paint: unknown
            lm[lcov > 0.3] |= 1
            if metal is not None:
                metal = np.where(lcov > 0.3, 0.0, metal)               # paint is not metal
            used.append("lookalikes")
        if do_glow:
            L, gem, gcore, greg, alb, gdec = add_glows(L, alb, rng, part)
            decal = np.maximum(decal, gdec)
            emis = np.maximum(emis, gem)
            lm[greg] |= 4
            lm[gcore > 0.3] &= ~np.uint8(2)
            lm[gcore > 0.3] |= 1
            if metal is not None:
                metal = np.where(gcore > 0.3, 0.0, metal)              # lights are not metal
            used.append("glows")
        render = to_srgb(soft_clip(L))
        if not emi_known:
            item["known"] = list(known) + ["emissive"]
    ink = np.zeros((R, R), np.float32)
    if do_lines:
        az, el = np.radians(item.get("az", 0.0)), np.radians(item.get("el", 45.0))
        light = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], np.float32)
        render, alb, ink = ink_lines(render, alb, dec_normal(r["normal"]), r.get("height"), part, light, rng)
        decal = np.maximum(decal, ink)
        lm[ink > 0.15] &= ~np.uint8(3)                                # metal and roughness under ink: unknown
        used.append("ink")
    r["render"], r["albedo"], r["decal"] = q8(render), q8(alb), q8(decal)
    r["emissive"] = q8(emis)
    if metal is not None:
        r["metal"] = q8(metal)
    r["lmask"] = lm
    if keep_clean:
        r["render_clean"] = q8(clean)
        r["ink"] = q8(ink)
    item["paint"] = used
    return r, item


# ------------------------------------------------------------------ test sets and previews
def write_shard(path, recs, source, opts):
    os.makedirs(path, exist_ok=True)
    keys = sorted(set.intersection(*[set(r) for r, _ in recs]))      # the arrays every sample has
    for k in keys:
        np.save(os.path.join(path, k + ".npy"), np.stack([r[k] for r, _ in recs]))
    json.dump(dict(source=source, res=int(recs[0][0]["render"].shape[0]), n=len(recs), options=opts, items=[i for _, i in recs]),
              open(os.path.join(path, "meta.json"), "w"), indent=0)


def sources(globs):
    sys.path.insert(0, HERE)
    from data import Shards
    out = []
    for g in globs:
        if glob.glob(g):
            out.append((g, Shards([g])))
        else:
            print(f"[paint_fx] no shards for {g}, left out", flush=True)
    if not out:
        raise SystemExit("no source shards")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", required=True, help="shard globs; samples are drawn from each in turn")
    ap.add_argument("--out", default=None, help="the new shard folder (shard_00000, ...)")
    ap.add_argument("--preview", default=None, help="instead: write an example sheet (.jpg)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--glow", type=float, default=0.0, help="share of samples with painted lights (test sets: 1)")
    ap.add_argument("--lines", type=float, default=0.0, help="share of samples with ink lines")
    ap.add_argument("--lookalikes", type=float, default=0.6, help="share of the lit samples that also get look-alikes")
    ap.add_argument("--keep-clean", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not a.out and not a.preview:
        raise SystemExit("--out or --preview")
    S = sources(a.src)
    rng = np.random.default_rng(a.seed)
    recs, rows = [], []
    shard = 0
    for k in range(a.n):
        g, sh = S[k % len(S)]
        j = int(rng.integers(len(sh)))
        r, item = sh.raw(j, extra=True)
        if a.preview:
            r0 = np.array(r["render"])
            r2, it2 = paint_raw(r, item, rng, a.glow, a.lines, a.lookalikes, keep_clean=True, force=False)
            if "lmask" not in r2:
                r2 = dict(r2, lmask=np.full(r0.shape[:2], 7, np.uint8), ink=np.zeros(r0.shape[:2], np.uint8))
            lm = r2["lmask"]
            lmv = np.stack([(lm & 1) > 0, (lm & 2) > 0, (lm & 4) > 0], -1).astype(np.uint8) * 255
            em = np.repeat(r2["emissive"][..., None], 3, -1)
            rows.append(np.concatenate([r0, r2["render"], r2["albedo"], em, lmv], 1))
            continue
        r2, it2 = paint_raw(r, item, rng, a.glow, a.lines, a.lookalikes, keep_clean=a.keep_clean, force=True)
        r2 = {kk: np.asarray(v) for kk, v in r2.items()}
        if "lmask" not in r2:
            r2["lmask"] = np.full(r2["render"].shape[:2], 7, np.uint8)
        if a.keep_clean:
            r2.setdefault("render_clean", np.array(r2["render"]))
            r2.setdefault("ink", np.zeros(r2["render"].shape[:2], np.uint8))
        it2 = dict(it2, paint_src=os.path.basename(os.path.dirname(g.rstrip("*/\\"))) or g, paint_src_index=j)
        recs.append((r2, it2))
        if len(recs) == 500:
            write_shard(os.path.join(a.out, f"shard_{shard:05d}"), recs, "paint_fx", vars(a)); shard += 1; recs = []
    if a.preview:
        bar = np.full((14, rows[0].shape[1], 3), 30, np.uint8)
        head = Image.new("RGB", (rows[0].shape[1], 30), (30, 30, 30))
        dr = ImageDraw.Draw(head)
        R0 = rows[0].shape[0]
        for k, t in enumerate(("source", "painted", "albedo target", "glow target", "known: R metal, G rough, B glow")):
            dr.text((k * R0 + 6, 8), t, fill=(235, 235, 235), font=font(14))
        Image.fromarray(np.concatenate([np.asarray(head)] + sum(([r, bar] for r in rows), []), 0)).save(a.preview, quality=90)
        print(f"wrote {a.preview} (columns: source | painted | albedo target | glow target | known: R metal G rough B glow)")
        return
    if recs:
        write_shard(os.path.join(a.out, f"shard_{shard:05d}"), recs, "paint_fx", vars(a))
    print(f"[paint_fx] {a.n} samples -> {a.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
