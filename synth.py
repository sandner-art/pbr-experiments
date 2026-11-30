"""
Synthetic render-pass generator.

Builds a procedural height field (sci-fi panels / cables / rivets, or organic
relief / tentacles / pits), an albedo that is partly INDEPENDENT of height
(flat decals, hazard stripes, stains) and partly correlated (grime in cavities,
edge wear), then renders it with a coloured key light (with cast shadows),
a coloured fill light, AO-weighted ambient, low-frequency light pools,
specular and emissive spots.

Every sample returns the same set of passes Blender can export
(Combined, Diffuse Color, Normal, Height, Shadow, AO, Emission, shadow-free
render, diffuse shading), so this file doubles as a spec for a Blender version.

Conventions
  normal maps: tangent space, OpenGL (+Y = up the image, green up)
  height: pixel units (1.0 == one pixel of displacement)
"""
import numpy as np
import cv2
from scipy import ndimage as ndi

# Ablation switches (defaults reproduce the original data exactly; the random stream is consumed the same way
# whatever the switches, so a seed gives the same geometry with and without decals, emission, colour ...).
CFG = dict(
    lights="colour",    # "colour": coloured key + complementary fill (default); "white": same intensities, grey
    decals=True,        # height-independent paint: hazard rings / stripes, markings, flat mineral patches
    emission=True,      # emissive LEDs and light strips
    pools=True,         # low-frequency light pools and vignette
    shadows=True,       # key-light cast shadows
    brushed=False,      # brushed-metal panels (anisotropic streaks with a known direction); changes the images,
                        # so it is off for the legacy data and on for the multi-property data
    env=False,          # environment reflections (a random sky / room of soft lights, blurred by roughness, Fresnel):
                        # what makes metal read as metal in real art; off reproduces the earlier data
    style=0.0,          # share of the pictures repainted in a painted-art style (stylize.py: toon bands, painted
                        # highlights, chrome horizon, rim, outlines, flat paint, brush filters); 0 = the earlier data
)

# Ground truth recorded while a sample is built (material() resets it; sample() returns it as out["gt"]):
#   part   int32  part / instance id (panels, hub, rivets, cables, ribs, tentacles, LEDs, Voronoi cells); 0 = base
#   emit   int32  emitter instance id (1..n), 0 = none
#   theta  float  flow / anisotropy orientation in [0, pi), counter-clockwise from +x with y up
#   flow   float  1 where theta is defined (cables, ribs, tentacles, vents, hub fins, brushed metal)
#   radius float  tube radius in pixels where a tube is on top (thickness), 0 elsewhere
_GT = None
_AUX = None     # separate random stream for optional features, so the main stream (geometry) never changes


def _gt_part():
    _GT["n_parts"] += 1
    return _GT["n_parts"]


def _orient(dx, dy_down):
    """Orientation angle in [0, pi) of an image-space direction (x right, y down) measured with y up."""
    return np.mod(np.arctan2(-dy_down, dx), np.pi)


def configure(**kw):
    for k, v in kw.items():
        if k not in CFG:
            raise KeyError(f"unknown synth option {k}; known: {', '.join(CFG)}")
        CFG[k] = v
    return dict(CFG)


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a + 1e-9), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def spectral_noise(N, rng, beta=2.0):
    """Periodic 1/f^beta noise, zero mean, unit std."""
    w = rng.standard_normal((N, N))
    F = np.fft.rfft2(w)
    fy = np.fft.fftfreq(N)[:, None]
    fx = np.fft.rfftfreq(N)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0
    F = F / f ** (beta / 2.0)
    F[0, 0] = 0
    n = np.fft.irfft2(F, s=(N, N))
    return ((n - n.mean()) / (n.std() + 1e-8)).astype(np.float32)


def normals_from_height(h):
    """OpenGL tangent-space normals from a height field in pixel units."""
    hc = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5   # d/dcol
    hr = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5   # d/drow (row goes down)
    n = np.stack([-hc, hr, np.ones_like(h)], -1)
    return (n / np.linalg.norm(n, axis=-1, keepdims=True)).astype(np.float32)


def srgb_to_lin(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def shift_bilinear(a, dc, dr):
    """Sample a(r+dr, c+dc) with wrap-around, bilinear."""
    ic, fc = int(np.floor(dc)), dc - np.floor(dc)
    ir, fr = int(np.floor(dr)), dr - np.floor(dr)
    a00 = np.roll(a, (-ir, -ic), (0, 1))
    a01 = np.roll(a00, -1, 1)
    a10 = np.roll(a00, -1, 0)
    a11 = np.roll(a10, -1, 1)
    return (a00 * (1 - fc) + a01 * fc) * (1 - fr) + (a10 * (1 - fc) + a11 * fc) * fr


def soft_shadow(h, az, el, steps=48, ang_size=np.radians(4)):
    """Height-field shadow for a directional light; 1 = lit."""
    dc, dr = np.cos(az), -np.sin(az)        # image-space direction toward light
    tan_el = np.tan(el)
    worst = np.full(h.shape, -1e9, np.float32)
    t = 1.0
    while t <= steps:
        hs = shift_bilinear(h, dc * t, dr * t)
        worst = np.maximum(worst, np.arctan2(hs - h, t))   # horizon angle
        t = t + 1.0 if t < 8 else t * 1.25
    return smoothstep(-ang_size, ang_size, el - worst).astype(np.float32)


def horizon_ao(h, dirs=8, radii=(1, 2, 4, 8, 16, 32)):
    acc = np.zeros(h.shape, np.float32)
    for k in range(dirs):
        a = 2 * np.pi * k / dirs
        hor = np.zeros(h.shape, np.float32)
        for r in radii:
            hs = shift_bilinear(h, np.cos(a) * r, -np.sin(a) * r)
            hor = np.maximum(hor, np.arctan2(hs - h, r))
        acc += np.sin(hor)
    return np.clip(1 - acc / dirs, 0, 1).astype(np.float32)


def bezier(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


# ----------------------------------------------------------------------------
# geometry primitives (all write into height h and an object-id map)
# ----------------------------------------------------------------------------
def tube_stamp(h, pts, radii, sink, base_h, out_id=None, obj=0):
    """Lay a tube (chain of spheres) on top of a smoothed base height."""
    N = h.shape[0]
    rec = _GT is not None and len(pts) > 0
    if rec:
        pid = _gt_part()
        tang = np.gradient(np.asarray(pts, np.float64), axis=0) if len(pts) > 1 else np.array([[1.0, 0.0]])
        ang = _orient(tang[:, 0], tang[:, 1])
    for si, ((x, y), r) in enumerate(zip(pts, radii)):
        r = float(r)
        R = int(np.ceil(r)) + 1
        xi, yi = int(round(x)), int(round(y))
        rows = np.arange(yi - R, yi + R + 1) % N
        cols = np.arange(xi - R, xi + R + 1) % N
        yy, xx = np.mgrid[yi - R:yi + R + 1, xi - R:xi + R + 1]
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        cap = np.sqrt(np.clip(r * r - d2, 0, None))
        zc = base_h[rows[R], cols[R]] + r * sink
        z = np.where(d2 < r * r, zc + cap, -1e9)
        blk = h[np.ix_(rows, cols)]
        upd = z > blk
        if out_id is not None:
            ib = out_id[np.ix_(rows, cols)]
            ib[upd] = obj
            out_id[np.ix_(rows, cols)] = ib
        if rec:
            for key, val in (("part", pid), ("theta", ang[min(si, len(ang) - 1)]), ("flow", 1.0), ("radius", r)):
                g = _GT[key][np.ix_(rows, cols)]
                g[upd] = val
                _GT[key][np.ix_(rows, cols)] = g
        h[np.ix_(rows, cols)] = np.where(upd, z, blk)


def random_curve(rng, N, length_frac=(0.4, 1.2)):
    p0 = rng.uniform(0, N, 2)
    ang = rng.uniform(0, 2 * np.pi)
    L = rng.uniform(*length_frac) * N
    p3 = p0 + L * np.array([np.cos(ang), np.sin(ang)])
    p1 = p0 + rng.normal(0, L * 0.4, 2)
    p2 = p3 + rng.normal(0, L * 0.4, 2)
    n = int(L * 1.5) + 10
    return bezier(p0, p1, p2, p3, n)


def offset_curve(c, off):
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    return c + nrm * off


def split_rects(N, rng, n_splits, minsize):
    rects = [(0, 0, N, N)]
    for _ in range(n_splits):
        rng.shuffle(rects)
        for i, (x0, y0, x1, y1) in enumerate(rects):
            w, hgt = x1 - x0, y1 - y0
            axis = 0 if w > hgt else 1
            if rng.random() < 0.3:
                axis = 1 - axis
            size = w if axis == 0 else hgt
            if size < 2 * minsize:
                continue
            s = int(rng.uniform(minsize, size - minsize))
            if axis == 0:
                rects[i:i + 1] = [(x0, y0, x0 + s, y1), (x0 + s, y0, x1, y1)]
            else:
                rects[i:i + 1] = [(x0, y0, x1, y0 + s), (x0, y0 + s, x1, y1)]
            break
    return rects


def rect_dist(x0, y0, x1, y1, chamfer=0):
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = np.minimum(xx - x0, x1 - 1 - xx)
    dy = np.minimum(yy - y0, y1 - 1 - yy)
    d = np.minimum(dx, dy)
    if chamfer > 0:
        d = np.minimum(d, (dx + dy - chamfer) / np.sqrt(2))
    return d


def profile(t, kind):
    t = np.clip(t, 0, 1)
    if kind == 0:
        return t                    # chamfer
    if kind == 1:
        return t * t * (3 - 2 * t)  # rounded
    return np.sqrt(t * (2 - t))     # convex bullnose


# ----------------------------------------------------------------------------
# palettes
# ----------------------------------------------------------------------------
def hsv(hh, s, v):
    c = cv2.cvtColor(np.array([[[hh * 179, s * 255, v * 255]]], np.uint8), cv2.COLOR_HSV2RGB)
    return c[0, 0].astype(np.float32) / 255.0


def scifi_color(rng):
    if rng.random() < 0.8:
        return hsv(rng.uniform(0.45, 0.65), rng.uniform(0.0, 0.25), rng.uniform(0.12, 0.5))
    return hsv(rng.random(), rng.uniform(0.2, 0.7), rng.uniform(0.15, 0.6))


# ----------------------------------------------------------------------------
# scene builders
# ----------------------------------------------------------------------------
def build_scifi(N, rng):
    h = np.zeros((N, N), np.float32)
    alb = np.zeros((N, N, 3), np.float32)
    rough = np.zeros((N, N), np.float32)
    metal = np.zeros((N, N), np.float32)
    emis = np.zeros((N, N, 3), np.float32)
    decal = np.zeros((N, N), np.float32)

    rects = split_rects(N, rng, rng.integers(3, 14), max(12, N // 14))
    for (x0, y0, x1, y1) in rects:
        d = rect_dist(x0, y0, x1, y1, chamfer=rng.choice([0, 0, rng.uniform(4, 20)]))
        gap = rng.uniform(0.0, 2.5)
        level = rng.choice([-1, 1, 1]) * rng.uniform(1.5, 9)
        bev = rng.uniform(1.0, 6.0)
        kind = rng.integers(0, 3)
        hp = level * profile((d - gap) / bev, kind) - rng.uniform(0.5, 3) * (d < gap)
        if rng.random() < 0.45 and min(x1 - x0, y1 - y0) > 30:
            ins = rng.uniform(5, min(x1 - x0, y1 - y0) / 3)
            hp += rng.choice([-1, 1]) * rng.uniform(1, 5) * profile((d - ins) / rng.uniform(1, 4), rng.integers(0, 3))
        vent = None
        if rng.random() < 0.25 and min(x1 - x0, y1 - y0) > 24:   # vent / grate
            per = rng.uniform(3, 9)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            vertical = rng.random() < 0.5
            coord = xx if vertical else yy
            g = smoothstep(0.15, 0.35, np.abs(((coord / per) % 1.0) - 0.5))
            inside = d > rng.uniform(4, 10)
            hp -= inside * g * rng.uniform(1, 3)
            vent = (inside, vertical)
        h[y0:y1, x0:x1] = hp
        col = scifi_color(rng)
        alb[y0:y1, x0:x1] = col * (1 + 0.15 * rng.standard_normal(3)).clip(0.7, 1.3)
        rough[y0:y1, x0:x1] = rng.uniform(0.25, 0.8)
        metal[y0:y1, x0:x1] = float(rng.random() < 0.6)
        if _GT is not None:
            _GT["part"][y0:y1, x0:x1] = _gt_part()
            _GT["theta"][y0:y1, x0:x1] = 0.0
            _GT["flow"][y0:y1, x0:x1] = 0.0
            if vent is not None:
                inside, vertical = vent
                _GT["theta"][y0:y1, x0:x1][inside] = np.pi / 2 if vertical else 0.0   # grooves run across the stripes
                _GT["flow"][y0:y1, x0:x1][inside] = 1.0
        if CFG["brushed"] and _AUX is not None and _AUX.random() < 0.4 and min(x1 - x0, y1 - y0) > 12:
            th = _AUX.choice([0.0, np.pi / 2, _AUX.uniform(0, np.pi)])
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            v = (xx - x0) * np.sin(th) + (yy - y0) * np.cos(th)        # across the brush direction
            u = (xx - x0) * np.cos(th) - (yy - y0) * np.sin(th)        # along it
            L = int(np.ceil(abs(v).max())) * 2 + 4
            line = ndi.gaussian_filter1d(_AUX.standard_normal(L), 0.6)
            line /= line.std() + 1e-6
            streak = np.interp(v * 2.0 + 2, np.arange(L), line) * (0.6 + 0.4 * np.sin(u / _AUX.uniform(8, 30) + _AUX.uniform(0, 6)))
            amt = _AUX.uniform(0.05, 0.18)
            h[y0:y1, x0:x1] += streak * _AUX.uniform(0.08, 0.25)
            alb[y0:y1, x0:x1] *= (1 + amt * streak)[..., None]
            rough[y0:y1, x0:x1] = np.clip(rough[y0:y1, x0:x1] * (1 + 0.5 * amt * streak), 0.05, 1)
            metal[y0:y1, x0:x1] = 1.0
            if _GT is not None:
                inner = rect_dist(x0, y0, x1, y1) > 2
                _GT["theta"][y0:y1, x0:x1][inner] = th
                _GT["flow"][y0:y1, x0:x1][inner] = 1.0

    # circular hub (like a lifting pad / hatch)
    if rng.random() < 0.55:
        cx, cy = rng.uniform(0.25, 0.75, 2) * N
        R = rng.uniform(0.15, 0.4) * N
        yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
        rho = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        phi = np.arctan2(yy - cy, xx - cx)
        hub = np.zeros_like(h)
        radii = np.sort(rng.uniform(0.1, 1.0, rng.integers(2, 6)))[::-1] * R
        for rk in radii:
            hub += rng.choice([-1, 1, 1]) * rng.uniform(1, 5) * profile((rk - rho) / rng.uniform(1, 4), rng.integers(0, 3))
        fin_ring = None
        if rng.random() < 0.6:
            a, b = sorted(rng.uniform(0.3, 0.95, 2) * R)
            fins = 0.5 + 0.5 * np.cos(rng.integers(20, 90) * (phi + rng.uniform(-0.02, 0.02) * rho))
            hub -= ((rho > a) & (rho < b)) * fins * rng.uniform(0.5, 2)
            fin_ring = (rho > a) & (rho < b)
        blend = smoothstep(R + rng.uniform(2, 8), R, rho)
        hub += rng.uniform(-2, 6) * blend
        h = h * (1 - blend) + hub * blend if rng.random() < 0.6 else h + hub
        alb[rho < R] = alb[rho < R] * 0.5 + 0.5 * scifi_color(rng)
        if _GT is not None:
            _GT["part"][rho < R] = _gt_part()
            _GT["flow"][rho < R] = 0.0
            if fin_ring is not None:                        # radial fins: grooves point at the centre
                _GT["theta"][fin_ring] = _orient(xx - cx, yy - cy)[fin_ring]
                _GT["flow"][fin_ring] = 1.0
        if rng.random() < 0.7:  # hazard ring decal (flat paint)
            r1 = rng.uniform(0.3, 0.8) * R
            w = rng.uniform(3, 10)
            ring = (rho > r1) & (rho < r1 + w)
            stripe = ((phi * rng.integers(10, 40) / np.pi) % 2.0) < 1.0
            if CFG["decals"]:
                alb[ring & stripe] = hsv(0.13, 0.85, 0.75)
                alb[ring & ~stripe] = 0.05
                decal[ring] = 1

    # hazard stripe band on a random rect
    for _ in range(rng.integers(0, 3)):
        x0, y0, x1, y1 = rects[rng.integers(len(rects))]
        if (x1 - x0) < 20 or (y1 - y0) < 20:
            continue
        bw = rng.uniform(6, 16)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        band = (yy - y0 < bw) if rng.random() < 0.5 else (xx - x0 < bw)
        band &= rect_dist(x0, y0, x1, y1) > 2
        stripe = (((xx + yy) / rng.uniform(4, 10)) % 2.0) < 1.0
        blk = alb[y0:y1, x0:x1]
        stripe_col = hsv(rng.choice([0.13, 0.0, 0.08]), 0.85, 0.8)
        if CFG["decals"]:
            blk[band & stripe] = stripe_col
            blk[band & ~stripe] = 0.04
            decal[y0:y1, x0:x1] = np.maximum(decal[y0:y1, x0:x1], band)

    # text-like markings and arrows (flat paint)
    for _ in range(rng.integers(0, 5)):
        x, y = rng.integers(0, N - 30, 2)
        col = hsv(rng.random(), rng.uniform(0, 0.4), rng.uniform(0.6, 0.95))
        for k in range(rng.integers(2, 7)):
            w, hh = rng.integers(2, 7), rng.integers(4, 9)
            if CFG["decals"]:
                alb[y:y + hh, x + k * (w + 2):x + k * (w + 2) + w] = col
                decal[y:y + hh, x + k * (w + 2):x + k * (w + 2) + w] = 1

    # rivets / bolts along panel borders
    pts = np.zeros((N, N), np.uint8)
    rr = rng.uniform(1.2, 3.5)
    for (x0, y0, x1, y1) in rects:
        if rng.random() < 0.5:
            ins = rng.uniform(3, 8)
            sp = rng.uniform(8, 24)
            for xx_ in np.arange(x0 + ins, x1 - ins, sp):
                for yy_ in (y0 + ins, y1 - ins):
                    pts[int(yy_) % N, int(xx_) % N] = 1
            for yy_ in np.arange(y0 + ins, y1 - ins, sp):
                for xx_ in (x0 + ins, x1 - ins):
                    pts[int(yy_) % N, int(xx_) % N] = 1
    if pts.any():
        dist = cv2.distanceTransform((1 - pts).astype(np.uint8), cv2.DIST_L2, 5)
        dome = rr * np.sqrt(np.clip(1 - (dist / rr) ** 2, 0, 1))
        h = h + dome
        alb = np.where((dist < rr)[..., None], alb * 0.7 + 0.1, alb)
        if _GT is not None:
            nlab, labs = cv2.connectedComponents((dist < rr).astype(np.uint8), connectivity=8)
            m = labs > 0
            _GT["part"][m] = labs[m] + _GT["n_parts"]
            _GT["n_parts"] += nlab - 1
            _GT["flow"][m] = 0.0

    # cables (bundles) lying on top
    base = ndi.gaussian_filter(h, 4, mode="wrap")
    cid = np.full((N, N), -1, np.int32)
    obj = 0
    for _ in range(rng.integers(0, 4)):
        c = random_curve(rng, N, (0.5, 1.4))
        k = rng.integers(1, 7)
        r = rng.uniform(2.0, 6.0)
        for i in range(k):
            ci = offset_curve(c, (i - (k - 1) / 2) * 2.05 * r + rng.normal(0, 0.3))
            ci = ci[::max(1, int(r / 3))]
            tube_stamp(h, ci, np.full(len(ci), r * rng.uniform(0.9, 1.1)), rng.uniform(0.5, 1.0), base, cid, obj)
            obj += 1
    if obj:
        cols = np.array([hsv(rng.uniform(0, 1), rng.uniform(0, 0.25), rng.uniform(0.05, 0.25)) for _ in range(obj)])
        m = cid >= 0
        alb[m] = cols[cid[m]]
        rough[m] = rng.uniform(0.4, 0.8)
        metal[m] = 0

    # emissive lights
    if rng.random() < 0.7:
        for _ in range(rng.integers(1, 12)):
            x, y = rng.integers(2, N - 10, 2)
            w, hh = rng.integers(2, 6), rng.integers(2, 6)
            col = hsv(rng.choice([0.13, 0.12, 0.55, 0.6, 0.0]), rng.uniform(0.2, 0.8), 1.0)
            gain = rng.uniform(2, 6)
            dip = rng.uniform(0, 1)
            if CFG["emission"]:
                emis[y:y + hh, x:x + w] = col * gain
                alb[y:y + hh, x:x + w] = col * 0.8
                h[y:y + hh, x:x + w] -= dip
                if _GT is not None:
                    _GT["n_emit"] += 1
                    _GT["emit"][y:y + hh, x:x + w] = _GT["n_emit"]
                    _GT["part"][y:y + hh, x:x + w] = _gt_part()
                    _GT["flow"][y:y + hh, x:x + w] = 0.0
                    _GT["radius"][y:y + hh, x:x + w] = 0.0

    return h, alb, rough, metal, emis, decal


def build_organic(N, rng):
    h = spectral_noise(N, rng, rng.uniform(2.6, 3.6)) * rng.uniform(1, 6)
    h += spectral_noise(N, rng, rng.uniform(1.4, 2.2)) * rng.uniform(0.1, 0.6)
    decal = np.zeros((N, N), np.float32)

    # cells / cobbles / cracks via Voronoi labels
    if rng.random() < 0.5:
        pts = np.ones((N, N), np.uint8)
        idx = rng.integers(0, N, (rng.integers(10, 120), 2))
        pts[idx[:, 0], idx[:, 1]] = 0
        dist, lab = cv2.distanceTransformWithLabels(pts, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP)
        edge = (lab != np.roll(lab, 1, 0)) | (lab != np.roll(lab, 1, 1))
        de = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5)
        h += rng.uniform(1, 6) * profile(de / rng.uniform(2, 8), rng.integers(0, 3))
        if _GT is not None:
            _GT["part"] = (lab.astype(np.int32) + _GT["n_parts"])
            _GT["n_parts"] = int(_GT["part"].max())

    # pits / holes
    if rng.random() < 0.6:
        pm = np.ones((N, N), np.uint8)
        idx = rng.integers(0, N, (rng.integers(5, 60), 2))
        pm[idx[:, 0], idx[:, 1]] = 0
        dist = cv2.distanceTransform(pm, cv2.DIST_L2, 5)
        r = rng.uniform(2, 7)
        h -= rng.uniform(1, 2.5) * r * np.sqrt(np.clip(1 - (dist / r) ** 2, 0, 1))

    # segmented carapace (ribs along a curve)
    if rng.random() < 0.5:
        c = random_curve(rng, N, (0.3, 0.8))
        r0 = rng.uniform(8, 20)
        base = ndi.gaussian_filter(h, 6, mode="wrap")
        ribs = np.linspace(0, len(c) - 1, rng.integers(6, 20)).astype(int)
        for j in ribs:
            d = np.gradient(c, axis=0)[j]
            d = d / (np.linalg.norm(d) + 1e-9)
            nrm = np.array([-d[1], d[0]])
            seg = c[j] + np.linspace(-r0, r0, int(2 * r0))[:, None] * nrm
            tube_stamp(h, seg, np.full(len(seg), r0 * rng.uniform(0.15, 0.3)), 0.3, base)

    # tentacles / roots (tapered tubes)
    base = ndi.gaussian_filter(h, 3, mode="wrap")
    for _ in range(rng.integers(0, 40)):
        c = random_curve(rng, N, (0.1, 0.6))
        r0 = rng.uniform(1.2, 5.0)
        radii = r0 * np.linspace(1, rng.uniform(0.2, 0.7), len(c))
        step = max(1, int(r0 / 2))
        tube_stamp(h, c[::step], radii[::step], rng.uniform(0.2, 0.9), base)

    # albedo: mostly low-saturation mineral, stains independent of height
    hue = rng.uniform(0.0, 1.0) if rng.random() < 0.3 else rng.uniform(0.03, 0.12)
    col = hsv(hue, rng.uniform(0.05, 0.6), rng.uniform(0.25, 0.75))
    stain = spectral_noise(N, rng, rng.uniform(2, 3.5))
    alb = col[None, None, :] * (1 + rng.uniform(0.05, 0.35) * stain[..., None])
    if rng.random() < 0.5:   # second mineral colour in patches (flat)
        col2 = hsv(rng.uniform(0, 1), rng.uniform(0.1, 0.7), rng.uniform(0.2, 0.8))
        m = smoothstep(-0.2, 0.2, spectral_noise(N, rng, 3.0) - rng.uniform(-0.5, 0.8))
        if CFG["decals"]:
            alb = alb * (1 - m[..., None]) + col2 * m[..., None]
            decal = np.maximum(decal, m)
    rough = np.full((N, N), rng.uniform(0.5, 0.95), np.float32)
    metal = np.zeros((N, N), np.float32)
    emis = np.zeros((N, N, 3), np.float32)
    return h.astype(np.float32), alb.astype(np.float32), rough, metal, emis, decal


# ----------------------------------------------------------------------------
# renderer
# ----------------------------------------------------------------------------
def light_pool_field(N, rng):
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) / N
    f = np.full((N, N), rng.uniform(0.05, 0.5), np.float32)
    for _ in range(rng.integers(0, 5)):
        cx, cy = rng.uniform(-0.1, 1.1, 2)
        s = rng.uniform(0.08, 0.4)
        f += rng.uniform(0.3, 1.5) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    vig = 1 - rng.uniform(0, 0.6) * (((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.5)
    return (f / f.max() * vig).clip(0.05, 1.0)


def temperature_color(rng, warm):
    if warm:
        return hsv(rng.uniform(0.02, 0.12), rng.uniform(0.2, 0.85), 1.0)
    return hsv(rng.uniform(0.5, 0.7), rng.uniform(0.1, 0.7), 1.0)


def render(h, alb_srgb, rough, metal, emis, rng, normal=None):
    """normal: optional (N,N,3) OpenGL normal map to light with instead of the height's own normals (real PBR
    materials, whose normal maps carry more detail than their displacement maps). Shadows and AO use h."""
    N = h.shape[0]
    n = normals_from_height(h) if normal is None else normal.astype(np.float32)
    alb = srgb_to_lin(alb_srgb)

    az = rng.uniform(0, 2 * np.pi)
    el = np.radians(rng.uniform(12, 88))
    L = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], np.float32)
    warm = rng.random() < 0.6
    kc = temperature_color(rng, warm) * rng.uniform(1.5, 4.0)
    if rng.random() < 0.3:
        kc = np.ones(3, np.float32) * rng.uniform(1.5, 4.0)
    az2 = az + np.pi + rng.uniform(-1, 1)
    el2 = np.radians(rng.uniform(20, 75))
    L2 = np.array([np.cos(el2) * np.cos(az2), np.cos(el2) * np.sin(az2), np.sin(el2)], np.float32)
    fc = temperature_color(rng, not warm) * rng.uniform(0.0, 1.2)
    amb = temperature_color(rng, rng.random() < 0.5) * rng.uniform(0.02, 0.3)
    if CFG["lights"] == "white":     # same energy, no colour: for testing what the colour cue contributes
        luma = np.array([0.2126, 0.7152, 0.0722], np.float32)
        kc, fc, amb = (np.full(3, float(c @ luma), np.float32) for c in (kc, fc, amb))

    shadow = soft_shadow(h, az, el) if CFG["shadows"] else np.ones((N, N), np.float32)
    ao = horizon_ao(h)
    pool = light_pool_field(N, rng) if rng.random() < 0.8 else np.ones((N, N), np.float32)
    if not CFG["pools"]:
        pool = np.ones((N, N), np.float32)

    ndl = np.clip(n @ L, 0, None)
    ndl2 = np.clip(n @ L2, 0, None)
    key = ndl[..., None] * kc * pool[..., None]
    fill = ndl2[..., None] * fc * (0.5 + 0.5 * pool[..., None])
    ambient = ao[..., None] * amb * (0.4 + 0.6 * pool[..., None])
    irr_noshadow = key + fill + ambient
    irr = key * shadow[..., None] + fill + ambient

    # Blinn-Phong spec with metal tint
    H = (L + np.array([0, 0, 1], np.float32))
    H /= np.linalg.norm(H)
    p = 2.0 / np.clip(rough, 0.08, 1) ** 4 - 2.0
    spec_lobe = np.clip(n @ H, 0, 1) ** p[...] * (p + 8) / 8.0 * 0.05
    f0 = np.where(metal[..., None] > 0.5, alb, 0.04)
    spec = spec_lobe[..., None] * f0 * kc * pool[..., None] * (ndl > 0)[..., None]
    diff_alb = np.where(metal[..., None] > 0.5, alb * 0.35, alb)

    if CFG["env"]:
        # random surroundings: a gradient along a random "up" plus a few soft lights (one of them the key light),
        # each widened by roughness; reflected with Schlick's Fresnel; occluded by AO. Its own random stream, read
        # from the generator's state without advancing it, so the geometry and the lights stay as without it.
        erng = np.random.default_rng(int(rng.bit_generator.state["state"]["state"]) % (2 ** 63))
        R = np.stack([2 * n[..., 2] * n[..., 0], 2 * n[..., 2] * n[..., 1], 2 * n[..., 2] ** 2 - 1], -1)
        up = erng.normal(size=3); up[2] = abs(up[2]) * 0.3; up /= np.linalg.norm(up)
        sky = temperature_color(erng, False) * erng.uniform(0.15, 0.9)
        gnd = temperature_color(erng, True) * erng.uniform(0.02, 0.25)
        t = np.clip(R @ up * 0.5 + 0.5, 0, 1)[..., None]
        env = gnd + (sky - gnd) * t
        a2 = (np.clip(rough, 0.05, 1) ** 2 * 2.0)[..., None]
        lobes = [(L, kc * erng.uniform(0.6, 1.5), erng.uniform(20, 120))]
        for _ in range(erng.integers(2, 6)):
            d = erng.normal(size=3); d[2] = abs(d[2]) + 0.2; d /= np.linalg.norm(d)
            lobes.append((d, temperature_color(erng, erng.random() < 0.5) * erng.uniform(0.4, 3.0), erng.uniform(6, 200)))
        for d, col, sharp in lobes:
            se = sharp / (1 + sharp * a2)
            env = env + col * np.exp(((R @ d)[..., None] - 1) * se) * (se / sharp) ** 0.5
        ndv = np.clip(n[..., 2], 0, 1)[..., None]
        f0e = np.where(metal[..., None] > 0.5, alb, 0.04)
        fres = f0e + (1 - f0e) * (1 - ndv) ** 5 * (1 - 0.7 * np.clip(rough, 0, 1)[..., None])
        env_spec = env * fres * ao[..., None] * erng.uniform(0.5, 1.2)
        diff_alb = np.where(metal[..., None] > 0.5, alb * 0.12, alb)        # metals: little diffuse, most of it reflection
        irr_env = irr
    else:
        env_spec = 0.0
    lin = diff_alb * irr + spec * shadow[..., None] + emis + env_spec
    lin_ns = diff_alb * irr_noshadow + spec + emis + env_spec
    expo = rng.uniform(0.6, 1.8)

    def tonemap(x):
        x = x * expo
        y = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)   # ACES fit
        return lin_to_srgb(y)

    img = tonemap(lin) + rng.normal(0, rng.uniform(0.0, 0.01), (N, N, 3))
    extra = {}
    if CFG["style"] > 0:
        # its own stream, read from the generator's state without advancing it: the unstyled pictures stay as before
        srng = np.random.default_rng((int(rng.bit_generator.state["state"]["state"]) + 0x5EED) % (2 ** 63))
        if srng.random() < CFG["style"]:
            import stylize
            st = stylize.stylize(dict(diffuse_color=diff_alb, diffuse_light=irr, spec=spec * shadow[..., None],
                                      env=env_spec if CFG["env"] else None, emission=emis, albedo=alb, normal=n, metal=metal,
                                      rough=rough, ao=ao, depth=-h, key_color=kc, key_dir=L), srng)
            img = st["image"]
            extra = dict(albedo_srgb=st["albedo"], style="+".join(st["recipe"]) or "plain")
    return dict(
        **extra,
        render=np.clip(img, 0, 1).astype(np.float32),
        render_noshadow=np.clip(tonemap(lin_ns), 0, 1).astype(np.float32),
        shading=irr.astype(np.float32),
        shadow=shadow, ao=ao, normal=n, light=dict(az=az, el=el),
    )


def material(N=256, seed=0, kind=None):
    """Geometry and material of one sample, before lighting: (h, albedo sRGB, rough, metal, emission, decal,
    kind, rng). The returned rng continues the sample's random stream, so render(..., rng) reproduces sample()."""
    global _GT, _AUX
    rng = np.random.default_rng(seed)
    _AUX = np.random.default_rng([int(seed), 99])
    _GT = dict(part=np.zeros((N, N), np.int32), emit=np.zeros((N, N), np.int32), theta=np.zeros((N, N), np.float32),
               flow=np.zeros((N, N), np.float32), radius=np.zeros((N, N), np.float32), n_parts=0, n_emit=0)
    if kind is None:
        kind = "scifi" if rng.random() < 0.55 else "organic"
    if kind == "scifi":
        h, alb, rough, metal, emis, decal = build_scifi(N, rng)
    else:
        h, alb, rough, metal, emis, decal = build_organic(N, rng)

    cav = ndi.gaussian_filter(h, 3, mode="wrap") - h
    grime = rng.uniform(0, 0.6)
    alb = alb * (1 - grime * smoothstep(0, 2.5, cav))[..., None]
    if kind == "scifi" and rng.random() < 0.7:     # edge wear on convex edges
        wear = smoothstep(0.5, 2.5, -cav) * rng.uniform(0.2, 0.8)
        wear *= (spectral_noise(N, rng, 1.2) > 0.3)
        alb = alb * (1 - wear[..., None]) + 0.55 * wear[..., None]
    if rng.random() < 0.2:
        m = alb.mean((0, 1), keepdims=True)
        alb = m + (alb - m) * rng.uniform(0.0, 0.3)
    alb = np.clip(alb, 0.01, 1)
    h = h * rng.uniform(0.6, 1.4)
    return h, alb, rough, metal, emis, decal, kind, rng


def sample(N=256, seed=0, kind=None):
    h, alb, rough, metal, emis, decal, kind, rng = material(N, seed, kind)
    out = render(h, alb, rough, metal, emis, rng)
    out.update(albedo=out.pop("albedo_srgb", alb).astype(np.float32), height=h - h.mean(), roughness=rough,
               metal=metal, emissive=np.clip(emis.max(-1) / 2, 0, 1).astype(np.float32),
               decal=decal, kind=kind, gt=dict(_GT))
    return out


if __name__ == "__main__":
    import time
    t = time.time()
    s = sample(256, 1)
    print("one sample", time.time() - t, {k: (v.shape if hasattr(v, "shape") else v) for k, v in s.items()})
