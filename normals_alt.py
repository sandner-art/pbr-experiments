"""Alternative normal maps for lit backdrops: the Python reference of the Unity package's NormalVariants.cs (parity-tested).

Why: a lit backdrop (relief = n.L / max(L.z, 0.2), c *= 1 + (max(relief, 0) - 1) * share) seems to flex like rubber
when the light moves. To first order the lighting adds  -share * Y * (grad h . L_xy / L_z)  to the picture. When the
slopes follow the picture's own gradient (luminance used as height, or detail taken from it), that term is the
picture's own gradient along the light: an emboss, which for a small light share is a shift of the picture toward the
light, and whose fringes travel around every painted shape as the light turns (rubber_preview.py, rubber/rubber_study.py).

    solid   the network's slopes without the picture-gradient detail, with the part that still follows the picture's
            gradient removed ("steadiness"), and the large shape from scene depth when there is one (top-down art:
            the broad shape; perspective scenes: the normals of the unprojected depth, flat across occlusion edges
            and on the sky, in the ground frame (the ground plane flat: for 2D lights) or the camera's frame)
    fluid   luminance as height (the fallback's look: the rubber, on purpose), matched to the normal map's strength
    score   rubber_shift: how far the lit picture's pattern shifts per light step (gain-robust Lucas-Kanade on 8 px
            blocks, a 180 deg sweep in 12 steps from the painted light's side), at 640 px wide

Arrays are (row, col), row 0 = top; slopes p = dz/dcol, q = dz/drow; normals x right, y up, z toward the viewer.
"""
import math
import numpy as np
from scipy import ndimage as ndi

LUMA = np.array([0.299, 0.587, 0.114])


def blur(a, sigma, wrap=False):
    return ndi.gaussian_filter(np.asarray(a, np.float32), sigma, mode="wrap" if wrap else "reflect", truncate=4.0).astype(np.float32)


def slopes(z, wrap=False):
    """Poisson.HeightSlopes: central differences, one-sided at the borders unless wrap."""
    z = np.asarray(z, np.float32)
    if wrap:
        return (0.5 * (np.roll(z, -1, 1) - np.roll(z, 1, 1))).astype(np.float32), (0.5 * (np.roll(z, -1, 0) - np.roll(z, 1, 0))).astype(np.float32)
    p = np.zeros_like(z); q = np.zeros_like(z)
    p[:, 1:-1] = 0.5 * (z[:, 2:] - z[:, :-2]); p[:, 0] = z[:, 1] - z[:, 0]; p[:, -1] = z[:, -1] - z[:, -2]
    q[1:-1] = 0.5 * (z[2:] - z[:-2]); q[0] = z[1] - z[0]; q[-1] = z[-1] - z[-2]
    return p, q


def luminance(img):
    return (np.asarray(img, np.float32)[..., :3] @ LUMA.astype(np.float32)).astype(np.float32)


def decorrelate(p, q, Y, scales=(1.0, 2.0), wmul=3.0, amount=0.5, wrap=False):
    """Remove the part of the slopes that follows the picture's own gradient: per guide scale, the gradient g of the
    luminance blurred at that scale, beta = blur(s . g) / blur(g . g) over a window of wmul x the scale (>= 3 px),
    s -= amount * beta * g."""
    p = np.asarray(p, np.float32).copy(); q = np.asarray(q, np.float32).copy()
    for sg in scales:
        gx, gy = slopes(blur(Y, sg, wrap), wrap)
        sw = max(wmul * sg, 3.0)
        num = blur(p * gx + q * gy, sw, wrap)
        den = blur(gx * gx + gy * gy, sw, wrap) + np.float32(1e-9)
        beta = (num / den).astype(np.float32)
        p -= np.float32(amount) * beta * gx
        q -= np.float32(amount) * beta * gy
    return p, q


def fluid_slopes(Y, sigma=1.5, wrap=False):
    """The fallback generator's slopes: luminance blurred and stretched to 0..1 as the height."""
    yb = blur(Y, sigma, wrap)
    lo, hi = float(yb.min()), float(yb.max())
    return slopes(((yb - lo) / max(hi - lo, 1e-6)).astype(np.float32), wrap)


def to_ground(g):
    """NormalVariants.ToGround: the rotation (3x3) turning the unit vector g (the maps' frame: x right, y up, z toward
    the viewer) onto +z. In this ground frame the ground plane is flat and walls facing the camera tilt toward -y."""
    g = np.asarray(g, np.float64); g = g / max(np.linalg.norm(g), 1e-12)
    vx, vy = g[1], -g[0]
    s2, c = vx * vx + vy * vy, g[2]
    if s2 < 1e-16:
        return np.eye(3, dtype=np.float32) if c > 0 else np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    k = (1 - c) / s2
    return np.array([[1 - k * vy * vy, k * vx * vy, vy], [k * vx * vy, 1 - k * vx * vx, -vx], [-vy, vx, 1 - k * s2]], np.float32)


def camera_slopes(dist, fov_v, sky01=None, edges01=None, blur_px=1.0, edge_cut=0.1, max_slope=3.0, to_ground_R=None):
    """Slopes of the surfaces' true orientation seen from the camera: the depth (larger = farther) unprojected with the
    vertical field of view, normals = cross(dP/du, dP/dv) turned toward the viewer, as slopes (p = -nx/nz, q = ny/nz).
    With to_ground_R (to_ground(g)) each normal is first turned into the ground frame. Flattened across occlusion edges
    (above edge_cut of the edge mask) and on the sky; magnitude capped (keeping the direction)."""
    H, W = dist.shape
    d = blur(dist, blur_px) if blur_px > 0 else np.asarray(dist, np.float32)
    f = (H / 2.0) / math.tan(fov_v / 2.0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    X = (xx + 0.5 - W / 2.0) / np.float32(f) * d
    Y = -(yy + 0.5 - H / 2.0) / np.float32(f) * d
    Z = d
    def du(a):
        o = np.zeros_like(a); o[:, 1:-1] = 0.5 * (a[:, 2:] - a[:, :-2]); o[:, 0] = a[:, 1] - a[:, 0]; o[:, -1] = a[:, -1] - a[:, -2]; return o
    def dv(a):
        o = np.zeros_like(a); o[1:-1] = 0.5 * (a[2:] - a[:-2]); o[0] = a[1] - a[0]; o[-1] = a[-1] - a[-2]; return o
    ux, uy, uz = du(X), du(Y), du(Z)
    vx, vy, vz = dv(X), dv(Y), dv(Z)
    nx = uy * vz - uz * vy; ny = uz * vx - ux * vz; nz = ux * vy - uy * vx      # camera space (z forward)
    tz = -nz                                                                       # toward the viewer
    flip = tz < 0
    nx, ny, tz = np.where(flip, -nx, nx), np.where(flip, -ny, ny), np.where(flip, -tz, tz)
    ln = np.sqrt(nx * nx + ny * ny + tz * tz) + np.float32(1e-20)
    nx, ny, tz = nx / ln, ny / ln, tz / ln
    if to_ground_R is not None:
        R = np.asarray(to_ground_R, np.float32)
        nx, ny, tz = (R[0, 0] * nx + R[0, 1] * ny + R[0, 2] * tz, R[1, 0] * nx + R[1, 1] * ny + R[1, 2] * tz,
                      R[2, 0] * nx + R[2, 1] * ny + R[2, 2] * tz)
    tz = np.maximum(tz, np.float32(1e-3))
    p = (-nx / tz).astype(np.float32); q = (ny / tz).astype(np.float32)
    k = np.ones_like(p)
    if edges01 is not None:
        e = ndi.maximum_filter(np.asarray(edges01, np.float32), 3, mode="nearest")      # the differences reach 1 px across
        k = np.where(e > edge_cut, np.clip(1 - (e - edge_cut) / max(1 - edge_cut, 1e-3), 0, 1), 1).astype(np.float32)
    if sky01 is not None:
        k = k * (1 - np.clip(np.asarray(sky01, np.float32), 0, 1))
    p *= k; q *= k
    m = np.sqrt(p * p + q * q)
    s = np.where(m > max_slope, max_slope / np.maximum(m, 1e-12), 1).astype(np.float32)
    return (p * s).astype(np.float32), (q * s).astype(np.float32)


def highpass(p, q, sigma, wrap=False):
    return (p - blur(p, sigma, wrap)).astype(np.float32), (q - blur(q, sigma, wrap)).astype(np.float32)


def mean_slope(p, q):
    return float(np.sqrt(p.astype(np.float64) ** 2 + q.astype(np.float64) ** 2).mean())


def to_normal(p, q):
    x, y = -p, q
    inv = 1 / np.sqrt(x * x + y * y + 1)
    return np.stack([x * inv, y * inv, inv], -1).astype(np.float32)


# ------------------------------------------------------------------ the rubber score
def resize_area(a, nw, nh):
    """Filters.ResizeArea (shrinking): separable coverage-weighted averages."""
    a = np.asarray(a, np.float64)
    h, w = a.shape
    def axis(n_in, n_out):
        M = np.zeros((n_out, n_in))
        s = n_in / n_out
        for o in range(n_out):
            x0, x1 = o * s, (o + 1) * s
            for i in range(int(math.floor(x0)), min(int(math.ceil(x1)), n_in)):
                cov = min(x1, i + 1) - max(x0, i)
                if cov > 0:
                    M[o, i] = cov / s
        return M
    return (axis(h, nh) @ (a @ axis(w, nw).T)).astype(np.float32)


def lit(Y, nx, ny, nz, L, share):
    relief = (nx * L[0] + ny * L[1] + nz * L[2]) / max(L[2], 0.2)
    c = Y * (1 + (np.maximum(relief, 0) - 1) * share) + 0.95355 * np.clip(relief - 1, 0, 1) * 0.3 * share
    return np.clip(c, 0, 1)


def _shift(a, b, block):
    H, W = a.shape
    Ix = (np.roll(a, -1, 1) - np.roll(a, 1, 1)) / 2
    Iy = (np.roll(a, -1, 0) - np.roll(a, 1, 0)) / 2
    It = b - a
    hb, wb = H // block, W // block
    def bs(x):
        return x[:hb * block, :wb * block].reshape(hb, block, wb, block).sum((1, 3))
    mean = np.zeros_like(a)
    mean[:hb * block, :wb * block] = np.repeat(np.repeat(bs(a) / (block * block), block, 0), block, 1)
    F = [-Ix, -Iy, a - mean, np.ones_like(a)]
    M = np.zeros((hb, wb, 4, 4)); r = np.zeros((hb, wb, 4))
    for i in range(4):
        r[..., i] = bs(F[i] * It)
        for j in range(i, 4):
            M[..., i, j] = M[..., j, i] = bs(F[i] * F[j])
    ok = np.minimum(M[..., 0, 0], M[..., 1, 1]) > 1e-4
    if not ok.any():
        return 0.0
    sol = np.linalg.solve(M[ok] + np.eye(4) * 1e-9, r[ok][..., None])[..., 0]
    return float(np.hypot(sol[:, 0], sol[:, 1]).mean())


def rubber_shift(Y, n, painted_xy=(-0.5, 0.8), share=0.35, z=0.64, steps=12, block=8, work=640):
    """Mean shift (px per light step at `work` px wide) of the lit picture's pattern as a light sweeps 180 deg from
    the painted light's side at height z: the rubber sheet, with brightness changes not counted as motion."""
    H, W = Y.shape
    if W > work:
        nw, nh = work, max(1, int(round(H * work / W)))
        Y = resize_area(Y, nw, nh)
        nx, ny, nz = (resize_area(n[..., c], nw, nh) for c in range(3))
        ln = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9
        nx, ny, nz = nx / ln, ny / ln, nz / ln
    else:
        nx, ny, nz = n[..., 0], n[..., 1], n[..., 2]
    Y = np.asarray(Y, np.float64); nx, ny, nz = (np.asarray(v, np.float64) for v in (nx, ny, nz))
    a0 = math.atan2(painted_xy[1], painted_xy[0]); cz = math.sqrt(max(1 - z * z, 0))
    prev, tot = None, []
    for k in range(steps):
        a = a0 + math.pi * k / (steps - 1)
        cur = lit(Y, nx, ny, nz, (math.cos(a) * cz, math.sin(a) * cz, z), share)
        if prev is not None:
            tot.append(_shift(prev, cur, block))
        prev = cur
    return float(np.mean(tot))


# ------------------------------------------------------------------ a point light placed by scene depth
def depth_light_position(dist, fov_v, plane, u01, v01, height, circle, angle):
    """NormalVariants.DepthLightPosition. plane = (n, c) with n . P + c = 0 in camera space (x right, y up, z forward,
    camera on the + side), or None. Returns (x, y, z, distance of the ground point)."""
    H, W = dist.shape
    f = (H / 2.0) / math.tan(fov_v / 2.0)
    r = np.array([(u01 * W - W / 2.0) / f, -(v01 * H - H / 2.0) / f, 1.0])
    n = np.array([0.0, 0.0, -1.0]); C = None
    if plane is not None:
        n = np.asarray(plane[0], np.float64); c = float(plane[1])
        nr = float(n @ r)
        if nr < -1e-6 and -c / nr > 0:
            C = r * (-c / nr)
    if C is None:
        px, py = min(max(int(u01 * W), 0), W - 1), min(max(int(v01 * H), 0), H - 1)
        C = r * float(dist[py, px])
    D = float(np.linalg.norm(C))
    e1 = np.array([n[1], -n[0], 0.0]); la = np.linalg.norm(e1)
    e1 = np.array([1.0, 0.0, 0.0]) if la < 1e-9 else e1 / la
    e2 = np.cross(e1, n)
    P = C + circle * D * (math.cos(angle) * e1 + math.sin(angle) * e2) + height * D * n
    return np.array([P[0], P[1], P[2], D], np.float32)


def depth_light(img, n, dist, fov_v, sky01, light, reach, to_ground_R=None, neutral=None, light_rgb=(1, 1, 1), share=0.6,
                pool=0.9, exposure=1.0):
    """NormalVariants.DepthLight (before the 8-bit rounding): the Lit block with a point light in the scene."""
    H, W = dist.shape
    f = np.float32((H / 2.0) / math.tan(fov_v / 2.0))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = dist.astype(np.float32)
    vx = light[0] - (xx + 0.5 - W / 2) / f * d; vy = light[1] + (yy + 0.5 - H / 2) / f * d; vz = light[2] - d
    dl = np.sqrt(vx * vx + vy * vy + vz * vz) + np.float32(1e-20)
    L = np.stack([vx / dl, vy / dl, -vz / dl], -1)
    if to_ground_R is not None:
        L = L @ np.asarray(to_ground_R, np.float32).T
    neu = L @ np.asarray(neutral, np.float32) if neutral is not None else L[..., 2]
    ndl = (np.asarray(n, np.float32) * L).sum(-1)
    relief = ndl / np.maximum(neu, 0.2)
    att = 1 / (1 + (dl / max(reach * float(light[3]), 1e-6)) ** 2)
    if sky01 is not None:
        att = att * (1 - np.clip(sky01, 0, 1))
    sh = share * att
    k = 1 + (np.maximum(relief, 0) - 1) * sh
    hi = 0.3 * sh * np.clip(relief - 1, 0, 1); po = pool * att * np.maximum(ndl, 0)
    base = np.full((H, W, 3), 0.36, np.float32) if img is None else np.asarray(img, np.float32)[..., :3]
    lc = np.asarray(light_rgb, np.float32)
    c = np.clip(base * k[..., None] + lc * hi[..., None] + base * lc * po[..., None], 0, 1)
    if exposure != 1.0:
        lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) * exposure
        lin = np.clip(lin, 0, 1)
        c = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return c.astype(np.float32)
