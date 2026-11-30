"""Scene depth for the texture-map tool: the Python reference of the Unity package's DepthTools.cs (parity-tested).

Depth from a depth model (Depth Anything 3 gives depth, larger = farther, plus a sky score; DA2 / MiDaS give inverse
depth) is turned into nearness (parallax), distance (fog), sky, the ground plane with the height above it (low fog,
water), occlusion edges, and the broad shape it adds to the relief's slopes. Arrays are (row, col), row 0 = top."""
import numpy as np
from scipy import ndimage as ndi

from methods import grad
from props import pos_norm, smooth32

SKY_THRESHOLD = 0.3
TOP_DOWN_DEG = 25.0
SNAP_DEG = 5.0          # below this the fitted tilt is relief, not camera: plane square to the view


def norm_robust(a, lo=1.0, hi=99.0):
    a = np.asarray(a, np.float32)
    l, h = np.percentile(a, lo), np.percentile(a, hi)
    return np.clip((a - l) / max(h - l, 1e-9), 0, 1).astype(np.float32)


def prepare(value, larger_is_farther, sky=None, fov_v=0.0, fallback_fov_deg=60.0):
    """value at the map's resolution. Returns a dict: near01, dist (depth models), dist01, sky01, fov_v."""
    v = np.asarray(value, np.float32).copy()
    ok = np.radians(10.0) <= fov_v <= np.radians(150.0)          # a model's field of view outside this is not believed
    out = dict(fov_v=float(fov_v) if ok else np.radians(min(150.0, max(10.0, fallback_fov_deg))),
               larger_is_farther=larger_is_farther, sky01=None, dist=None)
    if sky is not None:
        sky = np.asarray(sky, np.float32)
        out["sky01"] = smooth32(0.2, 0.4, sky)
    if larger_is_farther:
        if sky is not None:
            is_sky = ~(sky < SKY_THRESHOLD)
            if is_sky.sum() > 10 and (~is_sky).sum() > 10:
                v[is_sky] = np.percentile(v[~is_sky], 99)
        floor = max(1e-6, float(np.percentile(v, 50)) * 1e-4)
        v = np.maximum(v, np.float32(floor)).astype(np.float32)
        out["dist"] = v
        out["near01"] = norm_robust((1.0 / v).astype(np.float32))
        out["near_range"] = (float(np.percentile(1.0 / v, 1.0)), float(np.percentile(1.0 / v, 99.0)))   # what near01 0 and 1 stand for
        out["dist01"] = norm_robust(v)
        out["dist_range"] = (float(np.percentile(v, 1.0)), float(np.percentile(v, 99.0)))   # what dist01 0 and 1 stand for
    else:
        out["near01"] = norm_robust(v)
        out["dist01"] = (1 - out["near01"]).astype(np.float32)
    return out


def hash_u32(x, y, seed):
    h = (int(x) * 374761393 + int(y) * 668265263 + int(seed) * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return h ^ (h >> 16)


def unproject(u, v, d, fx, cx, cy):
    return (u - cx) / fx * d, -(v - cy) / fx * d, d


def fit_ground(scene, seed=7, iterations=256, mode="auto"):
    """Deterministic RANSAC plane through the scene's 3D points (see DepthTools.FitGround); adds the plane, its tilt
    and ground01 (height above it / its 99th percentile; top-down: signed, robust 1..99 %, the plane at
    ground_level01; sky = 1) to the scene dict. Returns False without depth."""
    dist = scene.get("dist")
    if dist is None:
        return False
    H, W = dist.shape
    sky01 = scene.get("sky01")
    fx = (H / 2.0) / np.tan(scene["fov_v"] / 2.0); cx, cy = W / 2.0, H / 2.0
    step = max(1, int(round(max(W, H) / 192.0)))
    ys, xs = np.mgrid[step // 2:H:step, step // 2:W:step]
    ys, xs = ys.ravel(), xs.ravel()
    if sky01 is not None:
        keep = sky01[ys, xs] < 0.5
        ys, xs = ys[keep], xs[keep]
    d = dist[ys, xs].astype(np.float64)
    X, Y, Z = unproject(xs + 0.5, ys + 0.5, d, fx, cx, cy)
    P = np.stack([X, Y, Z], 1)
    m = len(P)
    scene["samples"] = m
    if m < 16:
        return False
    tau = 0.02 * np.sort(Z)[m // 2]
    best, plane = -1, None
    for it in range(iterations):
        a, b, c = (hash_u32(it, k, seed) % m for k in (1, 2, 3))
        if a == b or b == c or a == c:
            continue
        nrm = np.cross(P[b] - P[a], P[c] - P[a])
        ln = np.sqrt((nrm * nrm).sum())
        if ln < 1e-12:
            continue
        nrm = nrm / ln
        cc = -(nrm @ P[a])
        cnt = int((np.abs(P @ nrm + cc) < tau).sum())
        if cnt > best:
            best, plane = cnt, (nrm, cc)
    if best < 3:
        return False
    nrm, cc = plane
    for _ in range(2):
        inl = np.abs(P @ nrm + cc) < tau
        if inl.sum() < 3:
            break
        Q = P[inl]
        mu = Q.mean(0)
        C = (Q - mu).T @ (Q - mu)
        w, V = np.linalg.eigh(C)
        nrm = V[:, int(np.argmin(w))]
        nrm = nrm / np.linalg.norm(nrm)
        cc = -(nrm @ mu)
        best = int(inl.sum())
    if cc < 0:
        nrm, cc = -nrm, -cc
    scene.update(plane=(nrm, cc), inliers=best, tilt_deg=float(np.degrees(np.arccos(min(1.0, abs(nrm[2]))))))
    scene["top_down"] = scene["tilt_deg"] < TOP_DOWN_DEG
    scene["snapped"] = scene["tilt_deg"] < SNAP_DEG
    if scene["snapped"]:
        inl = np.abs(P @ nrm + cc) < tau
        nrm, cc = np.array([0.0, 0.0, -1.0]), float(P[inl, 2].sum() / inl.sum()) if inl.any() else float(np.sort(Z)[m // 2])
        scene["plane"] = (nrm, cc)
    yy, xx = np.mgrid[0:H, 0:W]
    Xf, Yf, Zf = unproject(xx + 0.5, yy + 0.5, dist.astype(np.float64), fx, cx, cy)
    h = (nrm[0] * Xf + nrm[1] * Yf + nrm[2] * Zf + cc).astype(np.float32)
    # "local": height above a smooth lower envelope of the height field, so a smooth depth error that bends the whole
    # ground cancels out (big hills flatten); "plane": above the fitted plane; "auto": plane for top-down art,
    # local for perspective scenes
    scene["ground_local"] = mode == "local" or (mode == "auto" and not scene["top_down"])
    if scene["ground_local"]:
        sky_m = (sky01 >= 0.5) if sky01 is not None else np.zeros_like(h, bool)
        fill = np.where(sky_m, h[~sky_m].max() if (~sky_m).any() else 0, h).astype(np.float32)
        size = 2 * (max(W, H) // 16) + 1
        env = ndi.maximum_filter(ndi.minimum_filter(fill, size=size, mode="nearest"), size=size, mode="nearest")
        env = ndi.gaussian_filter(env, size / 4.0, mode="reflect", truncate=4.0)
        h = (h - env).astype(np.float32)
    land = h[sky01 < 0.5] if sky01 is not None else h.ravel()
    # top-down: signed (recesses below the board keep their order); perspective: clipped at the ground, where below
    # it is mostly depth error at distance
    lo = min(0.0, float(np.percentile(land, 1))) if scene["top_down"] and land.size > 16 else 0.0
    hi = float(np.percentile(land, 99)) if land.size > 16 else 1.0
    span = max(hi - lo, 1e-9)
    scene["ground_level01"] = -lo / span
    g = np.clip((h - np.float32(lo)) / np.float32(span), 0, 1)
    if sky01 is not None:
        g = np.maximum(g, sky01)
    scene["ground01"] = g.astype(np.float32)
    return True


def edges(scene, wrap=False):
    if scene.get("dist") is not None:
        l = np.log(scene["dist"]).astype(np.float32)
    else:
        l = np.log(np.float32(1.02) - scene["near01"]).astype(np.float32)
    gc, gr = grad(ndi.gaussian_filter(l, 1.0, mode="wrap" if wrap else "reflect"), mode="wrap" if wrap else "reflect")
    g = np.sqrt(gc * gc + gr * gr).astype(np.float32)
    # a step, not a slope: a ground seen in perspective has a log depth that changes faster toward the horizon, smoothly;
    # an occlusion edge is a spike well above its neighbourhood's level
    H, W = g.shape
    local = ndi.gaussian_filter(g, max(4.0, max(W, H) / 128.0), mode="wrap" if wrap else "reflect", truncate=4.0)
    floor = np.float32(0.05) * np.float32(np.percentile(g, 99)) + np.float32(1e-12)
    r = g / (local + np.float32(1e-12))
    return (np.clip((r - 1.5) / 2, 0, 1) * np.minimum(g / floor, 1)).astype(np.float32)


def height_slopes(z):
    """Poisson.HeightSlopes (non-wrap): central differences, one-sided at the borders."""
    z = z.astype(np.float32)
    p = np.zeros_like(z); q = np.zeros_like(z)
    p[:, 1:-1] = 0.5 * (z[:, 2:] - z[:, :-2]); p[:, 0] = z[:, 1] - z[:, 0]; p[:, -1] = z[:, -1] - z[:, -2]
    q[1:-1] = 0.5 * (z[2:] - z[:-2]); q[0] = z[1] - z[0]; q[-1] = z[-1] - z[-2]
    return p, q


def shape_from_depth(p, q, height_like, amount):
    """Replace the slopes' low band (sigma = longest side / 48) with the depth's, at the same energy. Returns
    (p, q, scale) or (p, q, 0) when skipped."""
    if amount <= 0:
        return p, q, 0.0
    H, W = p.shape
    pd, qd = height_slopes(height_like)
    s_ = max(W, H) / 48.0
    lp, lq = ndi.gaussian_filter(p, s_, mode="reflect"), ndi.gaussian_filter(q, s_, mode="reflect")
    ld, le = ndi.gaussian_filter(pd, s_, mode="reflect"), ndi.gaussian_filter(qd, s_, mode="reflect")
    dot = float((lp.astype(np.float64) * ld + lq.astype(np.float64) * le).sum())
    ee = float((lp.astype(np.float64) ** 2 + lq.astype(np.float64) ** 2).sum())
    dd = float((ld.astype(np.float64) ** 2 + le.astype(np.float64) ** 2).sum())
    if not dd > 1e-20 or not dot > 0:
        return p, q, 0.0
    s = np.float32(np.sqrt(ee / dd))
    a = np.float32(min(1.0, amount))
    return (p + a * (s * ld - lp)).astype(np.float32), (q + a * (s * le - lq)).astype(np.float32), float(s)


def fog_low(height01, level=0.35, feather=0.2):
    """Extras.Mask(FogLow) on any height-like map (1 = high): fog below level, soft by feather."""
    H, W = height01.shape
    zs = ndi.gaussian_filter(height01, max(W, H) / 128.0, mode="reflect")
    a, b = level + feather, level - feather
    t = np.clip((zs - a) / (b - a), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)
