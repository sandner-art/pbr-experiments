"""The rubber sheet, measured on the generator's own normal maps and on alternatives.

Builds on rubber_preview.py (the user's model of the Backdrop's Lit block: relief = n.L / max(L.z, 0.2),
c *= 1 + (max(relief, 0) - 1) * share). To first order in the slopes (p, q) = grad h, that is

    Y' = Y * (1 - share * (grad h . l)),   l = L_xy / L_z

and when the slopes follow the picture's own gradient, grad h = k grad Y (an emboss: luminance used as height),

    Y' = Y - share * k * Y * (grad Y . l)  ~=  Y(x - d),   d = share * k * Y * l

so the lit picture is the picture shifted by d, which turns with the light: the rubber sheet. Slopes from real
geometry have no such component on flat painted areas; slopes from shading (brightness ~ the slope facing the
painted light) change the contrast, not the position. The study measures each normal source:

    slide        the user's measure: block Lucas-Kanade flow per light step on the flat ground (8 px blocks), px
    broad slide  the same on the frames blurred by 3 px with 16 px blocks: the shift of the painted shapes
    visibility   RMS luminance change per step on the flat ground
    error        mean angle to the true normals (on the procedural set, at the best strength)

Sources: true geometry, the fallback's luminance normals, the network alone, the shipped pipeline (network + the
hybrid's luminance detail), the shipped one decorrelated (the part of its slopes that follows the picture's
gradient removed, locally), and a depth-like macro shape plus decorrelated detail.

    python rubber/rubber_study.py                     # the user's scene + 150 procedural test images
"""
import os, sys, json, math, time
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)

from methods import slopes_to_normal, normal_to_slopes, grad, robust_clip
from evaluate import NetRunner, ang_err, best_strength
from evaluate_props import base_estimates

LUMA = np.array([0.299, 0.587, 0.114])


# ------------------------------------------------------------------ lighting and the measure (vectorised)
def lit(Y, n, L, share):
    relief = (n @ L) / max(L[2], 0.2)
    c = Y * (1 + (np.maximum(relief, 0) - 1) * share) + 0.95355 * np.clip(relief - 1, 0, 1) * 0.3 * share
    return np.clip(c, 0, 1)


def light_at(angle, z, painted_xy):
    a = math.atan2(painted_xy[1], painted_xy[0]) + angle
    c = math.sqrt(max(1 - z * z, 0))
    return np.array([math.cos(a) * c, math.sin(a) * c, z])


def _lk(a, b, flat, block, gain=False):
    """Mean block Lucas-Kanade flow magnitude between frames a and b over blocks that are >= 98 % flat. With gain,
    each block may also change its brightness (It = -(Ix u + Iy v) + g I + o): a light that brightens or darkens a
    block is then not read as motion, only a shift of its pattern is."""
    H, W = a.shape
    Ix = (np.roll(a, -1, 1) - np.roll(a, 1, 1)) / 2
    Iy = (np.roll(a, -1, 0) - np.roll(a, 1, 0)) / 2
    It = b - a
    hb, wb = H // block, W // block
    def bs(x):
        return x[:hb * block, :wb * block].reshape(hb, block, wb, block).sum((1, 3))
    fl = bs(flat.astype(np.float64)) >= block * block * 0.98
    if not gain:
        ixx, iyy, ixy, ixt, iyt = bs(Ix * Ix), bs(Iy * Iy), bs(Ix * Iy), bs(Ix * It), bs(Iy * It)
        det = ixx * iyy - ixy * ixy
        ok = fl & (det > 1e-6) & (np.minimum(ixx, iyy) > 1e-4)
        if not ok.any():
            return float("nan"), 0
        u = -(iyy * ixt - ixy * iyt) / np.where(ok, det, 1)
        v = -(ixx * iyt - ixy * ixt) / np.where(ok, det, 1)
        return float(np.hypot(u, v)[ok].mean()), int(ok.sum())
    F = [-Ix, -Iy, a - _block_mean(a, block), np.ones_like(a)]
    M = np.zeros((hb, wb, 4, 4)); r = np.zeros((hb, wb, 4))
    for i in range(4):
        r[..., i] = bs(F[i] * It)
        for j in range(i, 4):
            M[..., i, j] = M[..., j, i] = bs(F[i] * F[j])
    ok = fl & (np.minimum(M[..., 0, 0], M[..., 1, 1]) > 1e-4)
    if not ok.any():
        return float("nan"), 0
    Mk = M[ok] + np.eye(4) * 1e-9
    sol = np.linalg.solve(Mk, r[ok][..., None])[..., 0]
    return float(np.hypot(sol[:, 0], sol[:, 1]).mean()), int(ok.sum())


def _block_mean(a, block):
    H, W = a.shape
    hb, wb = H // block, W // block
    m = a[:hb * block, :wb * block].reshape(hb, block, wb, block).mean((1, 3))
    out = np.zeros_like(a)
    out[:hb * block, :wb * block] = np.repeat(np.repeat(m, block, 0), block, 1)
    return out


def sweep(Y, n, flat, painted_xy, share=0.35, z=0.64, steps=12):
    frames = [lit(Y, n, light_at(math.pi * k / (steps - 1), z, painted_xy), share) for k in range(steps)]
    slide, broad, shift, vis = [], [], [], []
    for a, b in zip(frames[:-1], frames[1:]):
        slide.append(_lk(a, b, flat, 8)[0])
        shift.append(_lk(a, b, flat, 8, gain=True)[0])
        broad.append(_lk(ndi.gaussian_filter(a, 3), ndi.gaussian_filter(b, 3), flat, 16, gain=True)[0])
        vis.append(math.sqrt(((b - a)[flat] ** 2).mean()) if flat.any() else float("nan"))
    return dict(slide=float(np.nanmean(slide)), shift=float(np.nanmean(shift)), broad=float(np.nanmean(broad)),
                vis=float(np.nanmean(vis)))


def emboss_fraction(p, q, Y, scales=(1.5, 4.0, 12.0), mask=None):
    """How much of the slopes follows the picture's own gradient: the squared correlation between the slope field and
    the luminance gradient, the best over the guide scales (1 = luminance as height, ~0 = unrelated)."""
    best = 0.0
    m = np.ones_like(p, bool) if mask is None else mask
    for sg in scales:
        gx, gy = grad(ndi.gaussian_filter(Y, sg))
        num = (p * gx + q * gy)[m].sum()
        den = math.sqrt((p * p + q * q)[m].sum() * (gx * gx + gy * gy)[m].sum()) + 1e-12
        best = max(best, (num / den) ** 2)
    return float(best)


# ------------------------------------------------------------------ normal sources and the fix
def slopes_of(n):
    p, q = normal_to_slopes(n)            # p = -nx/nz, q = ny/nz: dz/dcol, dz/drow
    return p.astype(np.float64), q.astype(np.float64)


def normal_of(p, q):
    return slopes_to_normal(p.astype(np.float32), q.astype(np.float32)).astype(np.float64)


def rms(p, q, mask=None):
    m = np.sqrt(p * p + q * q)
    return float(np.sqrt((m[mask] ** 2).mean() if mask is not None else (m ** 2).mean()))


def decorrelate(p, q, Y, sigma_g=1.5, sigma_w=6.0, amount=1.0, scales=(1.5, 4.0)):
    """Remove the part of the slopes that follows the picture's own gradient (the emboss that slides under a moving
    light): at each guide scale, beta = local <s . g> / <g . g> (a Gaussian window), s -= amount * beta * g.
    The guide g is the gradient of the luminance blurred at that scale, the same way the fallback and the hybrid's
    detail make their slopes."""
    p, q = p.copy(), q.copy()
    for sg in scales:
        gx, gy = grad(ndi.gaussian_filter(Y, sg))
        # slopes in the same orientation as height gradients (q = dz/drow): the guide too
        num = ndi.gaussian_filter(p * gx + q * gy, sigma_w)
        den = ndi.gaussian_filter(gx * gx + gy * gy, sigma_w) + 1e-9
        beta = num / den
        p -= amount * beta * gx
        q -= amount * beta * gy
    return p, q


def highpass(p, q, sigma):
    return p - ndi.gaussian_filter(p, sigma), q - ndi.gaussian_filter(q, sigma)


def lum_slopes(Y, sigma=1.5):
    h = ndi.gaussian_filter(Y, sigma)
    h = (h - h.min()) / max(h.max() - h.min(), 1e-6)
    return grad(h)


def candidates(img, Y, net, macro_height=None):
    """dict name -> (p, q) for one picture (unscaled)."""
    n_nn, _, _ = net(img)
    B = base_estimates(img, net)
    out = {}
    out["luminance (fallback)"] = lum_slopes(Y)
    out["network alone"] = robust_clip(*normal_to_slopes(n_nn))
    out["shipped _normal (network + luminance detail)"] = (B["p"], B["q"])
    out["shipped, decorrelated"] = decorrelate(B["p"], B["q"], Y)
    out["network alone, decorrelated"] = decorrelate(*out["network alone"], Y)
    if macro_height is not None:
        mp, mq = grad(macro_height)
        dp, dq = highpass(*out["shipped, decorrelated"], 6.0)
        s = rms(mp, mq) / max(rms(dp, dq), 1e-9)
        out["depth macro + decorrelated detail"] = (mp + 0.5 * s * dp, mq + 0.5 * s * dq)
    return {k: (np.asarray(v[0], np.float64), np.asarray(v[1], np.float64)) for k, v in out.items()}


# ------------------------------------------------------------------ 1. the user's scene
def user_scene(net):
    import rubber_preview as RP
    art = RP.ART.astype(np.float32)
    Y = RP.luminance(RP.ART)
    pt, qt = slopes_of(RP.N_TRUE.astype(np.float32))
    on = RP.height > 0.05
    target = rms(pt, qt, on)
    painted = RP.L_PAINT[:2]
    C = {"true geometry": (pt, qt)}
    C.update(candidates(art, Y, net, macro_height=ndi.gaussian_filter(RP.height, 6.0) * RP.HEIGHT_PX))
    rows = {}
    for name, (p, q) in C.items():
        k = target / max(rms(p, q, on), 1e-9)                 # the user's fair comparison: slope RMS on the boulders
        n = normal_of(p * k, q * k)
        s = sweep(Y, n, RP.FLAT, painted)
        s["error_boulders_deg"] = float(ang_err(n, RP.N_TRUE)[on].mean())
        rows[name] = s
    # the theory: predicted shift of the broad shading for the luminance normals vs the brightest point's travel
    return rows


# ------------------------------------------------------------------ 2. the procedural test set (true normals)
def flat_mask(h, frac=0.35, block=8):
    gx, gy = np.gradient(ndi.gaussian_filter(h.astype(np.float64), 1.0))
    s = np.hypot(gx, gy)
    H, W = h.shape
    hb, wb = H // block, W // block
    bm = s[:hb * block, :wb * block].reshape(hb, block, wb, block).mean((1, 3))
    cut = np.quantile(bm, frac)
    m = np.zeros_like(h, bool)
    m[:hb * block, :wb * block] = np.repeat(np.repeat(bm <= cut, block, 0), block, 1)
    return m


def procedural(net, limit=150):
    from data import Shards
    ts = Shards(os.path.join(ROOT, "data/props/test/shard_*"), limit=limit)
    acc = {}
    t0 = time.time()
    for j in range(len(ts)):
        s = ts.sample(j)
        img, h, nt = s["render"], s["height"].astype(np.float64), s["normal"]
        Y = (img[..., :3] @ LUMA).astype(np.float64)
        flat = flat_mask(h)
        pt, qt = slopes_of(nt)
        target = rms(pt, qt)
        az = math.radians(s["meta"]["az"])
        painted = (math.cos(az), math.sin(az))
        W = h.shape[1]
        C = {"true geometry": (pt, qt)}
        C.update(candidates(img, Y, net, macro_height=ndi.gaussian_filter(h, W / 32.0)))
        for name, (p, q) in C.items():
            k = target / max(rms(p, q), 1e-9)
            n = normal_of(p * k, q * k)
            r = sweep(Y, n, flat, painted)
            kb = best_strength(p.astype(np.float32), q.astype(np.float32), nt)
            r["error_deg"] = float(ang_err(slopes_to_normal(p.astype(np.float32), q.astype(np.float32), kb), nt).mean())
            for key, v in r.items():
                acc.setdefault(name, {}).setdefault(key, []).append(v)
        if (j + 1) % 25 == 0:
            print(f"  {j + 1}/{len(ts)} images, {(time.time() - t0) / (j + 1):.1f} s each", flush=True)
    return {name: {k: float(np.nanmean(v)) for k, v in d.items()} for name, d in acc.items()}


def table(rows, cols):
    names = list(rows)
    w = max(len(n) for n in names)
    head = f"{'source':<{w}} " + " ".join(f"{c:>14}" for c in cols)
    lines = [head]
    for n in names:
        lines.append(f"{n:<{w}} " + " ".join(f"{rows[n].get(c, float('nan')):14.4f}" for c in cols))
    return "\n".join(lines)


if __name__ == "__main__":
    net = NetRunner(os.path.join(ROOT, "models/pbr_net_v3.onnx"))
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    print("1. the user's scene (boulders on flat painted ground), strengths matched to the true slope RMS on the boulders")
    U = user_scene(net)
    print(table(U, ["slide", "broad", "vis", "error_boulders_deg"]))
    print(f"\n2. {limit} procedural test images (true normals), strengths matched to the true slope RMS")
    P = procedural(net, limit)
    print(table(P, ["slide", "broad", "vis", "error_deg"]))
    out = os.path.join(ROOT, "results/rubber")
    os.makedirs(out, exist_ok=True)
    json.dump(dict(user_scene=U, procedural=P), open(os.path.join(out, "rubber_study.json"), "w"), indent=1)
