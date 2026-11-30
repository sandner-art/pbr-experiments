"""
Classical image -> normal / height / albedo / AO / glow methods.

Every normal method returns slopes (p, q) of a pseudo-height in pixel units,
p = dh/dcol, q = dh/drow. Strength k scales them; slopes_to_normal() builds an
OpenGL tangent-space normal map.
"""
import numpy as np
import cv2
from scipy import ndimage as ndi

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def srgb_to_lin(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def slopes_to_normal(p, q, k=1.0):
    n = np.stack([-k * p, k * q, np.ones_like(p)], -1)
    return (n / np.linalg.norm(n, axis=-1, keepdims=True)).astype(np.float32)


def normal_to_slopes(n):
    nz = np.clip(n[..., 2], 1e-3, None)
    return -n[..., 0] / nz, n[..., 1] / nz


def grad(a, mode="reflect"):
    gc = ndi.sobel(a, 1, mode=mode) / 8.0
    gr = ndi.sobel(a, 0, mode=mode) / 8.0
    return gc, gr


# ----------------------------------------------------------------------------
# standard tools
# ----------------------------------------------------------------------------
def baseline_sobel(img):
    """NVIDIA-plugin / GIMP style: grey value == height, Sobel slopes."""
    L = img[..., :3] @ LUMA
    return grad(L)


def baseline_multiscale(img, sigmas=(0, 1, 2, 4, 8), weights=None):
    """CrazyBump / Materialize style: sum of slopes of several blur levels."""
    L = img[..., :3] @ LUMA
    weights = weights or [1.0] * len(sigmas)
    p = np.zeros_like(L)
    q = np.zeros_like(L)
    for s, w in zip(sigmas, weights):
        Ls = ndi.gaussian_filter(L, s) if s > 0 else L
        a, b = grad(Ls)
        p += w * a
        q += w * b
    return p / sum(weights), q / sum(weights)


# ----------------------------------------------------------------------------
# enhanced classical pieces
# ----------------------------------------------------------------------------
def delight_log(img, sigma_frac=1 / 16):
    """Log luminance with low-frequency illumination (pools, vignette) removed."""
    lin = srgb_to_lin(img[..., :3])
    Y = lin @ LUMA
    l = np.log(Y + 1e-3)
    s = max(img.shape[:2]) * sigma_frac
    illum = ndi.gaussian_filter(l, s, mode="reflect")
    return l - illum, illum


def chroma_weight(img, tau=0.02, sigma=1.0):
    """~0 where chromaticity changes sharply (paint edges), ~1 elsewhere."""
    lin = srgb_to_lin(img[..., :3]) + 1e-3
    c = lin / lin.sum(-1, keepdims=True)
    g = 0
    for ch in range(2):
        a, b = grad(ndi.gaussian_filter(c[..., ch], sigma))
        g = g + a * a + b * b
    return 1.0 / (1.0 + g / tau ** 2)


SCALES = (0.7, 1.5, 3, 6, 12)


def multiscale_feats(l):
    """Slopes of l blurred at several scales (stack along last axis)."""
    P, Q = [], []
    for s in SCALES:
        a, b = grad(ndi.gaussian_filter(l, s))
        P.append(a)
        Q.append(b)
    return np.stack(P, -1), np.stack(Q, -1)


def frankot_chellappa(p, q):
    """Least-squares integrable height from slopes (periodic, FFT)."""
    H, W = p.shape
    # mirror-pad to make the domain periodic without seams
    P = np.block([[p, -p[:, ::-1]], [p[::-1, :], -p[::-1, ::-1]]])
    Q = np.block([[q, q[:, ::-1]], [-q[::-1, :], -q[::-1, ::-1]]])
    wy = np.fft.fftfreq(2 * H)[:, None] * 2 * np.pi
    wx = np.fft.fftfreq(2 * W)[None, :] * 2 * np.pi
    # use the spectral response of the central difference to stay consistent
    sx, sy = np.sin(wx), np.sin(wy)
    denom = sx ** 2 + sy ** 2
    dead = denom < 1e-8            # DC and Nyquist modes are unconstrained
    Z = (-1j * sx * np.fft.fft2(P) - 1j * sy * np.fft.fft2(Q)) / np.where(dead, 1, denom)
    Z[dead] = 0
    z = np.real(np.fft.ifft2(Z))[:H, :W]
    return (z - z.mean()).astype(np.float32)


def height_slopes(z):
    gc = (np.roll(z, -1, 1) - np.roll(z, 1, 1)) * 0.5
    gr = (np.roll(z, -1, 0) - np.roll(z, 1, 0)) * 0.5
    gc[:, 0] = z[:, 1] - z[:, 0]
    gc[:, -1] = z[:, -1] - z[:, -2]
    gr[0] = z[1] - z[0]
    gr[-1] = z[-1] - z[-2]
    return gc, gr


class ClassicPlus:
    """Delight -> chroma-edge suppression -> fitted multi-scale slopes -> Poisson."""

    def __init__(self, weights=None, use_chroma=True, integrate=True, sigma_frac=1 / 16, tau=0.02):
        self.w = np.ones(len(SCALES)) / len(SCALES) if weights is None else np.asarray(weights)
        self.use_chroma, self.integrate = use_chroma, integrate
        self.sigma_frac, self.tau = sigma_frac, tau

    def feats(self, img):
        l, _ = delight_log(img, self.sigma_frac)
        P, Q = multiscale_feats(l)
        if self.use_chroma:
            w = chroma_weight(img, self.tau)[..., None]
            P, Q = P * w, Q * w
        return P, Q

    def fit(self, imgs, gt_p, gt_q, n_pix=20000, seed=0):
        """Least-squares weights mapping per-scale slopes to true slopes."""
        rng = np.random.default_rng(seed)
        A, y = [], []
        for img, tp, tq in zip(imgs, gt_p, gt_q):
            P, Q = self.feats(img)
            idx = rng.integers(0, P.shape[0] * P.shape[1], n_pix // len(imgs) + 1)
            A += [P.reshape(-1, len(SCALES))[idx], Q.reshape(-1, len(SCALES))[idx]]
            y += [tp.reshape(-1)[idx], tq.reshape(-1)[idx]]
        A, y = np.concatenate(A), np.concatenate(y)
        lam = 1e-3 * np.trace(A.T @ A) / A.shape[1]
        self.w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)
        return self.w

    def __call__(self, img):
        P, Q = self.feats(img)
        p, q = P @ self.w, Q @ self.w
        if self.integrate:
            z = frankot_chellappa(p, q)
            p, q = height_slopes(z)
        return p, q


# ----------------------------------------------------------------------------
# albedo, AO, cavity, glow
# ----------------------------------------------------------------------------
def albedo_retinex(img, sigma_frac=1 / 16, ao=None):
    """Divide out low-frequency illumination (and optionally AO)."""
    lin = srgb_to_lin(img[..., :3])
    Y = lin @ LUMA + 1e-3
    s = max(img.shape[:2]) * sigma_frac
    illum = np.exp(ndi.gaussian_filter(np.log(Y), s))
    a = lin / illum[..., None]
    if ao is not None:
        a = a / np.clip(ao, 0.3, 1)[..., None]
    a = a / (np.percentile(a @ LUMA, 99) + 1e-6) * 0.8
    return lin_to_srgb(a).astype(np.float32)


def ao_from_height(z, radii=(1, 2, 4, 8, 16, 32), dirs=8, strength=1.0):
    acc = np.zeros(z.shape, np.float32)
    for k in range(dirs):
        a = 2 * np.pi * k / dirs
        hor = np.zeros(z.shape, np.float32)
        for r in radii:
            dc, dr = np.cos(a) * r, -np.sin(a) * r
            zs = ndi.shift(z, (-dr, -dc), order=1, mode="nearest")
            hor = np.maximum(hor, np.arctan2(zs - z, r))
        acc += np.sin(hor)
    return np.clip(1 - strength * acc / dirs, 0, 1).astype(np.float32)


def cavity_curvature(z, sigma=1.5):
    lap = ndi.gaussian_laplace(z, sigma)
    return lap


def glow_mask(img, sat_min=0.25, lum_k=3.0):
    """Small, locally very bright and/or saturated blobs -> emissive mask."""
    lin = srgb_to_lin(img[..., :3])
    Y = lin @ LUMA
    local = ndi.gaussian_filter(Y, 6) + 1e-4
    ratio = Y / local
    mx, mn = lin.max(-1), lin.min(-1)
    sat = (mx - mn) / (mx + 1e-4)
    peak = (ratio > lum_k) & (Y > np.percentile(Y, 97))
    m = peak.astype(np.float32) * np.clip(0.5 + sat, 0, 1)
    m = np.maximum(m, ndi.gaussian_filter(m, 1.0) * 1.5)
    return np.clip(m, 0, 1)


# ----------------------------------------------------------------------------
# shading-aware classical: estimate light axis, integrate shading along it
# ----------------------------------------------------------------------------
def light_axis(l, lo=1.0, hi=4.0):
    """Light tilt axis from anisotropy of the shading's directional derivatives.

    For a roughly isotropic surface lit from tilt t, the variance of the
    directional derivative of the shading peaks along t (cos^2 law), so the
    main eigenvector of the global structure tensor gives the light AXIS.
    Returns (angle in image coords (col,row), confidence 0..1).
    """
    b = ndi.gaussian_filter(l, lo) - ndi.gaussian_filter(l, hi)
    gc, gr = grad(b)
    T = np.array([[np.mean(gc * gc), np.mean(gc * gr)], [np.mean(gc * gr), np.mean(gr * gr)]])
    w, v = np.linalg.eigh(T)
    u = v[:, 1]
    conf = (w[1] - w[0]) / (w[1] + w[0] + 1e-12)
    return float(np.arctan2(u[1], u[0])), float(conf)


def shading_to_height(S, theta, eps=0.05, delta=1e-3):
    """Pentland-style linear shape from shading: S ~ -d h / d u, Wiener-inverted."""
    H, W = S.shape
    P = np.block([[S, S[:, ::-1]], [S[::-1, :], S[::-1, ::-1]]])
    wy = np.fft.fftfreq(2 * H)[:, None] * 2 * np.pi
    wx = np.fft.fftfreq(2 * W)[None, :] * 2 * np.pi
    sx, sy = np.sin(wx), np.sin(wy)
    a = sx * np.cos(theta) + sy * np.sin(theta)
    Z = 1j * a * np.fft.fft2(P) / (a * a + eps * (sx * sx + sy * sy) + delta)
    Z[0, 0] = 0
    z = np.real(np.fft.ifft2(Z))[:H, :W]
    return (z - z.mean()).astype(np.float32)


class ShadingAware(ClassicPlus):
    """ClassicPlus features + shading-integrated height along the estimated light axis.

    The convex/concave (sign) ambiguity of shape-from-shading is resolved with the
    cavity cue: dark == deep, which holds for ambient/AO light regardless of direction.
    """

    def feats(self, img):
        l, _ = delight_log(img, self.sigma_frac)
        P, Q = multiscale_feats(l)
        w = chroma_weight(img, self.tau)[..., None] if self.use_chroma else 1.0
        theta, conf = light_axis(l)
        z = shading_to_height(l, theta)
        band = lambda a: ndi.gaussian_filter(a, 2) - ndi.gaussian_filter(a, 12)
        if np.mean(band(z) * band(l)) < 0:
            z = -z
        ps, qs = height_slopes(z)
        Ps, Qs = multiscale_feats(z)
        self.last = dict(theta=theta, conf=conf, z=z)
        P = np.concatenate([P * w, ps[..., None] * conf, Ps[..., :3] * conf], -1)
        Q = np.concatenate([Q * w, qs[..., None] * conf, Qs[..., :3] * conf], -1)
        return P, Q

    def fit(self, imgs, gt_p, gt_q, n_pix=40000, seed=0):
        rng = np.random.default_rng(seed)
        A, y = [], []
        for img, tp, tq in zip(imgs, gt_p, gt_q):
            P, Q = self.feats(img)
            idx = rng.integers(0, P.shape[0] * P.shape[1], n_pix // len(imgs) + 1)
            A += [P.reshape(-1, P.shape[-1])[idx], Q.reshape(-1, Q.shape[-1])[idx]]
            y += [tp.reshape(-1)[idx], tq.reshape(-1)[idx]]
        A, y = np.concatenate(A), np.concatenate(y)
        lam = 1e-3 * np.trace(A.T @ A) / A.shape[1]
        self.w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)
        return self.w


# ----------------------------------------------------------------------------
# hybrid: learned low/mid frequencies + classical fine detail, one Poisson solve
# ----------------------------------------------------------------------------
def robust_clip(p, q, pct=99.7, mult=1.5):
    """Cap outlier slopes (saturated network pixels, LED edges) before Poisson."""
    m = np.sqrt(p * p + q * q)
    cap = np.percentile(m, pct) * mult + 1e-9
    s = np.minimum(1.0, cap / (m + 1e-12))
    return p * s, q * s


def hybrid_slopes(img, lp, lq, detail=0.35, sigma=2.0):
    """img and (lp, lq) at the same resolution. Returns integrable slopes and height."""
    l, _ = delight_log(img)
    dp, dq = grad(l - ndi.gaussian_filter(l, sigma))
    dp, dq = robust_clip(dp, dq, 99.0, 1.0)
    calm = (1 - np.clip(ndi.maximum_filter(glow_mask(img), 7), 0, 1)) * chroma_weight(img)
    lp, lq = robust_clip(lp, lq)
    mag = np.mean(np.sqrt(lp ** 2 + lq ** 2))
    dmag = np.mean(np.sqrt(dp ** 2 + dq ** 2)) + 1e-9
    hp, hq = lp + detail * mag / dmag * dp * calm, lq + detail * mag / dmag * dq * calm
    z = frankot_chellappa(*robust_clip(hp, hq))
    p, q = height_slopes(z)
    return p, q, z
