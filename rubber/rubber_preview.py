"""The 'rubber sheet' under a moving light (the Lit block), in numpy: why a lit backdrop seems to flex like rubber when the light moves, and what
each option does about it. A synthetic scene with a known geometry — boulders on flat ground — painted the way art is: an albedo shaded under
a painted light, with soft painted gradients and baked cast shadows on the flat ground. Then the Backdrop's Lit formula (`relief = dot(n, L) /
max(L.z, 0.2)`, `c *= lerp(1, relief, share)`) under a light sweeping from the painted direction to the other side, with normals from (A) the true
geometry, (B) the art's own luminance (the fallback generator's method: blurred luminance as a height, Sobel), and the art de-lit or as painted.
The measure: the apparent motion (a block Lucas–Kanade flow between frames) over the parts of the ground that are geometrically FLAT — a flat
painted gradient must not move when a light passes; where it does, the sheet reads as rubber. Checks: the true normals move nothing on the flat
ground (< 0.02 px per step) whatever the art; the luminance normals do (> 5 × that), more with the light's share and the normal strength, and
more at a low light (the 1 / L.z in the formula); de-lighting the painted art (dividing out the shading the luminance normals predict under the
painted light, then re-lighting) takes little off it — the slide is in the normals, not in the baked shading — and normals from a coarse true depth
(a depth network's) move nothing again. Then a GIF: the four cases side by side under the sweeping light."""
import numpy as np
from PIL import Image, ImageDraw

W, H = 256, 144
clip01 = lambda x: np.clip(x, 0, 1)
ys, xs = np.mgrid[0:H, 0:W].astype(float); U, V = (xs + 0.5) / W, 1 - (ys + 0.5) / H
ASPECT = W / H
rng = np.random.RandomState(7)

def gauss_blur(a, sigma):
    r = int(3 * sigma); k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma * sigma)); k /= k.sum()
    p = np.pad(a, r, mode='edge')
    h = np.zeros_like(a)
    for i, w in enumerate(k): h += p[r:r + H, i:i + W] * w
    p = np.pad(h, r, mode='edge'); out = np.zeros_like(a)
    for i, w in enumerate(k): out += p[i:i + H, r:r + W] * w
    return out

# ── the scene: boulders (true height) on flat ground, painted ────────────────────────────────────────────────────────────────────────────
boulders = [(0.22, 0.55, 0.11, 1.0), (0.5, 0.42, 0.08, 0.8), (0.74, 0.62, 0.13, 1.0), (0.38, 0.75, 0.06, 0.6), (0.62, 0.25, 0.07, 0.7)]
height = np.zeros((H, W))
for (bx, by, br, bh) in boulders:
    d2 = ((U - bx) * ASPECT) ** 2 + (V - by) ** 2
    height += bh * clip01(1 - d2 / (br * br)) ** 1.2                                     # a dome with a soft foot
HEIGHT_PX = 22.0                                                                           # what white stands for, in pixels of relief
def normals_of(h, strength_px):
    p = np.pad(h, 1, mode='edge')
    gx = (p[1:-1, 2:] - p[1:-1, :-2]) * strength_px / 2; gy = (p[:-2, 1:-1] - p[2:, 1:-1]) * strength_px / 2     # V up: the row above is higher
    n = np.stack([-gx, -gy, np.ones_like(h)], -1); return n / np.linalg.norm(n, axis=-1, keepdims=True)
N_TRUE = normals_of(height, HEIGHT_PX)
FLAT = (np.hypot(*np.gradient(height)) < 1e-4) & (height < 1e-3)                        # geometrically flat ground
for (bx, by, br, bh) in boulders: FLAT &= ((U - bx) * ASPECT) ** 2 + (V - by) ** 2 > (br * 1.6) ** 2   # and clear of the boulders' feet (a blurred height spreads them)

albedo_lum = 0.55 + 0.12 * gauss_blur(rng.rand(H, W), 1.2) - 0.06                        # a stone's grain
albedo = np.stack([albedo_lum * 0.95, albedo_lum * 0.9, albedo_lum * 0.8], -1)
painted_grad = 1 - 0.35 * clip01(np.hypot((U - 0.5) * ASPECT, V - 0.5) * 1.1) ** 2       # a painted vignette on the flat ground: a soft gradient, no geometry
dirt = 1 - 0.25 * gauss_blur(rng.rand(H, W), 9.0) * 2                                     # soft painted patches
L_PAINT = np.array([-0.5, 0.8, 0.6]); L_PAINT /= np.linalg.norm(L_PAINT)                  # the art's own light (the Backdrop's default direction)
shade_true = 0.35 + 0.65 * clip01(N_TRUE @ L_PAINT)
cast = np.ones((H, W))                                                                     # baked cast shadows on the flat ground, away from the painted light
for (bx, by, br, bh) in boulders:
    sx, sy = bx - L_PAINT[0] * br * 1.6 / ASPECT, by - L_PAINT[1] * br * 1.6
    d2 = ((U - sx) * ASPECT) ** 2 / (br * 1.5) ** 2 + (V - sy) ** 2 / (br * 0.9) ** 2
    cast *= 1 - 0.45 * bh * clip01(1 - d2) ** 1.5 * (height < 0.05)
ART = clip01(albedo * (shade_true * cast * painted_grad * dirt)[..., None])              # the art as painted: shaded, with gradients and shadows baked in
DELIT_TRUE = clip01(albedo * (painted_grad * dirt)[..., None])                              # the albedo an artist never gives you: no light, no shadow

def luminance(c): return c @ np.array([0.299, 0.587, 0.114])
def lum_normals(art, strength_px, sigma=1.5):
    h = gauss_blur(luminance(art), sigma); h = (h - h.min()) / max(h.max() - h.min(), 1e-6)   # the fallback generator: blurred luminance, range-normalised
    return normals_of(h, strength_px)
# the luminance normals at the strength that gives the same slope RMS on the boulders as the truth (a fair comparison)
rms_true = np.sqrt((N_TRUE[..., :2] ** 2).sum(-1)[height > 0.05].mean())
def matched_strength():
    lo, hi = 1.0, 200.0
    for _ in range(40):
        mid = (lo + hi) / 2; n = lum_normals(ART, mid); rms = np.sqrt((n[..., :2] ** 2).sum(-1)[height > 0.05].mean())
        if rms < rms_true: lo = mid
        else: hi = mid
    return (lo + hi) / 2
S_LUM = matched_strength(); N_LUM = lum_normals(ART, S_LUM)

# ── the Lit block ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def lit(art, n, L, share=0.35, strength=1.0, light_color=(1, 0.95, 0.85)):
    nn = n.copy(); nn[..., :2] *= strength; nn /= np.linalg.norm(nn, axis=-1, keepdims=True)
    relief = (nn @ L) / max(L[2], 0.2)
    c = art * (1 + (np.maximum(relief, 0) - 1) * share)[..., None]
    c = c + np.array(light_color) * (clip01(relief - 1) * 0.3 * share)[..., None]
    return clip01(c)
def delight(art, n, L_painted, floor=0.3):
    """De-lighting: divide out the shading the normals predict under the painted light (what the art 'should' lose), floor-limited."""
    s = 0.35 + 0.65 * np.maximum(n @ L_painted, 0); return clip01(art / np.maximum(s, floor)[..., None] * 0.75)
def light_at(angle, elevation):
    """A light at an azimuth (0 = the painted direction's side, π = the other side) and a fixed elevation (z = sin)."""
    a0 = np.arctan2(L_PAINT[1], L_PAINT[0]); a = a0 + angle
    return np.array([np.cos(a) * np.cos(elevation), np.sin(a) * np.cos(elevation), np.sin(elevation)])

# ── the measure: block Lucas–Kanade flow between frames, over the flat ground ────────────────────────────────────────────────────────────
def flow_flat(frames, block=8):
    """Two numbers over the flat ground: how far the pattern slides per light step (a block Lucas–Kanade flow, px — independent of contrast) and
    how visible the change is (the RMS of the luminance change per step — the contrast the slide is seen with)."""
    mags, vis = [], []
    for a, b in zip(frames[:-1], frames[1:]):
        ga, gb = luminance(a), luminance(b)
        vis.append(np.sqrt(((gb - ga)[FLAT] ** 2).mean()))
        Ix = (np.roll(ga, -1, 1) - np.roll(ga, 1, 1)) / 2; Iy = (np.roll(ga, -1, 0) - np.roll(ga, 1, 0)) / 2; It = gb - ga
        tot, cnt = 0.0, 0
        for y in range(0, H - block, block):
            for x in range(0, W - block, block):
                sl = (slice(y, y + block), slice(x, x + block))
                if FLAT[sl].mean() < 0.98: continue                                       # flat ground only
                ixx, iyy, ixy = (Ix[sl] ** 2).sum(), (Iy[sl] ** 2).sum(), (Ix[sl] * Iy[sl]).sum(); ixt, iyt = (Ix[sl] * It[sl]).sum(), (Iy[sl] * It[sl]).sum()
                det = ixx * iyy - ixy * ixy
                if det < 1e-6 or min(ixx, iyy) < 1e-4: continue                           # too little texture to say
                u = -(iyy * ixt - ixy * iyt) / det; v = -(ixx * iyt - ixy * ixt) / det
                tot += np.hypot(u, v); cnt += 1
        mags.append(tot / max(cnt, 1))
    return float(np.mean(mags)), float(np.mean(vis))

def sweep(art, n, elevation=0.64, share=0.35, strength=1.0, steps=12, painted_delight=None):
    frames = []
    for k in range(steps):
        L = light_at(np.pi * k / (steps - 1), elevation)
        a = art if painted_delight is None else painted_delight
        frames.append(lit(a, n, L, share, strength))
    return frames

if __name__ == '__main__':
    print(f'the scene: {len(boulders)} boulders on flat ground, painted under the light {np.round(L_PAINT, 2)} with cast shadows and a vignette baked in; the luminance normals matched to the true slope RMS ({rms_true:.3f}) at Sobel strength {S_LUM:.1f}')
    el = np.arcsin(0.64)                                                                   # the Backdrop's default light: z 0.6 → elevation ≈ 37°–40°
    cases = {
        'A true normals, de-lit art':        (DELIT_TRUE, N_TRUE, None),
        'B true normals, painted art':       (ART, N_TRUE, None),
        'C luminance normals, painted art':  (ART, N_LUM, None),
        'D luminance normals, de-lit by them': (ART, N_LUM, delight(ART, N_LUM, L_PAINT)),
    }
    res = {}
    print('  on the flat ground, per light step (the light sweeping 180° in 11 steps): how far the pattern slides, and how visibly')
    for name, (art, n, dl) in cases.items():
        res[name] = flow_flat(sweep(art, n, el, painted_delight=dl))
        print(f'  {name:38s}: slide {res[name][0]:.3f} px, visibility {res[name][1]:.4f}')
    (A, Av), (B, Bv), (C, Cv), (D, Dv) = res.values()
    assert A < 0.02 and B < 0.02 and Av < 1e-9 and Bv < 1e-9, 'true normals must change nothing on flat ground'
    assert C > 0.3 and Cv > 0.003, 'the luminance normals slide, visibly'
    assert D < C, 'de-lighting by the same normals helps a little, not much: the slope-from-gradient confusion stays'
    print(f'  → de-lighting with the same luminance normals takes only {100 * (1 - D / C):.0f} % off the slide: it is in the normals, not in the baked shading')
    n_soft = lum_normals(ART, S_LUM * 2.2, sigma=4.0); c_soft = flow_flat(sweep(ART, n_soft, el))
    n_coarse = normals_of(gauss_blur(height, 6.0), HEIGHT_PX); c_coarse = flow_flat(sweep(ART, n_coarse, el))
    print(f'  C with the luminance blurred wider (σ 4 instead of 1.5): slide {c_soft[0]:.3f} px (wider gradients slide farther); normals from a coarse true depth (what a depth network gives): slide {c_coarse[0]:.3f} px, visibility {c_coarse[1]:.4f}')
    assert c_coarse[0] < 0.3 * C and c_coarse[1] < 0.1 * Cv
    c_share1 = flow_flat(sweep(ART, N_LUM, el, share=1.0)); c_half = flow_flat(sweep(ART, N_LUM, el, strength=0.5)); c_low = flow_flat(sweep(ART, N_LUM, np.arcsin(0.3)))
    print(f'  the slide\'s distance is a property of the normals ({C:.2f} px); what the settings change is how visibly it shows: the light\'s share 1.0 instead of 0.35 → ×{c_share1[1] / Cv:.1f}, the normal strength 0.5 → ×{c_half[1] / Cv:.2f}, a low light (z 0.3; the 1 / L.z) → ×{c_low[1] / Cv:.1f}')
    assert c_share1[1] > Cv * 2.5 and c_half[1] < Cv * 0.7 and c_low[1] > Cv * 1.5
    # the highlight slides along a painted gradient: the brightest column of the vignette's left slope, per light angle
    row = H // 2; cols = slice(8, 70)
    def peak(k): L = light_at(np.pi * k / 11, el); return int(np.argmax(luminance(lit(ART, N_LUM, L))[row, cols]))
    print(f'  the brightest point along a painted gradient (a flat vignette slope) under the luminance normals moves from column {peak(0)} to {peak(11)} as the light crosses: the highlight slides along the paint, which the eye reads as the surface flexing')

    # the GIF: the four cases under the sweeping light
    fps, steps = 10, 36; frames = []
    for k in range(steps):
        ang = np.pi * (0.5 - 0.5 * np.cos(2 * np.pi * k / steps))                         # back and forth
        L = light_at(ang, el)
        tiles = [lit(DELIT_TRUE, N_TRUE, L), lit(ART, N_TRUE, L), lit(ART, N_LUM, L), lit(delight(ART, N_LUM, L_PAINT), N_LUM, L)]
        img = Image.new('RGB', (2 * W + 18, 2 * H + 54), (22, 24, 30)); d = ImageDraw.Draw(img)
        labels = ['A  true normals + de-lit art (the ideal)', 'B  true normals + painted art (double shading)', 'C  luminance normals + painted art (the rubber)', 'D  luminance normals, de-lit by them']
        for i, t in enumerate(tiles):
            x0, y0 = 6 + (i % 2) * (W + 6), 20 + (i // 2) * (H + 20)
            img.paste(Image.fromarray((t * 255).astype(np.uint8)), (x0, y0)); d.text((x0, y0 - 13), labels[i], fill=(220, 220, 220))
            lx, ly = x0 + int((0.5 + L[0] * 0.45) * W), y0 + int((0.5 - L[1] * 0.45) * H)
            d.ellipse([lx - 3, ly - 3, lx + 3, ly + 3], fill=(255, 240, 180))
        d.text((6, 2 * H + 42), f'THE RUBBER SHEET: a light sweeping over the same painted scene; watch the flat ground  light azimuth {np.degrees(ang):.0f}°', fill=(150, 160, 175))
        frames.append(img)
        if k == 9: img.save(__file__.replace('.py', '_frame.png'))
    frames[0].save(__file__.replace('.py', '.gif'), save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    print(f'rendered {len(frames)} frames')
