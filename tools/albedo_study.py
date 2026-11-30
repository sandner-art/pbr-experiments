r"""
Why is the albedo grey and the PBR preview dark? Runs a pbr_net ONNX (the generator's, or one the kit exported, e.g.
results/local/full/pbr_net_m.onnx) on a folder of pictures and compares, per picture:

  network albedo        the albedo head as it comes out (what export_pbr.py writes)
  generator _albedo     Maps.AlbedoFromNetwork: the same colours, median brightness pinned to linear 0.12
  colour kept           the network only says how much light each pixel got (a grey shading, smoothed along the
                        picture's edges); the picture is divided by it and keeps its own colour and brightness
  lit                   each lit by one light from the upper left with the network's normals and metal, in a scene
                        without an environment to reflect (as in a 2D scene): metal shows how dark it gets

    pip install onnxruntime opencv-python
    python albedo_study.py --onnx results\local\full\pbr_net_m.onnx --images G:\pbr_experiments\art --out albedo_check

Writes albedo_compare.jpg, the three albedo maps per picture, and prints brightness and colourfulness.
"""
import argparse, glob, os
import numpy as np
import cv2
import onnxruntime as ort
from PIL import Image, ImageDraw

LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def lin(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def fill(img, a):
    if a.min() > 0.5:
        return img
    m = (a > 0.5).astype(np.uint8)
    out = img.copy()
    for c in range(3):
        out[..., c] = cv2.inpaint((img[..., c] * 255).astype(np.uint8), 1 - m, 5, cv2.INPAINT_TELEA) / 255.0
    return out


def run(sess, img):
    H, W = img.shape[:2]
    ph, pw = (-H) % 16, (-W) % 16
    x = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect").transpose(2, 0, 1)[None].astype(np.float32)
    names = [o.name for o in sess.get_outputs()]
    res = dict(zip(names, sess.run(None, {"image": x})))
    crop = lambda t: t[0, :, :H, :W].transpose(1, 2, 0)
    return dict(albedo=np.clip(crop(res["albedo"]), 0, 1), normal=crop(res["normal"]), metal=crop(res["metal"])[..., 0],
                rough=crop(res["rough"])[..., 0], ao=crop(res["ao"])[..., 0])


def generator_albedo(img, alb):
    """Maps.AlbedoFromNetwork (same resolution): per-channel shading = picture / network albedo, median pinned to linear 0.12."""
    S = np.log((lin(img) + 1e-3) / (lin(alb) + 1e-3))
    o = (lin(img) + 1e-3) / np.exp(S)
    k = 0.12 / (np.median(o @ LUM) + 1e-6)
    return srgb(o * k)


def guided(I, p, r, eps):
    """He et al.'s guided filter (grey guide): smooths p but keeps the edges of I. Plain OpenCV, no contrib module."""
    box = lambda x: cv2.blur(x, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)
    mI, mp = box(I), box(p)
    a = (box(I * p) - mI * mp) / (box(I * I) - mI * mI + eps)
    b = mp - a * mI
    return (box(a) * I + box(b)).astype(np.float32)


def keep_colour(img, alb, alpha=None, radius=8, chroma=1.0):
    """The painted colour kept: the network decides only how much light each pixel got (a grey shading = picture
    luminance / network-albedo luminance, smoothed along the picture's edges), the picture is divided by it, and the
    result is brought back to the picture's own median brightness. chroma < 1 mixes in the network's colour."""
    L, A = lin(img), lin(alb)
    S = np.log((L @ LUM + 1e-3) / (A @ LUM + 1e-3)).astype(np.float32)
    guide = srgb(L @ LUM)
    S = guided(guide, S, radius, 1e-3)
    o = L / np.exp(S)[..., None]
    if chroma < 1:
        yo = o @ LUM
        net = A * (yo / (A @ LUM + 1e-4))[..., None]
        o = o * chroma + net * (1 - chroma)
    w = np.ones(o.shape[:2], bool) if alpha is None else alpha > 0.5
    k = np.median((L @ LUM)[w]) / (np.median((o @ LUM)[w]) + 1e-6)
    o = o * k
    o = np.where(o > 0.8, 0.8 + 0.2 * (1 - np.exp(-(o - 0.8) / 0.2)), o)      # no albedo brighter than fresh snow
    return srgb(o)


def lit(alb, n, metal, rough, ao, use_metal=True, env=0.03):
    """A plain PBR-ish lighting: one light from upper left (azimuth 135, elevation 40), a dim ambient and nothing
    to reflect (env): metal, which has no diffuse colour, shows only its highlights."""
    az, el = np.radians(135), np.radians(40)
    Ld = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], np.float32)
    V = np.array([0, 0, 1], np.float32)
    H = (Ld + V) / np.linalg.norm(Ld + V)
    m = np.clip(metal, 0, 1)[..., None] if use_metal else 0.0
    A = lin(alb)
    ndl = np.clip(n @ Ld, 0, 1)[..., None]
    ndh = np.clip(n @ H, 0, 1)[..., None]
    shin = 2 / np.clip(rough[..., None], 0.08, 1) ** 4
    F0 = 0.04 * (1 - m) + A * m
    spec = F0 * (shin + 2) / 8 * ndh ** shin * ndl
    diff = A * (1 - m) * (0.25 * ao[..., None] + 1.1 * ndl)
    refl = F0 * env * ao[..., None]
    return srgb(diff + spec * 1.1 + refl)


def stats(x, w):
    hsv = cv2.cvtColor((np.clip(x, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32) / 255
    return float(np.median((x @ LUM)[w])), float(np.mean(hsv[..., 1][w] * hsv[..., 2][w]))


def label_bar(width, labels, h=26):
    im = Image.new("RGB", (width, h), (28, 28, 28))
    d = ImageDraw.Draw(im)
    step = width / len(labels)
    for i, t in enumerate(labels):
        d.text((int(i * step) + 6, 7), t, fill=(235, 235, 235))
    return np.asarray(im)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--images", required=True, help="a folder of pictures (png, jpg, webp)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", type=int, default=1024, help="longest side the network sees (the generator's default)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sess = ort.InferenceSession(a.onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
                                if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"])
    rows, table = [], []
    files = sorted(f for f in glob.glob(os.path.join(a.images, "*")) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
    if not files:
        raise SystemExit(f"no pictures in {a.images}")
    TW = 230
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        rgba = np.asarray(Image.open(f).convert("RGBA"), np.float32) / 255
        s = min(1.0, a.work / max(rgba.shape[:2]))
        if s < 1:
            rgba = cv2.resize(rgba, (round(rgba.shape[1] * s), round(rgba.shape[0] * s)), interpolation=cv2.INTER_AREA)
        img, al = rgba[..., :3], rgba[..., 3]
        w = al > 0.5
        o = run(sess, fill(img, al))
        gen = generator_albedo(img, o["albedo"])
        new = keep_colour(img, o["albedo"], al)
        n = o["normal"] / (np.linalg.norm(o["normal"], axis=-1, keepdims=True) + 1e-6)
        row = {"picture": img, "network albedo": o["albedo"], "generator _albedo": gen, "colour kept": new,
               "lit: generator + metal": lit(gen, n, o["metal"], o["rough"], o["ao"]),
               "lit: colour kept + metal": lit(new, n, o["metal"], o["rough"], o["ao"]),
               "lit: colour kept, metal off": lit(new, n, o["metal"], o["rough"], o["ao"], False),
               "network metal": np.repeat(o["metal"][..., None], 3, -1)}
        st = {k: stats(row[k], w) for k in ("picture", "network albedo", "generator _albedo", "colour kept")}
        table.append((stem, st, float((o["metal"][w] > 0.5).mean())))
        for k, fn in (("network albedo", "network"), ("generator _albedo", "generator"), ("colour kept", "colour_kept")):
            Image.fromarray((np.clip(row[k], 0, 1) * 255).astype(np.uint8)).save(os.path.join(a.out, f"{stem}_{fn}_albedo.png"))
        th = round(TW * img.shape[0] / img.shape[1])
        tiles = [cv2.resize(np.clip(v, 0, 1) * (al[..., None] if k != "network metal" else 1), (TW, th), interpolation=cv2.INTER_AREA)
                 for k, v in row.items()]
        rows.append(np.pad(np.concatenate([(t * 255).astype(np.uint8) for t in tiles], 1), ((0, 4), (0, 0), (0, 0))))
    bar = label_bar(rows[0].shape[1], list(row.keys()))
    Image.fromarray(np.concatenate([bar] + rows, 0)).save(os.path.join(a.out, "albedo_compare.jpg"), quality=88)
    print(f"{'picture':12s} | median brightness (sRGB): picture / network / generator / colour kept | "
          f"colourfulness (S x V): picture / network / generator / colour kept | metal > 0.5")
    for stem, st, mf in table:
        ks = ("picture", "network albedo", "generator _albedo", "colour kept")
        print(f"{stem:12s} | " + " / ".join(f"{st[k][0]:.2f}" for k in ks) + " | " + " / ".join(f"{st[k][1]:.3f}" for k in ks) + f" | {mf:.0%}")
