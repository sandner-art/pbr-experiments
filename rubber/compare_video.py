"""A side-by-side video of a lit backdrop under a moving light with the three normal maps (the Lit block's formula, as in
rubber_preview.py): _normal, _solid_normal, _fluid_normal. Top row: the whole picture at 640 px; bottom row: a
native-resolution crop. The light circles once per loop at elevation z.

    python compare_video.py ART.png --maps STEM [--crop X Y] [--share 0.35] [--z 0.64] [--out out.mp4]

STEM is the generator's output path without the suffix (STEM_normal.png, STEM_solid_normal.png, STEM_fluid_normal.png).
Needs ffmpeg on the PATH (falls back to a GIF through Pillow)."""
import argparse, math, os, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image, ImageDraw

LIGHT = np.array([1.0, 0.95, 0.85], np.float32)


def read_normal(p, directx=False):
    a = np.asarray(Image.open(p))
    a = a.astype(np.float32) / (65535.0 if a.dtype == np.uint16 else 255.0)
    n = a[..., :3] * 2 - 1
    if directx:
        n[..., 1] *= -1
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def lit(art, n, L, share):
    relief = (n[..., 0] * L[0] + n[..., 1] * L[1] + n[..., 2] * L[2]) / max(L[2], 0.2)
    c = art * (1 + (np.maximum(relief, 0) - 1) * share)[..., None]
    c = c + LIGHT * (np.clip(relief - 1, 0, 1) * 0.3 * share)[..., None]
    return np.clip(c, 0, 1)


def small(a, w):
    h = int(round(a.shape[0] * w / a.shape[1]))
    return np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BOX), np.float32) / 255


def label(img, text, xy=(8, 6)):
    d = ImageDraw.Draw(img)
    x, y = xy
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        d.text((x + dx, y + dy), text, fill=(0, 0, 0))
    d.text(xy, text, fill=(255, 255, 255))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art"); ap.add_argument("--maps", required=True)
    ap.add_argument("--crop", type=int, nargs=2, default=None, help="top-left of the 640 x 360 native crop")
    ap.add_argument("--share", type=float, default=0.35); ap.add_argument("--z", type=float, default=0.64)
    ap.add_argument("--frames", type=int, default=72); ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--directx", action="store_true"); ap.add_argument("--out", default=None)
    ap.add_argument("--kinds", nargs="*", default=None, help="suffix=label pairs, default _normal _solid_normal _fluid_normal")
    a = ap.parse_args()
    art = np.asarray(Image.open(a.art).convert("RGB"), np.float32) / 255
    H, W = art.shape[:2]
    kinds = [tuple(k.split("=", 1)) if "=" in k else (k, k.strip("_")) for k in a.kinds] if a.kinds else \
        [("_normal", "normal (shipped)"), ("_solid_normal", "solid"), ("_fluid_normal", "fluid")]
    ns = [read_normal(a.maps + k + ".png", a.directx) for k, _ in kinds]
    cw, ch = min(640, W), min(360, H)
    cx, cy = a.crop if a.crop else ((W - cw) // 2, (H - ch) // 2)
    tw = 640
    th = int(round(H * tw / W))
    cz = math.sqrt(max(1 - a.z * a.z, 0))
    tmp = tempfile.mkdtemp()
    frames = []
    for f in range(a.frames):
        ang = 2 * math.pi * f / a.frames
        L = (math.cos(ang) * cz, math.sin(ang) * cz, a.z)
        cols = []
        for (k, name), n in zip(kinds, ns):
            full = lit(art, n, L, a.share)
            top = small(full, tw)
            bot = full[cy:cy + ch, cx:cx + cw]
            whole = W <= tw                                  # small picture: one row, 1:1
            col = np.zeros((th + (0 if whole else ch), max(tw, cw), 3), np.float32)
            col[:th, :tw] = top
            if not whole:
                col[th:th + ch, :cw] = bot
            im = Image.fromarray((col * 255).astype(np.uint8))
            label(im, name)
            if not whole:
                label(im, f"crop 1:1 at ({cx}, {cy})", (8, th + 6))
            d = ImageDraw.Draw(im)
            ox, oy, r = tw - 30, 30, 18                     # where the light is (screen: y up)
            d.ellipse((ox - r, oy - r, ox + r, oy + r), outline=(255, 255, 255))
            px, py = ox + r * L[0] / max(cz, 1e-6), oy - r * L[1] / max(cz, 1e-6)
            d.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(255, 230, 120))
            cols.append(np.asarray(im))
        frame = np.concatenate([np.pad(c, ((0, 0), (0, 4), (0, 0))) for c in cols], 1)
        frames.append(frame)
        Image.fromarray(frame).save(os.path.join(tmp, f"f{f:04d}.png"))
    out = a.out or os.path.splitext(a.maps)[0] + "_rubber_compare.mp4"
    if shutil.which("ffmpeg") and out.endswith(".mp4"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", os.path.join(tmp, "f%04d.png"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out], check=True)
    else:
        out = os.path.splitext(out)[0] + ".gif"
        ims = [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2), Image.BOX) for f in frames]
        ims[0].save(out, save_all=True, append_images=ims[1:], duration=int(1000 / a.fps), loop=0)
    shutil.rmtree(tmp, ignore_errors=True)
    print(out)


if __name__ == "__main__":
    sys.exit(main())
