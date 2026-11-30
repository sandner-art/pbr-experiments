"""
Hand-labelled pictures (your own art) -> training and test shards. The format is in docs/labeling.md:

  <root>/train/<any sub-folders>/<name>.png        the picture (png, jpg, webp, tga, bmp, tif)
  <root>/train/.../<name>_metal.png                RGBA: white = metal, black = not metal, transparent = not labelled
  <root>/train/.../<name>_rough.png                optional, RGBA: black = glossy, grey = satin, white = matte
  <root>/train/.../<name>_glow.png                 optional, RGBA: white = emits light, black = does not
  <root>/test/...                                  the same, for pictures that are only scored, never trained on

The first sub-folder under train/ and test/ is the picture's group (e.g. mechs, backgrounds, cards); test scores are
also given per group. Without train/ and test/ folders, --test-share of the pictures (a stable hash of the name) go
to the test side. label_tool.py makes these files by clicking regions.

  python art_labels.py --root G:\\art_labels --out data/art --work 1024 [--preview G:\\art_labels_check]

Each picture is processed at --work px on its longest side (the generator's size) and cut into 256 px tiles (train:
side by side or overlapping, plus one tile of the whole picture; test: side by side). Only labelled pixels count in
training and in the scores; the pictures have no normal or albedo targets.
"""
import argparse, hashlib, json, os, sys
import numpy as np
from PIL import Image

from data import ShardWriter, encode_props
from export_pbr import PICTURE_EXT

# label kind -> (file suffix, lmask bit, binary?, the property it trains)
KINDS = {"metal": ("_metal", 1, True, "metal"), "rough": ("_rough", 2, False, "rough"), "glow": ("_glow", 4, True, "emissive")}
LABEL_SUFFIXES = tuple(v[0] for v in KINDS.values())


def find(root):
    """[(picture path, {kind: label path}, relative path)] for every picture with at least one label file."""
    out = []
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        names = {f.lower(): f for f in files}
        for f in sorted(files):
            stem, ext = os.path.splitext(f)
            if ext.lower() not in PICTURE_EXT or stem.lower().endswith(LABEL_SUFFIXES):
                continue
            lab = {}
            for kind, (suf, _, _, _) in KINDS.items():
                for e in (".png", ".tga", ".tif", ".tiff", ".webp"):
                    hit = names.get((stem + suf + e).lower())
                    if hit:
                        lab[kind] = os.path.join(dirpath, hit)
                        break
            if lab:
                p = os.path.join(dirpath, f)
                out.append((p, lab, os.path.relpath(p, root)))
    return out


def read_label(path, size, kind):
    """-> (value 0..1, labelled bool) at size (W, H). Transparent = not labelled; without an alpha channel a binary
    label's mid grey (0.4-0.6) means not labelled and everything else is labelled."""
    im = Image.open(path)
    has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
    im = im.convert("RGBA")
    if im.size != size:
        if abs(im.size[0] / im.size[1] - size[0] / size[1]) > 0.02:
            raise ValueError(f"{os.path.basename(path)} is {im.size[0]}x{im.size[1]}, the picture {size[0]}x{size[1]}")
        im = im.resize(size, Image.NEAREST)
    a = np.asarray(im, np.float32) / 255
    v = a[..., :3].mean(-1)
    binary = KINDS[kind][2]
    if has_alpha:
        known = a[..., 3] > 0.5
    elif binary:
        known = (v < 0.4) | (v > 0.6)
    else:
        known = np.ones(v.shape, bool)
    if binary:
        v = (v > 0.5).astype(np.float32)
    return v, known


TINTS = {"metal": ((1.0, 0.15, 0.1), (0.1, 0.35, 1.0)), "glow": ((1.0, 0.9, 0.1), (0.25, 0.25, 0.6))}


def preview(pic, labels, out_path, work=1024):
    """The picture with each label tinted over it, one panel per label: metal red / not metal blue, glow yellow / no
    glow dark blue, roughness glossy cyan / satin yellow / matte magenta; unlabelled dimmed."""
    im = Image.open(pic).convert("RGB")
    s = min(1.0, work / max(im.size))
    size = (max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s)))
    x = np.asarray(im.resize(size, Image.LANCZOS), np.float32) / 255
    panels = []
    for kind, p in labels.items():
        v, k = read_label(p, im.size, kind)
        v = np.asarray(Image.fromarray((v * 255).astype(np.uint8)).resize(size, Image.NEAREST), np.float32) / 255
        k = np.asarray(Image.fromarray(k.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127
        if kind in TINTS:
            on, off = TINTS[kind]
            tint = np.where(v[..., None] > 0.5, np.array(on), np.array(off))
        else:
            tint = np.where(v[..., None] < 0.33, np.array([0.1, 0.9, 1.0]), np.where(v[..., None] < 0.67, np.array([1.0, 0.85, 0.1]), np.array([1.0, 0.2, 0.9])))
        panels.append(np.where(k[..., None], x * 0.55 + tint * 0.45, x * 0.35))
    if panels:
        Image.fromarray((np.concatenate(panels, 1) * 255).astype(np.uint8)).save(out_path, quality=88)


def hash01(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def tiles(H, W, size, stride):
    ys = list(range(0, max(1, H - size + 1), stride)) or [0]
    xs = list(range(0, max(1, W - size + 1), stride)) or [0]
    if ys[-1] + size < H:
        ys.append(H - size)
    if xs[-1] + size < W:
        xs.append(W - size)
    return [(y, x) for y in ys for x in xs]


class Writer:
    """Shards of at most 500 tiles (a shard is held in memory until it is written)."""

    def __init__(self, folder, size):
        self.folder, self.size, self.k, self.w = folder, size, 0, None

    def add(self, *args, **kw):
        if self.w is None:
            self.w = ShardWriter(os.path.join(self.folder, f"shard_{self.k:05d}"), self.size, "art", dict(labels="hand"), keep_height=True)
        self.w.add(*args, **kw)
        if len(self.w.items) >= 500:
            self.close()

    def close(self):
        if self.w is not None and self.w.items:
            self.w.close()
            self.k += 1
        self.w = None


def process(pic, labels, work, size, test, overlap=0.0):
    """-> ([(tile image, {kind: (values, labelled)}, (y, x))], (W, H))"""
    im = Image.open(pic).convert("RGB")
    s = min(1.0, work / max(im.size))
    W0, H0 = im.size
    W, H = max(1, round(W0 * s)), max(1, round(H0 * s))
    if (W, H) != (W0, H0):
        im = im.resize((W, H), Image.LANCZOS)
    img = np.asarray(im, np.float32) / 255
    L = {}
    for kind, p in labels.items():
        v, k = read_label(p, (W0, H0), kind)
        if (W, H) != (W0, H0):
            v = np.asarray(Image.fromarray((v * 255).astype(np.uint8)).resize((W, H), Image.NEAREST if KINDS[kind][2] else Image.BILINEAR),
                           np.float32) / 255
            k = np.asarray(Image.fromarray(k.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
        L[kind] = (v, k)
    # pad to at least one tile: the picture mirrored, the labels unknown there
    ph, pw = max(0, size - H), max(0, size - W)
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect" if min(H, W) > 1 else "edge")
        L = {kd: (np.pad(v, ((0, ph), (0, pw))), np.pad(k, ((0, ph), (0, pw)), constant_values=False)) for kd, (v, k) in L.items()}
    Hp, Wp = img.shape[:2]
    out = []
    for y, x in tiles(Hp, Wp, size, size if test else max(16, int(size * (1 - overlap)))):
        sl = (slice(y, y + size), slice(x, x + size))
        out.append((img[sl], {kd: (v[sl], k[sl]) for kd, (v, k) in L.items()}, (y, x)))
    if not test and max(Hp, Wp) > size:                                  # the whole picture, small, for context
        f = size / max(Hp, Wp)
        w, h = max(1, round(Wp * f)), max(1, round(Hp * f))

        def small(a, mode):
            arr = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
            r = np.asarray(arr.resize((w, h), mode)).astype(np.float32) / 255
            pad = ((0, size - h), (0, size - w)) + (((0, 0),) if r.ndim == 3 else ())
            return np.pad(r, pad, mode="edge" if r.ndim == 3 else "constant")
        out.append((small(img, Image.LANCZOS),
                    {kd: (small(v, Image.NEAREST if KINDS[kd][2] else Image.BILINEAR), small(k.astype(np.float32), Image.NEAREST) > 0.5)
                     for kd, (v, k) in L.items()}, (-1, -1)))
    return out, (W, H)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True, help="writes <out>/art_train and <out>/art_test")
    ap.add_argument("--work", type=int, default=1024)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--test-share", type=float, default=0.2, help="used only when there are no train/ and test/ folders")
    ap.add_argument("--min-labelled", type=float, default=0.02, help="training tiles with fewer labelled pixels are dropped")
    ap.add_argument("--preview", default=None, metavar="FOLDER", help="also write each picture with its labels tinted over it")
    ap.add_argument("--overlap", type=float, default=0.0, help="training tiles' overlap (0.25 = a quarter; more tiles, more disk)")
    a = ap.parse_args()
    found = find(a.root)
    if not found:
        raise SystemExit(f"no labelled pictures in {a.root} (a picture needs <name>_metal.png, _rough.png or _glow.png next to it)")
    has_split = os.path.isdir(os.path.join(a.root, "train")) or os.path.isdir(os.path.join(a.root, "test"))
    writers, counts, summary = {}, {"train": [0, 0], "test": [0, 0]}, []
    for pic, labels, rel in found:
        parts = rel.replace("\\", "/").split("/")
        if has_split:
            if parts[0] not in ("train", "test"):
                print(f"{rel}: not under train/ or test/, skipped", flush=True)
                continue
            side, parts = parts[0], parts[1:]
        else:
            side = "test" if hash01(rel.replace("\\", "/")) < a.test_share else "train"
        group = parts[0] if len(parts) > 1 else ""
        if a.preview:
            os.makedirs(a.preview, exist_ok=True)
            try:
                preview(pic, labels, os.path.join(a.preview, rel.replace("\\", "/").replace("/", "__").rsplit(".", 1)[0] + ".jpg"), a.work)
            except Exception as e:
                print(f"{rel}: no preview ({e})", flush=True)
        try:
            tl, (W, H) = process(pic, labels, a.work, a.size, side == "test", a.overlap)
        except Exception as e:
            print(f"{rel}: skipped ({e})", flush=True)
            continue
        if side not in writers:
            writers[side] = Writer(os.path.join(a.out, f"art_{side}"), a.size)
        w = writers[side]
        known = [KINDS[k][3] for k in labels]
        kept = 0
        for img, L, (y, x) in tl:
            share = sum(k.mean() for _, k in L.values())
            if (side == "train" and share < a.min_labelled) or (side == "test" and sum(k.sum() for _, k in L.values()) < 16):
                continue
            z = np.zeros(img.shape[:2], np.float32)
            val = lambda kind: L[kind][0] if kind in L else z
            gt = dict(theta=z, flow=z, part=z.astype(np.int32), emit=z.astype(np.int32), radius=z)
            ex = encode_props(z, z, val("rough"), val("metal"), gt)
            lm = np.zeros(img.shape[:2], np.uint8)
            for kind, (_, k) in L.items():
                lm |= (k.astype(np.uint8) * KINDS[kind][1])
            ex["lmask"] = lm
            flat = np.zeros(img.shape[:2] + (3,), np.float32); flat[..., 2] = 1
            w.add(img, np.zeros_like(img), flat, val("glow"), None, z, extras=ex, kind="art", material=rel.replace("\\", "/"), group=group,
                  known=known, base_unknown=["normal", "albedo"], tile=[int(y), int(x)], az=0.0, el=45.0)
            kept += 1
        counts[side][0] += 1; counts[side][1] += kept
        summary.append(dict(picture=rel, side=side, group=group, size=[W, H], tiles=kept, labels=sorted(labels)))
    for wr in writers.values():
        wr.close()
    os.makedirs(a.out, exist_ok=True)
    json.dump(summary, open(os.path.join(a.out, "art_pictures.json"), "w"), indent=1)
    for side, (n, t) in counts.items():
        print(f"{side}: {n} pictures, {t} tiles")


if __name__ == "__main__":
    sys.exit(main())
