"""
Roughness and metalness of pictures without ground truth (game art, test images), side by side for several
checkpoints: one row per picture, the picture then each model's roughness and metalness.

    python material_compare.py art/mech.png art/bg.png --models models/pbr_net_v3.pt runs/mat/v31/ckpt_last.pt \
        --names v3 v3.1 --out results/materials/compare.jpg [--work 768]

Each picture runs at --work px on its longest side (the generator's network runs at up to 1024). Roughness is shown
white = rough, metalness white = metal (the head's probability).
"""
import argparse, os, sys
import numpy as np
import torch
from PIL import Image, ImageDraw

import model_torch as MT
from evaluate_materials import load_model


def run(model, img):
    with torch.no_grad():
        return MT.predict_all(model, img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--work", type=int, default=768)
    ap.add_argument("--width", type=int, default=1800, help="width of each row of the sheet (tiles scale to fill it)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-maps", action="store_true", help="also write <out dir>/<picture>_<model>_rough.png / _metal.png")
    a = ap.parse_args()
    names = a.names or [os.path.splitext(os.path.basename(m))[0] for m in a.models]
    models = [load_model(m) for m in a.models]
    rows = []
    for p in a.images:
        im = Image.open(p).convert("RGB")
        s = a.work / max(im.size)
        if s < 1:
            im = im.resize((max(16, round(im.width * s)), max(16, round(im.height * s))), Image.LANCZOS)
        x = np.asarray(im, np.float32) / 255
        tiles = [("picture", x)]
        for name, m in zip(names, models):
            o = run(m, x)
            tiles += [(f"{name} roughness", np.repeat(o["rough"][..., None], 3, -1)), (f"{name} metal", np.repeat(o["metal"][..., None], 3, -1))]
            if a.save_maps:
                stem = os.path.join(os.path.dirname(a.out) or ".", os.path.splitext(os.path.basename(p))[0] + "_" + name)
                Image.fromarray((o["rough"] * 255 + 0.5).astype(np.uint8)).save(stem + "_rough.png")
                Image.fromarray((o["metal"] * 255 + 0.5).astype(np.uint8)).save(stem + "_metal.png")
        tw = (a.width - 4 * len(tiles)) // len(tiles)
        th = round(x.shape[0] * tw / x.shape[1])
        row = []
        for lab, t in tiles:
            ti = Image.fromarray((np.clip(t, 0, 1) * 255).astype(np.uint8)).resize((tw, th), Image.BILINEAR)
            d = ImageDraw.Draw(ti)
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                d.text((6 + dx, 4 + dy), lab, fill=(0, 0, 0))
            d.text((6, 4), lab, fill=(255, 255, 255))
            row.append(np.asarray(ti))
        rows.append(np.concatenate([np.pad(r, ((0, 0), (0, 4), (0, 0))) for r in row], 1))
    W = max(r.shape[1] for r in rows)
    sheet = np.concatenate([np.pad(r, ((0, 4), (0, W - r.shape[1]), (0, 0))) for r in rows], 0)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    Image.fromarray(sheet).save(a.out, quality=90)
    print(a.out)


if __name__ == "__main__":
    sys.exit(main())
