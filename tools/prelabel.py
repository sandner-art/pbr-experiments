"""
Starting labels from a trained model, to correct instead of painting from nothing (docs/labeling.md):

  python tools/prelabel.py --images G:\\art --model runs/local/full/m/ckpt_last.pt --out G:\\art_labels\\train

For every picture under --images (sub-folders kept) it writes into --out a copy of the picture and
<name>_metal.png: white where the model is sure of metal (probability above --sure), black where it is sure of no
metal (below 1 - --sure), transparent in between, which is "not labelled" until you paint it. With --rough also
<name>_rough.png (black = glossy below 0.3, white = matte above 0.7, transparent between: the roughness head is
weak, so check these hardest). Existing label files are never overwritten unless --overwrite.
"""
import argparse, os, shutil, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--model", required=True, help="a torch checkpoint (.pt), e.g. runs/local/full/m/ckpt_last.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sure", type=float, default=0.85)
    ap.add_argument("--rough", action="store_true")
    ap.add_argument("--work", type=int, default=1024)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    import torch
    import model_torch as MT
    from evaluate_materials import load_model
    from export_pbr import find_pictures
    model = load_model(a.model)
    pics = [p for p in find_pictures(a.images) if not os.path.splitext(p)[0].lower().endswith(("_metal", "_rough"))]
    if not pics:
        raise SystemExit(f"no pictures in {a.images}")
    n = 0
    for p in pics:
        rel = os.path.relpath(p, a.images) if os.path.isdir(a.images) else os.path.basename(p)
        dst = os.path.join(a.out, rel)
        stem = os.path.splitext(dst)[0]
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        if not os.path.exists(dst):
            shutil.copy2(p, dst)
        im = Image.open(p).convert("RGB")
        W0, H0 = im.size
        s = min(1.0, a.work / max(W0, H0))
        x = np.asarray(im.resize((max(16, round(W0 * s)), max(16, round(H0 * s))), Image.LANCZOS) if s < 1 else im, np.float32) / 255
        with torch.no_grad():
            o = MT.predict_all(model, x)
        up = lambda m: np.asarray(Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).resize((W0, H0), Image.BILINEAR), np.float32) / 255
        outs = [("_metal", up(o["metal"]), a.sure, 1 - a.sure)]
        if a.rough:
            outs.append(("_rough", up(o["rough"]), 0.7, 0.3))
        for suf, prob, hi, lo in outs:
            path = stem + suf + ".png"
            if os.path.exists(path) and not a.overwrite:
                print(f"{path} exists, kept", flush=True)
                continue
            rgba = np.zeros((H0, W0, 4), np.uint8)
            on, off = prob > hi, prob < lo
            rgba[on] = (255, 255, 255, 255)
            rgba[off] = (0, 0, 0, 255)
            Image.fromarray(rgba).save(path)
        n += 1
        print(f"{rel}: metal sure on {100 * ((outs[0][1] > a.sure) | (outs[0][1] < 1 - a.sure)).mean():.0f} % of the picture", flush=True)
    print(f"{n} pictures -> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
