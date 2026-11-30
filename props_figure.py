"""Example sheet for evaluate_props.py results: per property, ground truth vs classical vs learned."""
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def flow_rgb(theta, conf):
    return np.stack([0.5 + 0.5 * conf * np.cos(2 * theta), 0.5 + 0.5 * conf * np.sin(2 * theta), np.full_like(theta, 0.5)], -1)


def ids_rgb(lab):
    rng = np.random.default_rng(3)
    lut = rng.uniform(0.25, 1.0, (int(lab.max()) + 1, 3))
    lut[0] = 0.05
    return lut[lab]


def grey(a):
    return np.repeat(np.clip(a, 0, 1)[..., None], 3, -1)


def main(path, out, tile=192):
    ex = list(np.load(path, allow_pickle=True))[:2]
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
    rows = ["AO", "cavity", "cast shadow", "flow", "parts / edges", "thickness"]
    cols = ["input", "ground truth", "classical", "learned"]
    W = len(ex) * len(cols) * (tile + 4) + 110
    H = len(rows) * (tile + 4) + 26
    sheet = Image.new("RGB", (W, H), (22, 22, 24))
    d = ImageDraw.Draw(sheet)
    for e_i, e in enumerate(ex):
        cells = {
            "AO": (grey(e["gt_ao"]), grey(e["ao"]), grey(e["ao_l"]) if e["ao_l"] is not None else None),
            "cavity": (grey(e["cav_gt"] / (np.percentile(e["cav_gt"], 99) + 1e-6)), grey(e["cav"]), grey(e["cav_l"]) if e["cav_l"] is not None else None),
            "cast shadow": (grey(e["sh_gt"]) if e["sh_gt"] is not None else None, grey(e["sh"]) if e["sh"] is not None else None,
                            grey(e["sh_l"]) if e["sh_l"] is not None else None),
            "flow": (flow_rgb(e["flow_gt"][0], e["flow_gt"][1]), flow_rgb(*e["flow"]), flow_rgb(*e["flow_l"]) if e["flow_l"] is not None else None),
            "parts / edges": (ids_rgb(e["part"]), grey(e["edges"]), grey(e["edges_l"]) if e["edges_l"] is not None else None),
            "thickness": (grey(e["rad"] / 6), grey(e["thick"] / 6), grey(e["thick_l"] / 6) if e["thick_l"] is not None else None),
        }
        for r_i, r in enumerate(rows):
            imgs = (e["img"],) + cells[r]
            for c_i, a in enumerate(imgs):
                x = 110 + (e_i * len(cols) + c_i) * (tile + 4)
                y = 26 + r_i * (tile + 4)
                if a is None:
                    continue
                sheet.paste(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((tile, tile), Image.NEAREST), (x, y))
        for c_i, c in enumerate(cols):
            d.text((110 + (e_i * len(cols) + c_i) * (tile + 4) + 4, 6), c, fill=(220, 220, 220), font=font)
    for r_i, r in enumerate(rows):
        d.text((6, 26 + r_i * (tile + 4) + tile // 2 - 7), r, fill=(220, 220, 220), font=font)
    sheet.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
