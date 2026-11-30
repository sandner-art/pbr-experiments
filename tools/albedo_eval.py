r"""
Scores albedo methods on test sets with the true albedo (procedural, materials, Blender: anything data_gen.py or
pbr_materials.py wrote), so changes to the albedo are measured, not judged by eye.

    python tools\albedo_eval.py --model models\pbr_net_v3.pt --test "G:\pbr_work\data\local\full\proc_test\shard_*" "G:\pbr_work\data\local\full\proc_style_test\shard_*" --out results\albedo

Methods:
  network          the albedo head as it comes out
  generator        Maps.AlbedoFromNetwork: the network's colours, median pinned to linear 0.12
  colour kept      a grey shading from the network albedo's brightness; the picture keeps its colour
  light            albedo_light.py: shading from the network's normals, key light, cast shadow and AO, fitted per picture
  light + depth    the same with the shadow also cast from the depth (here the sample's true height: an upper bound
                   for what Depth Anything 3 can add)
  light, true maps the same model fed the sample's true normals, shadow, AO and light: how far the model itself goes
  combined         how much light from the network's own shading, what colour of light from the light model

Scores (metal and emitting pixels left out: their albedo cannot be read off the picture):
  error            RMSE in sRGB after the best overall brightness factor (the level of an albedo is a convention)
  colour error     mean difference of the colour, brightness removed (linear r, g, b / sum)
  shadow leak      how much darker the albedo comes out in cast shadow than in the light, relative to the truth,
                   in stops (0 = the shadow is fully removed; the picture itself is the worst case)
Writes <out>/ALBEDO.md and <out>/albedo_samples.jpg.
"""
import argparse, glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import albedo_light as AL

LUM = AL.LUM


def generator(img, alb):
    o = (AL.lin(img) + 1e-3) / ((AL.lin(img) + 1e-3) / (AL.lin(alb) + 1e-3))
    return AL.srgb(o * (0.12 / (np.median(o @ LUM) + 1e-6)))


def scores(pred, true, mask, lit):
    p, t = pred[mask], true[mask]
    g = float((p * t).sum() / max((p * p).sum(), 1e-9))
    err = float(np.sqrt(((g * p - t) ** 2).mean()))
    pl, tl = AL.lin(p), AL.lin(t)
    ok = (tl @ LUM) > 0.02
    ce = float(np.abs(pl[ok] / (pl[ok].sum(-1, keepdims=True) + 1e-4) - tl[ok] / (tl[ok].sum(-1, keepdims=True) + 1e-4)).sum(-1).mean()) if ok.any() else np.nan
    r = np.log2((AL.lin(pred) @ LUM + 1e-3) / (AL.lin(true) @ LUM + 1e-3))
    sh, li = mask & (lit < 0.3), mask & (lit > 0.8)
    leak = float(np.median(r[sh]) - np.median(r[li])) if sh.sum() > 0.02 * mask.size and li.sum() > 0.02 * mask.size else np.nan
    return err, ce, leak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import model_torch as MT
    from data import Shards
    from evaluate_materials import load_model
    from synth import soft_shadow
    from PIL import Image
    model = load_model(a.model)
    os.makedirs(a.out, exist_ok=True)
    METHODS = ["picture", "network", "generator", "colour kept", "light", "light + depth", "light, true maps", "combined", "combined + depth"]
    lines = ["# Albedo methods on test sets with the true albedo", "", f"Model: `{a.model}`. Metal and emitting pixels left out.", ""]
    sheet = []
    for g in a.test:
        if not glob.glob(g):
            print(f"no shards for {g}, skipped"); continue
        sh = Shards([g])
        n = len(sh) if not a.limit else min(a.limit, len(sh))
        R = {m: [] for m in METHODS}
        for j in range(n):
            s = sh.sample(j)
            img, true = np.clip(s["render"], 0, 1), np.clip(s["albedo"], 0, 1)
            with torch.no_grad():
                o = MT.predict_all(model, img)
            lit_true = s["shadow"] if "shadow" in s else np.ones(img.shape[:2], np.float32)
            mask = np.ones(img.shape[:2], bool)
            if "metal" in s:
                mask &= s["metal"] < 0.5
            if "emissive" in s:
                mask &= s["emissive"] < 0.1
            glow = np.clip(o["emissive"], 0, 1)
            P = {"picture": img, "network": np.clip(o["albedo"], 0, 1), "generator": generator(img, o["albedo"]),
                 "colour kept": AL.colour_kept(img, o["albedo"])}
            P["light"], _ = AL.albedo_from_light(img, o, glow=glow)
            P["combined"], _ = AL.albedo_combined(img, o, glow=glow)
            if "height" in s:
                az, el = np.radians(s["meta"].get("az", 0)), np.radians(s["meta"].get("el", 45))
                o2 = dict(o, shadow=1 - np.minimum(1 - o["shadow"], soft_shadow(s["height"].astype(np.float32), az, el)))
                P["light + depth"], _ = AL.albedo_from_light(img, o2, glow=glow)
                P["combined + depth"], _ = AL.albedo_combined(img, o2, glow=glow)
                lvec = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], np.float32)
                truth = dict(normal=s["normal"], ao=s.get("ao", np.ones(img.shape[:2], np.float32)), shadow=1 - lit_true, light=lvec)
                P["light, true maps"], _ = AL.albedo_from_light(img, truth, glow=s.get("emissive"))
            for m in METHODS:
                if m in P:
                    R[m].append(scores(P[m], true, mask, lit_true))
            if j < 3:
                row = [img, true] + [P[m] for m in METHODS[1:] if m in P]
                sheet.append(np.concatenate([(np.clip(x, 0, 1) * 255).astype(np.uint8) for x in row], 1))
        tag = os.path.basename(os.path.dirname(g.rstrip("*\\/"))) or g
        lines += [f"## {tag} ({n} samples)", "", "| method | error | colour error | shadow leak (stops) |", "|---|---|---|---|"]
        for m in METHODS:
            if R[m]:
                v = np.array(R[m], np.float64)
                lines.append(f"| {m} | {np.nanmean(v[:, 0]):.3f} | {np.nanmean(v[:, 1]):.3f} | {np.nanmean(v[:, 2]):+.2f} |")
        lines.append("")
        print("\n".join(lines[-len(METHODS) - 4:]), flush=True)
    open(os.path.join(a.out, "ALBEDO.md"), "w", encoding="utf-8").write("\n".join(lines))
    if sheet:
        w = max(r.shape[1] for r in sheet)
        sheet = [np.pad(r, ((0, 4), (0, w - r.shape[1]), (0, 0))) for r in sheet]
        Image.fromarray(np.concatenate(sheet, 0)).save(os.path.join(a.out, "albedo_samples.jpg"), quality=88)
    print(f"wrote {os.path.join(a.out, 'ALBEDO.md')}")


if __name__ == "__main__":
    sys.exit(main())
