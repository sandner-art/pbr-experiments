"""
Blender scene renders (blender_scenes.py: multilayer EXR + JSON) -> training shards: each render becomes --styles
painted-style pictures (stylize.py, a new random recipe each) and, with probability --photo, also the plain
physically lit picture, all with the same exact labels:

  normal    the Normal pass turned into view space (OpenGL: x right, y up, z toward the viewer)
  albedo    the base-colour AOV (the painted colour when the recipe flattens it)
  metal, roughness   the AOVs (exact, per pixel; painted metal is not metal, its worn edges are)
  ao, emission, part edges (object index), the key light's direction
The empty background gets a painted backdrop (sky, haze, dust, UI panel: flat, rough, not metal).

  python scenes_to_shards.py --scenes data/scenes --out data/blender_style --styles 2 [--delete-exr]

Needs the OpenEXR module (pip install OpenEXR).
"""
import argparse, glob, json, math, os, sys
import numpy as np

import stylize as ST
from data import ShardWriter, encode_props


def read_exr(path):
    import OpenEXR
    out = {}
    with OpenEXR.File(path) as f:
        parts = list(f.parts) if hasattr(f, "parts") else [f]
        for part in parts:
            chans = part.channels if not callable(part.channels) else part.channels()
            single = {}
            for k, v in chans.items():
                pix = np.asarray(v.pixels, np.float32)
                name = k.split(".", 1)[1] if "." in k else k               # "ViewLayer.<pass>[.<channel>]"
                if pix.ndim == 3:
                    out[name] = pix
                else:
                    base, _, ch = name.rpartition(".")
                    single.setdefault(base or name, []).append((ch, pix))
            for name, lst in single.items():
                order = {c: i for i, c in enumerate("RGBAXYZV")}
                lst.sort(key=lambda t: order.get(t[0], 9))
                out[name] = np.stack([p for _, p in lst], -1)
    return out


def get(d, *names):
    for n in names:
        if n in d:
            return d[n]
    raise KeyError(f"none of {names} in the EXR ({', '.join(sorted(d))})")


def convert(exr, meta, rng, styles, photo):
    d = read_exr(exr)
    comb = get(d, "Combined")
    H, W = comb.shape[:2]
    a = np.clip(comb[..., 3], 0, 1)
    m3 = a[..., None]
    fg = a > 0.5
    # normals: world -> view space (camera_to_world is the camera's rotation), background flat
    R = np.asarray(meta["camera_to_world"], np.float32)
    nw = get(d, "Normal")[..., :3]
    nv = nw @ R
    nv = nv / (np.linalg.norm(nv, axis=-1, keepdims=True) + 1e-6)
    flat = np.zeros_like(nv); flat[..., 2] = 1
    n = nv * m3 + flat * (1 - m3)
    n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6)
    depth = get(d, "Depth", "Z")[..., 0]
    far = depth[fg].max() * 1.3 if fg.any() else 1.0
    depth = np.where(fg, depth, far)
    # labels (passes are coverage-weighted: the background adds its own value by 1 - alpha); from the label renders
    # (<stem>_mr.exr: R metal, G roughness; <stem>_base.exr: base colour) when present, else from the AOVs
    stem = exr[:-4]
    if os.path.exists(stem + "_mr.exr") and os.path.exists(stem + "_base.exr"):
        mr = get(read_exr(stem + "_mr.exr"), "Combined")
        base = np.clip(get(read_exr(stem + "_base.exr"), "Combined")[..., :3], 0, 1)
        metal = np.clip(mr[..., 0], 0, 1)
        rough = np.clip(mr[..., 1] + (1 - a), 0, 1)
    else:
        base = np.clip(get(d, "base")[..., :3], 0, 1)
        metal = np.clip(get(d, "metal")[..., 0], 0, 1)
        rough = np.clip(get(d, "rough")[..., 0] + (1 - a), 0, 1)
    ao = np.clip(get(d, "Ambient Occlusion", "AO")[..., :3].mean(-1) + (1 - a), 0, 1)
    emit = get(d, "Emission", "Emit")[..., :3]
    part = np.where(fg, np.round(get(d, "Object Index", "IndexOB")[..., 0]), 0).astype(np.int32)
    dcol, ddir, dind = get(d, "Diffuse Color", "DiffCol"), get(d, "Diffuse Direct", "DiffDir"), get(d, "Diffuse Indirect", "DiffInd")
    gcol, gdir, gind = get(d, "Glossy Color", "GlossCol"), get(d, "Glossy Direct", "GlossDir"), get(d, "Glossy Indirect", "GlossInd")
    # exposure: the lit subject's bright end near 0.8 before the tone curve
    lin = comb[..., :3]
    k = 0.8 / (np.percentile(ST.lum(lin)[fg], 95) + 1e-4) if fg.any() else 1.0
    view = ST.view_vectors(H, W, 0.0 if meta.get("ortho") else meta.get("tan_half", 0.4))
    kd = np.asarray(meta.get("key_dir_view", [0.3, 0.5, 0.8]), np.float32)
    kc = np.asarray(meta.get("key_colour", [1, 1, 1]), np.float32)
    from pbr_materials import backdrop
    pics = []
    for s in range(styles + (1 if rng.random() < photo else 0)):
        bd, bd_kind = backdrop(H, rng) if H == W else (np.full((H, W, 3), 0.5, np.float32), "grey")
        albedo_t = ST.lin_to_srgb(base) * m3 + bd * (1 - m3)
        if s == styles:                                                 # the plain, physically lit picture
            img = ST.lin_to_srgb(ST.aces(lin * k * rng.uniform(0.7, 1.4)))
            img = img * m3 + bd * (1 - m3)
            pics.append((img, albedo_t, "photo", bd_kind))
            continue
        # the light passes are not denoised: a light blur keeps the noise out of the painted bands
        soften = lambda x: ST.ndi.gaussian_filter(x, (0.8, 0.8, 0))
        c = dict(diffuse_color=dcol, diffuse_light=soften(ddir + dind) * k, spec=gcol * soften(gdir) * k, env=gcol * soften(gind) * k,
                 emission=emit * k, albedo=np.maximum(base, 1e-3), normal=n, metal=metal, rough=rough, ao=ao, depth=depth,
                 mask=a, view=view, key_color=kc, key_dir=kd, background=bd)
        st = ST.stylize(c, rng)
        alb = st["albedo"] * m3 + bd * (1 - m3)
        pics.append((st["image"], alb.astype(np.float32), "+".join(st["recipe"]) or "plain", bd_kind))
    el = math.degrees(math.asin(float(np.clip(kd[2], -1, 1))))
    az = math.degrees(math.atan2(float(kd[1]), float(kd[0])))
    labels = dict(normal=n.astype(np.float32), metal=metal, rough=rough, ao=ao, emissive=np.clip(emit.max(-1) / 2, 0, 1), part=part)
    return pics, labels, dict(az=az, el=el, parts=sorted(set(meta.get("parts", []))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True, help="folder with scene_*.exr / .json from blender_scenes.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--styles", type=int, default=2, help="painted-style pictures per render")
    ap.add_argument("--photo", type=float, default=0.25, help="probability of also keeping the plain lit picture")
    ap.add_argument("--shard-size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--delete-exr", action="store_true", help="remove each EXR once converted (they are large)")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.scenes, "scene_*.exr")))
    files = [f for f in files if os.path.exists(f[:-4] + ".json")]
    if not files:
        raise SystemExit(f"no scene_*.exr with a .json in {a.scenes}")
    os.makedirs(a.out, exist_ok=True)
    state = dict(shard=0, w=None, n=0)
    known = ["ao", "rough", "metal", "edges", "light", "emissive"]      # no cast-shadow, flow, thickness or curvature truth

    def write(img, alb, lab, meta, res):
        if state["w"] is None:
            state["w"] = ShardWriter(os.path.join(a.out, f"shard_{state['shard']:05d}"), res, "blender_style",
                                     dict(renderer="cycles", props=True), keep_height=True)
        z = np.zeros((res, res), np.float32)
        gt = dict(theta=z, flow=z, part=lab["part"], emit=z.astype(np.int32), radius=z)
        state["w"].add(img, alb, lab["normal"], lab["emissive"], None, z, extras=encode_props(z, lab["ao"], lab["rough"], lab["metal"], gt), **meta)
        state["n"] += 1
        if len(state["w"].items) >= a.shard_size:
            state["w"].close(); state["shard"] += 1; state["w"] = None

    for i, f in enumerate(files):
        meta = json.load(open(f[:-4] + ".json"))
        rng = np.random.default_rng(a.seed * 1_000_003 + int(meta.get("seed", i)))
        try:
            pics, lab, info = convert(f, meta, rng, a.styles, a.photo)
        except Exception as e:                                          # a broken render should not stop the run
            print(f"{os.path.basename(f)}: skipped ({e})", flush=True)
            continue
        res = lab["normal"].shape[0]
        for img, alb, recipe, bd_kind in pics:
            write(img, alb, lab, dict(kind="blender_scene", material=f"scene{meta.get('seed', i)}", style=recipe, backdrop=bd_kind,
                                      known=known, az=info["az"], el=info["el"], parts=info["parts"]), res)
        if a.delete_exr:
            os.remove(f)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(files)} scenes, {state['n']} pictures", flush=True)
    if state["w"] is not None and state["w"].items:
        state["w"].close()
    print(f"{state['n']} pictures from {len(files)} scenes -> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
