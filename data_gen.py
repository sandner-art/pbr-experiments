"""
Generate training / test shards.

  # numpy renderer (fast, ~0.8 s per 512 px sample per core)
  python data_gen.py --source synth --out data/synth512 --n 20000 --res 512 --workers 12
  python data_gen.py --source synth --out data/test_synth --split test --n 400 --res 512

  # ablations: same seeds, so the geometry matches the default set exactly
  python data_gen.py --source synth --out data/synth512_white --n 20000 --res 512 --lights white
  python data_gen.py --source synth --out data/synth512_nodecal --n 20000 --res 512 --no-decals

  # Blender Cycles: real displaced geometry, GI, bevel shading (needs `pip install bpy` or a Blender binary)
  python data_gen.py --source blender --out data/blender512 --n 4000 --res 512 --device GPU --samples 64
  python data_gen.py --source blender --check            # one small render, checks pass orientation

Training seeds start at 0, test seeds at 10,000,000 (--split test), validation at 20,000,000 (--split val).
"""
import argparse, json, math, os, subprocess, sys, tempfile, time
from multiprocessing import Pool
import numpy as np

import synth
from data import ShardWriter, encode_props

SPLIT_SEED = {"train": 0, "test": 10_000_000, "val": 20_000_000}


def synth_options(a):
    return dict(lights=a.lights, decals=not a.no_decals, emission=not a.no_emission, pools=not a.no_pools,
                shadows=not a.no_shadows, brushed=bool(getattr(a, "props", False)) and not getattr(a, "no_brushed", False),
                env=bool(getattr(a, "env", False)), style=float(getattr(a, "style", 0.0) or 0.0))


# ------------------------------------------------------------------ numpy renderer
def _synth_one(job):
    seed, res, opts = job[:3]
    props = len(job) > 3 and job[3]
    synth.configure(**opts)
    s = synth.sample(res, seed)
    r = dict(render=s["render"], albedo=s["albedo"], normal=s["normal"], emissive=s["emissive"],
             decal=s["decal"], height=s["height"],
             meta=dict(seed=int(seed), kind=s["kind"], el=math.degrees(s["light"]["el"]), az=math.degrees(s["light"]["az"]),
                       **({"style": s["style"]} if "style" in s else {})))
    if props:
        r["extras"] = encode_props(s["shadow"], s["ao"], s["roughness"], s["metal"], s["gt"])
    return r


# ------------------------------------------------------------------ Blender Cycles
def blender_cmd(a):
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender_passes.py")
    if a.blender:
        return [a.blender, "-b", "-P", script, "--"]
    try:
        import bpy  # noqa: F401  (pip bpy)
        return [sys.executable, script]
    except ImportError:
        return ["blender", "-b", "-P", script, "--"]


def _save_png(path, a, grey=False):
    from PIL import Image
    a = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(a, "L" if grey else "RGB").save(path)


def tonemap(x, expo):
    x = np.clip(x, 0, None) * expo
    y = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)
    return synth.lin_to_srgb(np.clip(y, 0, 1))


def _blender_one(job):
    seed, res, opts, a = job
    synth.configure(**opts)
    h, alb, rough, metal, emis, decal, kind, rng = synth.material(res, seed)
    gt = dict(synth._GT)
    with tempfile.TemporaryDirectory() as tmp:
        np.save(os.path.join(tmp, "h.npy"), h.astype(np.float32))
        _save_png(os.path.join(tmp, "albedo.png"), alb)
        _save_png(os.path.join(tmp, "rough.png"), rough, grey=True)
        _save_png(os.path.join(tmp, "metal.png"), metal, grey=True)
        cmd = blender_cmd(a) + ["--height", os.path.join(tmp, "h.npy"), "--albedo", os.path.join(tmp, "albedo.png"),
                                "--roughness_map", os.path.join(tmp, "rough.png"), "--metallic_map", os.path.join(tmp, "metal.png"),
                                "--res", str(res), "--samples", str(a.samples), "--seed", str(seed), "--device", a.device,
                                "--ao_distance_px", str(getattr(a, "ao_distance", 32.0)),
                                "--out", os.path.join(tmp, "out")]
        if emis.max() > 0:
            _save_png(os.path.join(tmp, "emis.png"), emis / 6.0)
            cmd += ["--emission", os.path.join(tmp, "emis.png"), "--emission_strength", "6"]
        if opts["lights"] == "white":
            cmd.append("--white")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Blender failed for seed {seed}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        p = np.load(os.path.join(tmp, "out", "passes.npz"))
        n = p["normal"].astype(np.float32)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8
        expo = rng.uniform(0.6, 1.8)
        img = tonemap(p["combined"], expo) + rng.normal(0, rng.uniform(0.0, 0.01), (res, res, 3))
        alb_out = synth.lin_to_srgb(np.clip(p["albedo"], 0, 1))
        em = np.clip(p["emission"].max(-1) / 2, 0, 1) if "emission" in p else np.clip(emis.max(-1) / 2, 0, 1)
        r = dict(render=np.clip(img, 0, 1), albedo=alb_out, normal=n, emissive=em, decal=decal, height=h - h.mean(),
                 meta=dict(seed=int(seed), kind=kind, el=math.degrees(float(p["el"])), az=math.degrees(float(p["az"])),
                           renderer="cycles"))
        if getattr(a, "props", False):   # ray-traced AO and shadow from Cycles, the rest from the generator
            r["extras"] = encode_props(np.clip(p["shadow"], 0, 1), np.clip(p["ao"].mean(-1) if p["ao"].ndim == 3 else p["ao"], 0, 1),
                                       rough, metal, gt)
        return r


def check_blender(a):
    """Renders one 128 px sample and compares Blender's normal pass with the height field's own normals."""
    a.samples = min(a.samples, 16)
    t = time.time()
    out = _blender_one((3, 128, synth_options(a), a))
    h = synth.material(128, 3)[0]
    ref = synth.normals_from_height(h)
    ang = np.degrees(np.arccos(np.clip((out["normal"] * ref).sum(-1), -1, 1)))
    inner = ang[4:-4, 4:-4]
    flip_y = out["normal"] * np.array([1, -1, 1])
    ang_f = np.degrees(np.arccos(np.clip((flip_y * ref).sum(-1), -1, 1)))[4:-4, 4:-4]
    print(f"Blender render 128 px in {time.time() - t:.1f} s")
    print(f"normal pass vs height normals: mean {inner.mean():.2f} deg, median {np.median(inner):.2f} deg "
          f"(with green flipped: {ang_f.mean():.2f} deg)")
    ok = inner.mean() < 8 and inner.mean() < ang_f.mean()
    print("orientation OK" if ok else "orientation looks WRONG: check the image row order / green channel")
    _save_png("blender_check_render.png", out["render"])
    _save_png("blender_check_normal.png", out["normal"] * 0.5 + 0.5)
    return ok


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["synth", "blender"], default="synth")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--split", choices=list(SPLIT_SEED), default="train")
    ap.add_argument("--seed0", type=int, default=None, help="first seed (default from --split)")
    ap.add_argument("--shard-size", type=int, default=500)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--keep-height", action="store_true")
    ap.add_argument("--lights", choices=["colour", "white"], default="colour")
    ap.add_argument("--no-decals", action="store_true")
    ap.add_argument("--no-emission", action="store_true")
    ap.add_argument("--no-pools", action="store_true")
    ap.add_argument("--no-shadows", action="store_true")
    ap.add_argument("--props", action="store_true", help="also store ground truth for shadow, AO, roughness, metal, parts, "
                    "emitters, flow, thickness and height (and add brushed-metal panels)")
    ap.add_argument("--no-brushed", action="store_true", help="with --props: no brushed-metal panels")
    ap.add_argument("--env", action="store_true", help="environment reflections (metal reads as metal); off = the earlier data")
    ap.add_argument("--style", type=float, default=0.0, help="share of the pictures repainted in a painted-art style (stylize.py)")
    ap.add_argument("--ao-distance", type=float, default=32.0, help="Blender: AO ray length in pixels")
    # Blender
    ap.add_argument("--blender", default=None, help="path to a Blender binary (default: pip bpy, else `blender`)")
    ap.add_argument("--device", default="CPU", choices=["CPU", "GPU"])
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--check", action="store_true", help="Blender: one test render and an orientation check")
    a = ap.parse_args()

    if a.check:
        sys.exit(0 if check_blender(a) else 1)
    if not a.out:
        ap.error("--out is required")
    opts = synth_options(a)
    seed0 = SPLIT_SEED[a.split] if a.seed0 is None else a.seed0
    seeds = list(range(seed0, seed0 + a.n))
    if a.source == "blender" and a.device == "GPU" and a.workers > 1:
        print("GPU rendering: using 1 worker (Cycles already uses the whole GPU)")
        a.workers = 1
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(vars(a), synth_options=opts), open(os.path.join(a.out, "generation.json"), "w"), indent=1)

    t0, done = time.time(), 0
    for s0 in range(0, len(seeds), a.shard_size):
        path = os.path.join(a.out, f"shard_{s0 // a.shard_size:05d}")
        if os.path.exists(os.path.join(path, "meta.json")):
            done += len(seeds[s0:s0 + a.shard_size])
            print(f"{path} exists, skipped")
            continue
        chunk = seeds[s0:s0 + a.shard_size]
        jobs = [(s, a.res, opts, a.props) if a.source == "synth" else (s, a.res, opts, a) for s in chunk]
        fn = _synth_one if a.source == "synth" else _blender_one
        w = ShardWriter(path, a.res, a.source, dict(opts, renderer="numpy" if a.source == "synth" else "cycles", props=a.props),
                        a.keep_height or a.props)
        if a.workers > 1:
            with Pool(a.workers) as pool:
                for r in pool.imap(fn, jobs, chunksize=4):
                    w.add(r["render"], r["albedo"], r["normal"], r["emissive"], r["decal"], r["height"], r.get("extras"), **r["meta"])
        else:
            for job in jobs:
                r = fn(job)
                w.add(r["render"], r["albedo"], r["normal"], r["emissive"], r["decal"], r["height"], r.get("extras"), **r["meta"])
        done += w.close()
        el = time.time() - t0
        print(f"{path}: {done}/{len(seeds)} samples, {el / max(1, done):.2f} s/sample, eta {el / max(1, done) * (len(seeds) - done) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
