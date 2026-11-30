"""
One command per stage for retraining the generator's network on your own GPU (Windows, Linux, macOS), and for
checking the result against the shipped model before you use it.

    python local_train.py check   --preset medium      # GPU, packages, free disk against what the preset needs
    python local_train.py plan    --preset medium      # every step, with sizes
    python local_train.py data    --preset medium      # procedural data, ambientCG materials, their shards
    python local_train.py train   --preset medium      # xs_ft: fine-tune of the shipped model; m: a 4x wider model from scratch
    python local_train.py validate --preset medium [--art my_art]     # scores, picture sheets, REPORT.md, ONNX exports
    python local_train.py all     --preset medium      # data + train + validate
    python local_train.py export  --preset medium [--art my_art]     # only the PBR map sets (validate makes them too)
    python local_train.py view    --preset medium      # the A/B PBR viewer in your browser (http://localhost:8765)

Presets: quick (minutes, a smoke test; numbers meaningless), medium (about 20 GB of disk), full (about 38 GB).
'--continue-from medium' on the full preset starts m from medium's m (half the steps) instead of from scratch.
Finished steps are skipped when you run a stage again (delete the step's folder to redo it). Every command is
logged to runs/local/<preset>/commands.log. What the two models are for:

  xs_ft  the shipped network (1.2 M parameters) fine-tuned with real materials, environment reflections and
         mosaics: same speed in Unity, the quickest to try.
  m      a wider network (about 4x the parameters) trained from scratch on the same data: the one meant to
         improve the normal maps too; slower in Unity (the generator runs it once per image).

Validation compares both with the shipped v3 on: procedural test images (v3's own domain), held-out real
materials (normals, albedo, AO, roughness, metal), the same materials as mosaics and with reflections, and
optionally your own pictures (--art folder: roughness / metal sheets). REPORT.md says which model to try, and
results/local/<preset>/pbr holds every model's maps for your pictures and some test samples, for the browser
viewer, Unity (Tools > Texture Maps > PBR Preview) or any glTF viewer.
"""
import argparse, glob, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
MB_PER_SAMPLE = 1.5          # one 256 px shard sample with property targets (measured)
MB_PER_MATERIAL = 5.0        # one ambientCG material at 1K PNG, the maps kept (estimate)

PRESETS = {
    "quick": dict(procedural=200, test=60, materials=16, test_share=0.25, crops=4, mosaics=60, xs_steps=100, m_steps=60, batch=8, crop=128),
    "medium": dict(procedural=8000, test=300, materials=200, test_share=0.1, crops=10, mosaics=1500, xs_steps=10000, m_steps=40000, batch=16, crop=256),
    "full": dict(procedural=16000, test=300, materials=400, test_share=0.1, crops=10, mosaics=3000, xs_steps=15000, m_steps=60000, batch=16, crop=256),
    # painted-art fine-tune of full's m: full's data plus stylized procedural images, stylized materials and mosaics,
    # Blender scenes (if Blender is found) and your labelled pictures (--labels); see docs/labeling.md
    "style": dict(base="full", style_procedural=4000, style_test=200, style_crops=4, style_mosaics=1500, scenes=2000, scene_tests=200,
                  style_steps=20000, batch=16, crop=256),
    "style_quick": dict(base="quick", style_procedural=60, style_test=20, style_crops=2, style_mosaics=20, scenes=6, scene_tests=3,
                        style_steps=40, batch=8, crop=128),
}


def preset_params(name):
    """A style preset carries its base preset's settings, so the base data steps (and their recipes) are identical."""
    P = dict(PRESETS[name])
    if "base" in P:
        P = dict(PRESETS[P["base"]], **P)
    return P


def find_blender(path=None):
    """The command that runs blender_scenes.py: --blender, `blender` on the PATH, a standard Windows / macOS install,
    or the pip bpy module in this Python. None if there is none."""
    cands = [path] if path else []
    w = shutil.which("blender")
    if w:
        cands.append(w)
    for pat in (r"C:\Program Files\Blender Foundation\Blender*\blender.exe", "/Applications/Blender.app/Contents/MacOS/Blender"):
        cands += sorted(glob.glob(pat), reverse=True)
    for c in cands:
        if c and os.path.exists(c):
            return [c, "-b", "-P", "blender_scenes.py", "--"]
    try:
        r = subprocess.run([PY, "-c", "import bpy"], capture_output=True, timeout=120)
        if r.returncode == 0:
            return [PY, "blender_scenes.py"]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def paths(preset):
    d = os.path.join(HERE, "data", "local", preset)
    r = os.path.join(HERE, "runs", "local", preset)
    res = os.path.join(HERE, "results", "local", preset)
    return d, r, res


def glob_of(d, name):
    return os.path.join(d, name, "shard_*")


def datasets(P, d, workers, X=None):
    """name -> (approx samples, command list or None = not available); order matters (materials before their shards).
    X: options of the style presets: labels (folder), blender (command prefix or None), device."""
    X = X or {}
    mats = os.path.join(d, "mats")
    n_test_mat = max(2, int(P["materials"] * P["test_share"]))
    n_train_mat = P["materials"] - n_test_mat
    gen = [PY, "data_gen.py", "--source", "synth", "--props", "--res", "256", "--workers", str(workers)]
    pm = [PY, "pbr_materials.py", "--res", "256"]
    steps = [
        ("proc_train", P["procedural"], gen + ["--env", "--split", "train", "--n", str(P["procedural"]), "--out", os.path.join(d, "proc_train")]),
        ("proc_val", 64, gen + ["--split", "val", "--n", "64", "--out", os.path.join(d, "proc_val")]),
        ("proc_test", P["test"], gen + ["--split", "test", "--n", str(P["test"]), "--out", os.path.join(d, "proc_test")]),
        ("proc_test_env", P["test"] // 2, gen + ["--env", "--split", "test", "--seed0", "7500000", "--n", str(P["test"] // 2), "--out", os.path.join(d, "proc_test_env")]),
        ("mats", 0, [PY, os.path.join("tools", "fetch_ambientcg.py"), "--out", mats, "--limit", str(P["materials"]), "--res", "1K",
                     "--test-share", str(P["test_share"])]),
        ("mat_train", n_train_mat * P["crops"], pm + ["--src", os.path.join(mats, "train"), "--split", "train", "--crops", str(P["crops"]), "--env",
                                                      "--out", os.path.join(d, "mat_train")]),
        ("mat_mosaic", P["mosaics"], pm + ["--src", os.path.join(mats, "train"), "--split", "train", "--crops", "6", "--env", "--mosaic", str(P["mosaics"]),
                                           "--mosaic-only", "--backdrops", "0.35", "--out", os.path.join(d, "mat_mosaic")]),
        ("mat_test", n_test_mat * 6, pm + ["--src", os.path.join(mats, "test"), "--split", "test", "--crops", "6", "--out", os.path.join(d, "mat_test")]),
        ("mat_test_env", n_test_mat * 6, pm + ["--src", os.path.join(mats, "test"), "--split", "test", "--crops", "6", "--env", "--out", os.path.join(d, "mat_test_env")]),
        ("mat_test_mosaic", 150 if P["materials"] > 20 else 20, pm + ["--src", os.path.join(mats, "test"), "--split", "test", "--crops", "8", "--env",
                                                                      "--mosaic", str(150 if P["materials"] > 20 else 20), "--mosaic-only", "--backdrops", "0.5",
                                                                      "--out", os.path.join(d, "mat_test_mosaic")]),
    ]
    if "style_procedural" not in P:
        return steps
    # the painted-art data (stylize.py), exact labels throughout
    n_mos = 150 if P["materials"] > 20 else 20
    steps += [
        ("proc_style", P["style_procedural"], gen + ["--env", "--style", "0.7", "--split", "train", "--seed0", "3000000", "--n", str(P["style_procedural"]),
                                                     "--out", os.path.join(d, "proc_style")]),
        ("proc_style_test", P["style_test"], gen + ["--env", "--style", "1.0", "--split", "test", "--seed0", "7600000", "--n", str(P["style_test"]),
                                                   "--out", os.path.join(d, "proc_style_test")]),
        ("mat_style", n_train_mat * P["style_crops"], pm + ["--src", os.path.join(mats, "train"), "--split", "train", "--crops", str(P["style_crops"]),
                                                            "--env", "--style", "0.7", "--seed", "1", "--out", os.path.join(d, "mat_style")]),
        ("mat_style_mosaic", P["style_mosaics"], pm + ["--src", os.path.join(mats, "train"), "--split", "train", "--crops", "4", "--env", "--style", "0.7",
                                                       "--mosaic", str(P["style_mosaics"]), "--mosaic-only", "--backdrops", "0.35", "--seed", "2",
                                                       "--out", os.path.join(d, "mat_style_mosaic")]),
        ("mat_style_test", n_mos, pm + ["--src", os.path.join(mats, "test"), "--split", "test", "--crops", "8", "--env", "--style", "1.0",
                                        "--mosaic", str(n_mos), "--mosaic-only", "--backdrops", "0.5", "--seed", "1", "--out", os.path.join(d, "mat_style_test")]),
    ]
    bl = X.get("blender")
    dev = X.get("device", "GPU")
    for tag, n, seed0, side, styles, photo, seed in (("", P["scenes"], 0, "train", 2, 0.25, 0), ("_test", P["scene_tests"], 10_000_000, "test", 1, 0.5, 1)):
        extra = []
        if side == "train" and X.get("library"):          # material libraries and imported models join the training scenes
            extra += ["--library", os.path.abspath(X["library"]), "--library-share", "0.4"]
        if side == "train" and X.get("models"):
            extra += ["--models", os.path.abspath(X["models"]), "--model-share", "0.3"]
        steps.append(("scenes" + tag, n, None if bl is None else bl + ["--out", os.path.join(d, "scenes" + tag), "--n", str(n), "--seed0", str(seed0),
                                                                       "--res", "256", "--mats", os.path.join(mats, side), "--device", dev] + extra))
        steps.append(("blender_style" + tag, int(n * (styles + photo)), None if bl is None else
                      [PY, "scenes_to_shards.py", "--scenes", os.path.join(d, "scenes" + tag), "--out", os.path.join(d, "blender_style" + tag),
                       "--styles", str(styles), "--photo", str(photo), "--seed", str(seed)]))
    if X.get("labels"):
        steps.append(("art", 0, [PY, "art_labels.py", "--root", os.path.abspath(X["labels"]), "--out", os.path.join(d, "art")]))
    return steps


def trainings(P, d, r, cont=None, existing_only=False):
    """cont: the runs folder of an earlier preset (--continue-from): m then starts from that preset's m with a fresh,
    lower learning-rate schedule over half the steps, instead of from scratch. xs_ft always starts from v3.
    A style preset trains one model, m_style, from cont's m on the base data plus the painted-art data;
    existing_only drops the data sets that were not made (no Blender, no labels)."""
    if "style_procedural" in P:
        sets = [("proc_train", 0.2), ("mat_train", 0.1), ("mat_mosaic", 0.1), ("proc_style", 0.15), ("mat_style", 0.1),
                ("mat_style_mosaic", 0.1), ("blender_style", 0.15), (os.path.join("art", "art_train"), 0.1)]
        if existing_only:
            sets = [(n, w) for n, w in sets if glob.glob(glob_of(d, n))]
        steps = P["style_steps"]
        init = os.path.join(cont, "m", "ckpt_last.pt") if cont else "<the base preset's m>"
        return [("m_style", steps, [PY, "train.py", "--name", "m_style", "--width", "m", "--init", init, "--steps", str(steps),
                                    "--lr", "3e-4", "--min-lr", "1e-5", "--warmup", "300", "--ema", "0.999", "--val-every", str(max(20, steps // 8)),
                                    "--props", "--train"] + [glob_of(d, n) for n, _ in sets] + ["--train-weights"] + [str(w) for _, w in sets] +
                 ["--photo-aug", "0.3", "--batch", str(P["batch"]), "--crop", str(P["crop"]), "--val", glob_of(d, "proc_val"), "--out", r])]
    train = [glob_of(d, "proc_train"), glob_of(d, "mat_train"), glob_of(d, "mat_mosaic")]
    common = ["--props", "--train"] + train + ["--train-weights", "0.5", "0.2", "0.3", "--photo-aug", "0.4", "--batch", str(P["batch"]),
              "--crop", str(P["crop"]), "--val", glob_of(d, "proc_val"), "--out", r]
    runs = [
        ("xs_ft", P["xs_steps"], [PY, "train.py", "--name", "xs_ft", "--width", "xs", "--init", os.path.join("models", "pbr_net_v3.pt"),
                                  "--steps", str(P["xs_steps"]), "--lr", "5e-4", "--min-lr", "2e-5", "--ema", "0.998",
                                  "--val-every", str(max(100, P["xs_steps"] // 5))] + common),
    ]
    if cont:
        steps = P["m_steps"] // 2
        runs.append(("m", steps, [PY, "train.py", "--name", "m", "--width", "m", "--init", os.path.join(cont, "m", "ckpt_last.pt"), "--steps", str(steps),
                                  "--lr", "5e-4", "--min-lr", "2e-5", "--warmup", "500", "--ema", "0.999", "--val-every", str(max(100, steps // 8))] + common))
    else:
        runs.append(("m", P["m_steps"], [PY, "train.py", "--name", "m", "--width", "m", "--steps", str(P["m_steps"]), "--ema", "0.999",
                                         "--val-every", str(max(100, P["m_steps"] // 8))] + common))
    return runs


def disk_plan(P):
    rows = []
    for name, n, _ in datasets(P, "", 1):
        gb = (P["materials"] * MB_PER_MATERIAL if name == "mats" else n * (0.7 if name.startswith("scenes") else MB_PER_SAMPLE)) / 1024
        rows.append((name, n, gb))
    rows.append(("runs (checkpoints, logs)", 0, 0.3))
    rows.append(("results (reports, sheets, ONNX)", 0, 0.1))
    return rows


# ------------------------------------------------------------------ execution
class Runner:
    def __init__(self, log, dry):
        self.log, self.dry = log, dry
        os.makedirs(os.path.dirname(log), exist_ok=True)

    def run(self, cmd):
        line = subprocess.list2cmdline(cmd) if os.name == "nt" else " ".join(cmd)
        print("$ " + line, flush=True)
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")
        if self.dry:
            return
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        r = subprocess.run(cmd, cwd=HERE, env=env)
        if r.returncode:
            raise SystemExit(f"command failed ({r.returncode}): {line}")


def done_marker(path):
    return os.path.join(path, ".done")


def recipe(cmd, d):
    """What a data step makes: its command without the interpreter, the worker count and the data folder's own
    location (none of which change the data), so a moved data folder is still recognised."""
    root = os.path.abspath(d).replace("\\", "/").rstrip("/")
    out, skip = [], False
    for i, x in enumerate(cmd[1:]):
        if skip:
            skip = False
            continue
        if x == "--workers":
            skip = True
            continue
        x = x.replace("\\", "/")
        out.append("<data>" + x[len(root):] if x.startswith(root) else x)
    return out


def labels_fingerprint(folder):
    """Changes whenever a labelled picture is added, removed or edited (so the art step is made again)."""
    import hashlib
    h = hashlib.md5()
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        for f in sorted(files):
            st = os.stat(os.path.join(root, f))
            h.update(f"{os.path.relpath(os.path.join(root, f), folder)}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def stage_data(P, d, R, workers, X=None):
    print(f"[data] the images are rendered on the CPU ({workers} processes); the GPU is used by training and validation")
    steps = datasets(P, d, workers, X)
    recipes = {name: (recipe(cmd, d) if cmd else None) for name, _, cmd in steps}
    for name in recipes:                             # the material shards depend on which materials were downloaded
        if recipes[name] is None:
            continue
        if name.startswith(("mat_", "scenes")):
            recipes[name] = recipes[name] + ["<from>"] + recipes["mats"]
        if name.startswith("blender_style") and recipes.get(name.replace("blender_style", "scenes")):
            recipes[name] = recipes[name] + ["<from>"] + recipes[name.replace("blender_style", "scenes")]
        if name == "art":
            recipes[name] = recipes[name] + ["<labels>", labels_fingerprint(X["labels"])]
    for name, n, cmd in steps:
        out = os.path.join(d, name)
        if cmd is None:
            why = "Blender not found (install Blender 4.2+, or give --blender <path to blender.exe>)" if name.startswith(("scenes", "blender")) else "not available"
            print(f"[data] {name}: skipped, {why}")
            continue
        if os.path.exists(done_marker(out)):
            try:
                made = json.load(open(done_marker(out), encoding="utf-8")).get("recipe")
            except (OSError, ValueError):
                made = None                          # a marker from an earlier version: trust it
            if made is None or made == recipes[name]:
                print(f"[data] {name}: done, skipped")
                continue
            # the same data folder used by another preset (more samples, more materials): make it again
            print(f"[data] {name}: made with other settings, " + ("extending" if name == "mats" else "making it again"))
            if not R.dry:
                os.remove(done_marker(out))
                if name.startswith("scenes") and os.path.isdir(out):
                    shutil.rmtree(out)                   # other scene settings: render again (an interrupted run resumes)
        side = "test" if name.startswith("mat_test") else "train"
        if name.startswith("mat_") and not R.dry and not glob.glob(os.path.join(d, "mats", side, "*")):
            raise SystemExit(f"[data] {name}: no materials in {os.path.join(d, 'mats', side)} (did the download work?)")
        if os.path.isdir(out) and name != "mats" and not name.startswith("scenes"):
            shutil.rmtree(out)                       # an unfinished earlier attempt (Blender scenes resume instead)
        t = time.time()
        R.run(cmd)
        if not R.dry:
            os.makedirs(out, exist_ok=True)
            with open(done_marker(out), "w", encoding="utf-8") as f:
                f.write(json.dumps(dict(seconds=round(time.time() - t, 1), workers=workers, recipe=recipes[name])))


def stage_train(P, d, r, R, which, allow_cpu, preset, cont=None):
    m = machine()
    print(f"[train] {device_line(m)}")
    if not m["cuda"] and not R.dry:
        if not preset.endswith("quick") and not allow_cpu:
            raise SystemExit("[train] no CUDA GPU: training would take days on the CPU. Fix PyTorch (see the line above), "
                             "or add --allow-cpu to train anyway.")
        print("[train] running on the CPU (quick preset / --allow-cpu)")
    if cont and not os.path.exists(os.path.join(cont, "m", "ckpt_last.pt")) and not R.dry:
        raise SystemExit(f"[train] --continue-from: no m checkpoint in {os.path.join(cont, 'm')}")
    for name, steps, cmd in trainings(P, d, r, cont, existing_only=not R.dry):
        if which and name not in which:
            continue
        out = os.path.join(r, name)
        rec = recipe(cmd, d)
        if os.path.exists(done_marker(out)):
            try:
                made = json.load(open(done_marker(out), encoding="utf-8")).get("recipe")
            except (OSError, ValueError, AttributeError):
                made = None                          # an empty marker from an earlier version: trust it
            if made is None or made == rec:
                print(f"[train] {name}: done, skipped")
                continue
            print(f"[train] {name}: trained on other data or settings (e.g. labelled pictures added): training again")
        R.run(cmd)
        if not R.dry:
            with open(done_marker(out), "w", encoding="utf-8") as f:
                f.write(json.dumps(dict(recipe=rec)))


def finished_models(r):
    models = [("v3", os.path.join(HERE, "models", "pbr_net_v3.pt"))]
    for name in ("xs_ft", "m", "m_style"):
        ck = os.path.join(r, name, "ckpt_last.pt")
        if os.path.exists(ck):
            models.append((name, ck))
    return models


def stage_validate(P, d, r, res, R, art, cycles, preset="", compare=None, base_model=None, labels=None):
    os.makedirs(res, exist_ok=True)
    m = machine()
    print(f"[validate] {device_line(m)} (network inference; the classical methods and the scores run on the CPU)")
    models = finished_models(r)
    own = len(models)
    if base_model and os.path.exists(base_model[1]):   # a style preset: the model it started from, scored alongside
        models.append(base_model)
    for spec in compare or []:                       # other models to score alongside, e.g. medium_m=runs/local/medium/m/ckpt_last.pt
        name, _, path = spec.partition("=")
        if not os.path.exists(path):
            raise SystemExit(f"--compare {spec}: no such checkpoint")
        models.append((name, os.path.abspath(path)))
    names, cks = [m[0] for m in models], [m[1] for m in models]
    if len(models) == 1:
        print("[validate] no trained model yet: comparing the shipped v3 with itself")
    # materials (and normals, albedo, AO, glow) on every test set there is
    sets = [("procedural", glob_of(d, "proc_test")), ("procedural_env", glob_of(d, "proc_test_env")), ("real", glob_of(d, "mat_test")),
            ("real_env", glob_of(d, "mat_test_env")), ("real_mosaic", glob_of(d, "mat_test_mosaic")),
            ("procedural_style", glob_of(d, "proc_style_test")), ("real_style", glob_of(d, "mat_style_test")),
            ("blender_style", glob_of(d, "blender_style_test")), ("art", glob_of(d, os.path.join("art", "art_test")))]
    if cycles:
        sets.append(("cycles", cycles))
    for tag, g in sets:
        if not glob.glob(g):
            print(f"[validate] {tag}: no test data, skipped")
            continue
        R.run([PY, "evaluate_materials.py", "--test", g, "--models"] + cks + ["--names"] + names + ["--out", os.path.join(res, f"materials_{tag}.json")])
    # normals: the full normal-map evaluation (strength fit, paint edges, bands, CIs), network and hybrid
    meth = ["flat"]
    for n, ck in models:
        meth += [f"net:{ck}", f"hybrid:{ck}@0.35", f"hybrid:{ck}@0.15"]
    for tag, g in (("procedural", glob_of(d, "proc_test")), ("real", glob_of(d, "mat_test")), ("procedural_style", glob_of(d, "proc_style_test"))):
        if glob.glob(g):
            R.run([PY, "evaluate.py", "--test", g, "--methods"] + meth + ["--out", os.path.join(res, f"normals_{tag}.json"), "--tag", tag])
    # your pictures
    pics = art_pictures(art)
    if labels and os.path.isdir(os.path.join(labels, "test")):      # your labelled test pictures, in the viewer too
        from export_pbr import find_pictures
        pics += [p for p in find_pictures(os.path.join(labels, "test")) if not os.path.splitext(p)[0].lower().endswith(("_metal", "_rough"))]
    if pics:
        R.run([PY, "material_compare.py"] + pics + ["--models"] + cks + ["--names"] + names + ["--out", os.path.join(res, "compare_art.jpg"), "--save-maps"])
    # map sets for a PBR renderer: the viewer, Unity (Tools > Texture Maps > PBR Preview), any glTF viewer
    stage_export(d, res, R, models, pics, style="style_procedural" in P)
    # ONNX for Unity (this preset's models; the --compare ones were exported by their own run)
    for n, ck in models[1:own]:
        R.run([PY, "export.py", ck, "--out", os.path.join(res, f"pbr_net_{n}.onnx")])
    if not R.dry:
        report(res, models, d=d, preset=preset, ref=base_model[0] if base_model and os.path.exists(base_model[1]) else "v3")


def art_pictures(art):
    """Every picture in the --art folder and its sub-folders (png, jpg, webp, tga, bmp, tif)."""
    if not art:
        return []
    if not os.path.isdir(art):
        raise SystemExit(f"--art {art}: not a folder")
    from export_pbr import find_pictures, describe_folder, PICTURE_EXT
    pics = find_pictures(art)
    if pics:
        print(f"[art] {len(pics)} pictures in {art}")
    else:
        print(f"[art] no pictures in {art} ({', '.join(PICTURE_EXT)}); it holds: {describe_folder(art)}")
    return pics


def stage_export(d, res, R, models, pics, pick=6, style=False):
    """Every model's maps for your pictures and for a few held-out test samples (with their real maps as 'truth')."""
    names = ("mat_test_mosaic", "mat_test_env") + (("mat_style_test", "blender_style_test") if style else ())
    tests = [g for g in (glob_of(d, n) for n in names) if glob.glob(g)]
    if not pics and not tests:
        print("[export] no pictures (--art) and no test data: nothing to export")
        return
    out = os.path.join(res, "pbr")
    cmd = [PY, "export_pbr.py", "--models"] + [m[1] for m in models] + ["--names"] + [m[0] for m in models] + ["--out", out]
    if pics:
        cmd += ["--images"] + pics
    if tests:
        cmd += ["--shards"] + tests + ["--pick", str(pick)]
    R.run(cmd)


def report(res, models, d=None, preset="", ref="v3"):
    def load(p):
        try:
            return json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError):
            return None
    names = [m[0] for m in models]
    label = {"flat": "flat (no relief)"}
    for n, ck in models:
        label[f"net:{ck}"] = f"{n} network (the generator's Learned)"
        label[f"hybrid:{ck}@0.35"] = f"{n} hybrid, fine detail 0.35 (the generator's default _normal)"
        label[f"hybrid:{ck}@0.15"] = f"{n} hybrid, fine detail 0.15"
    md = ["# Local training: validation", "", time.strftime("%Y-%m-%d %H:%M") + (f", preset {preset}" if preset else ""), ""]
    if preset.endswith("quick"):
        md += ["> **Smoke test.** The quick preset trains for a few hundred steps at most, to prove that the chain runs on this",
               "> machine. Its scores say nothing about the method; the m model in particular is barely started.", ""]
    mc = machine()
    md += ["## Machine and time", "", f"- Validation ran with: {device_line(mc)}"]
    for n, ck in models[1:]:
        sj = load(os.path.join(os.path.dirname(ck), "summary.json"))
        cj = load(os.path.join(os.path.dirname(ck), "config.json")) or {}
        if sj:
            md.append(f"- Training {n}: {sj['steps']} steps in {sj['seconds'] / 60:.1f} min ({sj['seconds_per_step']:.3f} s/step) on "
                      f"{sj.get('device_name', sj.get('device'))}, mixed precision {sj.get('mixed_precision')}")
        else:
            dev = cj.get("device_name") or cj.get("device", "unknown device")
            md.append(f"- Training {n}: on {dev} (no summary.json: trained with an older train.py, or not finished)")
    if d:
        rows = []
        for name in ("proc_train", "proc_val", "proc_test", "proc_test_env", "mats", "mat_train", "mat_mosaic", "mat_test", "mat_test_env", "mat_test_mosaic"):
            try:
                t = json.load(open(done_marker(os.path.join(d, name)), encoding="utf-8"))
                rows.append(f"{name} {t['seconds'] / 60:.1f} min")
            except (OSError, ValueError, KeyError):
                pass
        if rows:
            md.append("- Data (CPU): " + ", ".join(rows))
        mats = os.path.join(d, "mats")
        for side in ("train", "test"):
            f = os.path.join(mats, side)
            if os.path.isdir(f):
                ms = os.listdir(f)
                def is_metal(folder):
                    j = load(os.path.join(folder, "source.json"))
                    if j and "metal_share" in j:
                        return j["metal_share"] > 0.05
                    return any(x.startswith("metallic") for x in os.listdir(folder))
                nm = sum(is_metal(os.path.join(f, a)) for a in ms if os.path.isdir(os.path.join(f, a)))
                md.append(f"- Materials, {side}: {len(ms)} ({nm} with metal)")
    md.append("")
    verdict = {}
    for tag, title in (("procedural", "Procedural test (v3's own domain)"), ("real", "Held-out real materials (ambientCG)"),
                       ("procedural_style", "Procedural test, painted styles")):
        J = load(os.path.join(res, f"normals_{tag}.json"))
        if not J:
            continue
        md += [f"## Normals: {title}", "", "| method | error ° (95 % CI) | raw error ° | paint-edge ° | albedo RMSE | glow AP |", "|---|---|---|---|---|---|"]
        for k, v in J["results"].items():
            ci = v.get("err_ci95")
            ci_s = f" ({ci[0]:.2f}–{ci[1]:.2f})" if isinstance(ci, (list, tuple)) and len(ci) == 2 else ""
            md.append(f"| {label.get(k, k)} | {v.get('err', float('nan')):.2f}{ci_s} | {v.get('err_raw', float('nan')):.2f} | {v.get('paint_edge', float('nan')):.2f} | "
                      f"{v.get('albedo_rmse', float('nan')):.3f} | {v.get('glow_ap', float('nan')):.3f} |")
        md.append("")
    keys = [("rough_mae_pooled", "rough MAE"), ("rough_const_mae", "constant guess"), ("rough_r_pooled", "rough r"), ("metal_ap", "metal AP"),
            ("metal_base_rate", "metal share (= AP of a guess)"), ("metal_false_pos", "metal where none"), ("normal_deg", "normal °"),
            ("albedo_rmse", "albedo"), ("ao_mae", "AO MAE"), ("glow_ap", "glow AP")]
    S_all = {}
    titles = {"procedural_style": "procedural, painted styles", "real_style": "real materials, painted styles (mosaics with backdrops)",
              "blender_style": "Blender scenes, painted styles", "art": "your labelled art (test side)"}
    for tag in ("procedural", "procedural_env", "real", "real_env", "real_mosaic", "procedural_style", "real_style", "blender_style", "art", "cycles"):
        J = load(os.path.join(res, f"materials_{tag}.json"))
        if not J:
            continue
        S_all[tag] = {n: J["results"][n]["summary"] for n in J["results"]}
        md += [f"## Material heads: {titles.get(tag, tag)}", "", "| model | " + " | ".join(k[1] for k in keys) + " |", "|" + "---|" * (len(keys) + 1)]
        for n, S in S_all[tag].items():
            md.append(f"| {n} | " + " | ".join("–" if not isinstance(S.get(k), (int, float)) else f"{S[k]:.3f}" for k, _ in keys) + " |")
        md.append("")
        groups = sorted({g for S in S_all[tag].values() for g in (S.get("groups") or {})})
        if groups:
            md += ["Per group (metal AP / share of the not-metal pixels called metal):", "",
                   "| group | " + " | ".join(S_all[tag]) + " |", "|" + "---|" * (len(S_all[tag]) + 1)]
            for g in groups:
                cells = []
                for n, S in S_all[tag].items():
                    G = (S.get("groups") or {}).get(g, {})
                    cells.append(f"{G.get('metal_ap', float('nan')):.3f} / {G.get('metal_false_pos', float('nan')):.3f}" if G else "–")
                md.append(f"| {g} | " + " | ".join(cells) + " |")
            md.append("")
    # a plain verdict per trained model, against v3
    md += ["## Verdict", ""]
    import math
    caveats = []
    R_ = S_all.get("real", {}).get("v3", {})
    if R_ and not (R_.get("metal_base_rate", 0) > 0):
        caveats.append("The held-out real materials contain no metal, so metal could not be scored on them (more materials, "
                       "or the metal search of fetch_ambientcg.py, fix this).")
    if R_ and R_.get("rough_const_mae", 1) < 0.05:
        caveats.append(f"Roughness hardly varies in the held-out real materials (a constant guess is off by only "
                       f"{R_['rough_const_mae']:.3f}), so the roughness scores there say little.")
    md += [f"Compared with **{ref}**" + (" (the model this one started from)" if ref != "v3" else "") + ":", ""]
    for n in [x for x in names if x not in (ref, "v3")]:
        notes, n_better, n_worse = [], 0, 0
        for tag, key, better, tol, what in (("art", "metal_ap", "higher", 0.01, "metal on your labelled art"),
                                             ("art", "metal_false_pos", "lower", 0.005, "metal called where there is none (your art)"),
                                             ("real_style", "metal_ap", "higher", 0.01, "metal on painted-style real materials"),
                                             ("real_style", "metal_false_pos", "lower", 0.005, "metal called where there is none (painted styles)"),
                                             ("blender_style", "metal_ap", "higher", 0.01, "metal on painted Blender scenes"),
                                             ("procedural_style", "normal_deg", "lower", 0.3, "normals on painted-style images"),
                                             ("real", "normal_deg", "lower", 0.1, "normals on real materials"),
                                             ("procedural", "normal_deg", "lower", 0.3, "normals on procedural images"),
                                             ("real", "albedo_rmse", "lower", 0.003, "albedo on real materials"),
                                             ("real", "metal_ap", "higher", 0.01, "metal on real materials"),
                                             ("real", "rough_mae_pooled", "lower", 0.005, "roughness on real materials"),
                                             ("procedural", "metal_ap", "higher", 0.01, "metal on procedural images"),
                                             ("procedural", "glow_ap", "higher", 0.02, "glow")):
            S = S_all.get(tag, {})
            if n not in S or ref not in S or key not in S[n] or key not in S[ref]:
                continue
            a, b = S[ref][key], S[n][key]
            if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
                notes.append(f"{what}: not scored")
                continue
            gain = (a - b) if better == "lower" else (b - a)
            if abs(gain) <= tol:
                notes.append(f"{what}: about the same ({a:.3f} → {b:.3f})")
            elif gain > 0:
                notes.append(f"{what}: better ({a:.3f} → {b:.3f})"); n_better += 1
            else:
                notes.append(f"{what}: worse ({a:.3f} → {b:.3f})"); n_worse += 1
        md.append(f"- **{n}**: " + ("; ".join(notes) if notes else "no scores"))
        if preset.endswith("quick"):
            md.append("  - smoke test: this model trained for a few hundred steps only; not one to use")
        elif n_worse == 0 and n_better > 0:
            md.append(f"  - worth trying in Unity: `pbr_net_{n}.onnx` (copy it into Assets, pick it in the generator window under Advanced → Model; check the lit preview, the rubber score and your art)")
        elif n_better == 0:
            md.append(f"  - not better than {ref} anywhere: keep {ref}")
        else:
            md.append(f"  - mixed: `pbr_net_{n}.onnx` is better at some things and worse at others; compare it in Unity before switching")
    if caveats:
        md += [""] + [f"- *{c}*" for c in caveats]
    md += ["", "Roughness: compare the MAE with the constant guess; metal: compare the AP with the metal share. A model that only "
           "matches those has not learned the property.", ""]
    if os.path.exists(os.path.join(res, "compare_art.jpg")):
        md += ["Your pictures: `compare_art.jpg` (picture, then roughness and metal per model; white = rough / metal).", ""]
    if os.path.exists(os.path.join(res, "pbr", "index.json")):
        md += ["## PBR preview", "",
               "Every model's maps for your pictures and for some held-out test samples (with the real maps as `truth`) are in "
               "`pbr/`, one folder per picture and model:",
               "",
               f"- in the browser: `python local_train.py view --preset {preset or 'medium'}` (two models side by side, same light; "
               "the light follows the mouse)",
               "- in Unity: Tools → Texture Maps → PBR Preview, pick the `pbr` folder (Built-in, URP or HDRP Lit materials)",
               "- anywhere else: each folder's `.glb` (a quad with the glTF PBR material), or the PNGs: `_metallic_smoothness` "
               "(Unity Standard / URP), `_mask_map` (HDRP), `_orm` (glTF, Unreal), `_material` (the generator's pack)", ""]
    try:
        mosaic_recipe = json.load(open(done_marker(os.path.join(d, "mat_test_mosaic")), encoding="utf-8")).get("recipe") or [] if d else []
    except (OSError, ValueError):
        mosaic_recipe = []
    if "real_mosaic" in S_all and "--backdrops" in mosaic_recipe:
        md += ["*real_mosaic: in about half of the samples one region is a painted backdrop (sky, haze, dust, a UI panel) that "
               "is neither lit nor metal; a model that calls such areas metal loses metal AP there.*", ""]
    open(os.path.join(res, "REPORT.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))
    print(f"\nwrote {os.path.join(res, 'REPORT.md')}")


def machine():
    """What this Python and PyTorch can use: the device training and the network evaluation will run on."""
    m = dict(python=sys.version.split()[0], executable=PY, torch=None, cuda_build=None, cuda=False, gpu=None, vram_gb=None, bf16=None)
    try:
        import torch
        m.update(torch=torch.__version__, cuda_build=torch.version.cuda, cuda=torch.cuda.is_available())
        if m["cuda"]:
            p = torch.cuda.get_device_properties(0)
            m.update(gpu=p.name, vram_gb=round(p.total_memory / 2**30, 1), bf16=torch.cuda.is_bf16_supported())
    except ImportError:
        pass
    return m


def device_line(m):
    if m["torch"] is None:
        return "PyTorch is not installed in this Python"
    if m["cuda"]:
        return f"GPU: {m['gpu']} ({m['vram_gb']} GB), PyTorch {m['torch']} with CUDA {m['cuda_build']}"
    if m["cuda_build"] is None:
        return (f"CPU only: this PyTorch ({m['torch']}) is a CPU build (pip's default on Windows). Replace it with the CUDA build: "
                f"\"{PY}\" -m pip uninstall -y torch, then \"{PY}\" -m pip install torch --index-url https://download.pytorch.org/whl/cu126")
    return f"CPU only: PyTorch {m['torch']} has CUDA {m['cuda_build']} but finds no GPU (driver, or CUDA_VISIBLE_DEVICES)"


def stage_check(P, d):
    ok = True
    m = machine()
    print(f"Python {m['python']} at {PY}")
    print(device_line(m))
    if m["cuda"]:
        print(f"  bf16: {'yes' if m['bf16'] else 'no (fp16 with loss scaling)'}")
    ok &= bool(m["cuda"])
    for mod in ("numpy", "scipy", "cv2", "PIL", "onnx", "onnxruntime", "matplotlib"):
        try:
            __import__(mod)
        except ImportError:
            print(f"missing: {mod}  (pip install -r requirements.txt)"); ok = False
    need = sum(g for name, _, g in disk_plan(P) if not os.path.exists(done_marker(os.path.join(d, name))))   # what is not made yet
    os.makedirs(d, exist_ok=True)
    free = shutil.disk_usage(d).free / 2**30
    print(f"disk: this preset still needs about {need:.0f} GB (steps already made not counted); {free:.0f} GB free on the drive of {d}")
    if free < need * 1.1:
        print("  not enough room: free some, or use --data-dir on another drive, or a smaller preset"); ok = False
    print("ready" if ok else "fix the lines above first")
    return ok


def main():
    try:                                         # a redirected Windows console is cp1252: never fail on a ° or →
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "plan", "data", "train", "validate", "all", "export", "view"])
    ap.add_argument("--preset", default="medium", choices=list(PRESETS))
    ap.add_argument("--only", nargs="*", default=None, help="train: only these models (xs_ft, m)")
    ap.add_argument("--art", default=None, help="validate: a folder of your own pictures (png / jpg) for roughness and metal sheets")
    ap.add_argument("--cycles", default=None, help="validate: a Cycles property test set glob (data_gen.py --source blender --props)")
    ap.add_argument("--data-dir", default=None, help="put the data on another drive (default data/local/<preset>)")
    ap.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 1)), help="CPU processes for data generation")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--compare", nargs="*", default=None, metavar="NAME=CKPT",
                    help="validate: also score these checkpoints, e.g. medium_m=runs/local/medium/m/ckpt_last.pt")
    ap.add_argument("--allow-cpu", action="store_true", help="train even without a CUDA GPU (medium / full take days on a CPU)")
    ap.add_argument("--continue-from", default=None, choices=list(PRESETS), metavar="PRESET",
                    help="train: start m from that preset's trained m (half the steps, a lower learning rate) instead of from scratch")
    ap.add_argument("--port", type=int, default=8765, help="view: the local port of the viewer")
    ap.add_argument("--labels", default=None, help="style presets: your labelled pictures (docs/labeling.md: train/ and test/ folders)")
    ap.add_argument("--blender", default=None, help="style presets: path to blender.exe (default: found on the PATH, in Program "
                    "Files, or the pip bpy module); without Blender the Blender scenes are left out")
    ap.add_argument("--render-device", default="GPU", choices=["GPU", "CPU"], help="style presets: Cycles device for the Blender scenes")
    ap.add_argument("--library", default=None, help="style presets: a folder of .blend files whose materials join the Blender scenes")
    ap.add_argument("--models", default=None, help="style presets: a folder of .glb / .fbx / .obj models used as Blender scene shapes")
    a = ap.parse_args()
    P = preset_params(a.preset)
    d, r, res = paths(a.preset)
    style = "style_procedural" in P
    if style and not a.continue_from:
        a.continue_from = P["base"]                  # a style preset fine-tunes its base preset's m
    X = dict(labels=a.labels, device=a.render_device, library=a.library, models=a.models,
             blender=find_blender(a.blender) if style and a.stage in ("check", "plan", "data", "all") else None)
    if a.labels and not os.path.isdir(a.labels):
        raise SystemExit(f"--labels {a.labels}: not a folder")
    if a.data_dir:
        d = os.path.abspath(a.data_dir)
    elif style:
        d = paths(P["base"])[0]                       # a style preset adds to its base preset's data
    R = Runner(os.path.join(r, "commands.log"), a.dry_run)
    cont = paths(a.continue_from)[1] if a.continue_from else None
    if a.continue_from == a.preset:
        raise SystemExit("--continue-from names this preset itself")
    if cont and a.stage in ("train", "all") and not a.dry_run and not os.path.exists(os.path.join(cont, "m", "ckpt_last.pt")):
        raise SystemExit(f"--continue-from {a.continue_from}: no trained m in {os.path.join(cont, 'm')}")
    if a.stage == "plan":
        print(f"preset {a.preset}: data in {d}, runs in {r}, results in {res}\n")
        if style:
            print(f"Blender: {' '.join(X['blender'][:1]) if X['blender'] else 'not found (the Blender scenes are left out)'}; "
                  f"labelled pictures: {a.labels or 'none (--labels)'}\n")
        total = 0.0
        for name, n, gb in disk_plan(P):
            total += gb
            print(f"  {name:32s} {n:7d} samples  ~{gb:5.1f} GB")
        print(f"  {'total':32s} {'':7s}          ~{total:5.1f} GB\n")
        for name, steps, cmd in trainings(P, d, r, cont):
            print(f"  train {name:6s} {steps:7d} steps" + (f" (from {a.continue_from}'s m)" if cont and name in ("m", "m_style") else ""))
        print("\nRun 'python local_train.py all --preset " + a.preset + " --dry-run' to see every command.")
        return
    if a.stage == "check":
        ok = stage_check(P, d)
        if style:
            print("Blender: " + (X["blender"][0] if X["blender"] else "not found: the Blender scenes are left out (--blender <path>)"))
            try:
                import OpenEXR  # noqa: F401
            except ImportError:
                if X["blender"]:
                    print("missing: OpenEXR, for reading the Blender renders (pip install OpenEXR)"); ok = False
        sys.exit(0 if ok else 1)
    if a.stage in ("data", "all"):
        stage_data(P, d, R, a.workers, X)
    if a.stage in ("train", "all"):
        stage_train(P, d, r, R, a.only, a.allow_cpu, a.preset, cont)
    if a.stage in ("validate", "all"):
        base_model = (f"{a.continue_from}_m", os.path.join(cont, "m", "ckpt_last.pt")) if style and cont else None
        stage_validate(P, d, r, res, R, a.art, a.cycles, a.preset, a.compare, base_model=base_model, labels=a.labels)
    if a.stage == "export":                       # only the PBR map sets (validate makes them too)
        models = finished_models(r) + [(n, os.path.abspath(p)) for n, _, p in (x.partition("=") for x in a.compare or [])]
        if style and cont and os.path.exists(os.path.join(cont, "m", "ckpt_last.pt")):
            models.append((f"{a.continue_from}_m", os.path.join(cont, "m", "ckpt_last.pt")))
        stage_export(d, res, R, models, art_pictures(a.art), style=style)
    if a.stage == "view":
        import export_pbr
        if not os.path.exists(os.path.join(res, "pbr", "index.json")):
            raise SystemExit(f"no map sets in {os.path.join(res, 'pbr')} yet: run  python local_train.py export --preset {a.preset} "
                             "--data-dir <the data folder> --art <your pictures>  (or validate)")
        export_pbr.serve(os.path.join(res, "pbr"), a.port)


if __name__ == "__main__":
    main()
