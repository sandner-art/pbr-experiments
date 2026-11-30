"""
Which data helps on painted art? A controlled study: every arm fine-tunes the same starting model (full's m) for the
same number of steps with one kind of data added to the base data, over several seeds, and is scored on the same test
sets. The "control" arm adds nothing, so what the extra steps alone do is measured too.

    python study.py --data-dir G:\\pbr_data --labels G:\\art_labels [--library D:\\blend_materials] [--models D:\\models]
                    [--arms control,styles,blender_plain,blender_painted,library,models,art,all] [--seeds 2] [--steps 8000]

arms (an arm whose data is missing is left out, and says so):
  control           base data only (procedural, real materials, mosaics: what full trained on)
  styles            + painted styles on procedural images, real materials and mosaics (stylize.py)
  blender_plain     + Blender scenes, plainly lit
  blender_painted   + the same Blender scenes, painted
  library           + Blender scenes with materials from --library (.blend files), plain and painted
  models            + Blender scenes of --models (.glb / .fbx / .obj), plain and painted
  glowpaint         base data, 40 % of the samples with painted lights and look-alikes (paint_fx.py, on the fly)
  lines             base data, 40 % with painted ink lines (line weight; labels: the true shape underneath)
  paint             both
  styles_paint      the styles data with both (compare with styles)
  art               + your labelled pictures (train side of --labels)
  all               everything above that exists, with both paint options

Results go to results/local/study/STUDY.md: for each arm the mean over seeds and, on your labelled art, intervals
from resampling pictures (95 %), per test set and per group. It reuses the style preset's data (local_train.py data
--preset style) and makes the study's own extra Blender sets.
"""
import argparse, glob, json, os, sys
import numpy as np

import local_train as L

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = [("proc_train", 0.2), ("mat_train", 0.1), ("mat_mosaic", 0.1)]
ADD = {
    "styles": [("proc_style", 0.15), ("mat_style", 0.1), ("mat_style_mosaic", 0.1)],
    "blender_plain": [("blender_plain", 0.3)],
    "blender_painted": [("blender_painted", 0.3)],
    "library": [("blender_library", 0.3)],
    "models": [("blender_models", 0.3)],
    "art": [(os.path.join("art", "art_train"), 0.2)],
}
# research options of train.py (paint_fx.py), not data: the arm trains on its data with these flags
FLAGS = {"glowpaint": ["--paint-glow", "0.4"], "lines": ["--paint-lines", "0.4"],
         "paint": ["--paint-glow", "0.4", "--paint-lines", "0.4"], "styles_paint": ["--paint-glow", "0.4", "--paint-lines", "0.4"],
         "all": ["--paint-glow", "0.4", "--paint-lines", "0.4"]}
ADD["styles_paint"] = ADD["styles"]
ARMS = ["control", "styles", "blender_plain", "blender_painted", "library", "models", "glowpaint", "lines", "paint", "styles_paint",
        "art", "all"]
TESTS = [("art", os.path.join("art", "art_test")), ("paint_glow", "paint_glow_test"), ("paint_lines", "paint_lines_test"),
         ("real_style", "mat_style_test"), ("blender_style", "blender_style_test"), ("procedural_style", "proc_style_test"),
         ("real", "mat_test"), ("real_mosaic", "mat_test_mosaic"), ("procedural", "proc_test")]
METRICS = [("metal_ap", "metal AP", "higher"), ("metal_false_pos", "metal where none", "lower"), ("rough_mae_pooled", "rough MAE", "lower"),
           ("glow_ap", "glow AP", "higher"), ("glow_f1", "glow F1", "higher"), ("glow_false_pos", "glow where none", "lower"),
           ("normal_deg", "normal °", "lower"), ("line_groove_deg", "lines change normals °", "lower"),
           ("line_groove_hybrid_deg", "lines change Hybrid normals °", "lower"),
           ("line_metal_shift", "lines change metal", "lower")]
# rows made from the starting model's --detector scores: what the generator outputs today, and with refine_maps.py
EXTRA_ROWS = [("start, generator glow", {"glow_f1": "gen_glow_f1", "glow_false_pos": "gen_glow_false_pos"}),
              ("start + refine_maps", {"glow_ap": "refine_glow_ap", "glow_f1": "refine_glow_f1", "glow_false_pos": "refine_glow_false_pos",
                                       "metal_ap": "refine_metal_ap", "metal_false_pos": "refine_metal_false_pos"})]
PAINT_SRC = ["proc_style_test", "mat_style_test", "blender_style_test", "proc_test", "mat_test_mosaic"]


def study_datasets(P, d, X):
    """The study's extra Blender sets, made from the style preset's scene renders (and two more scene sets)."""
    steps = []
    bl, dev = X.get("blender"), X.get("device", "GPU")
    mats = os.path.join(d, "mats", "train")
    n = P["scenes"]
    if os.path.isdir(os.path.join(d, "scenes")) or bl:
        steps += [("blender_plain", n, [L.PY, "scenes_to_shards.py", "--scenes", os.path.join(d, "scenes"), "--out", os.path.join(d, "blender_plain"),
                                        "--styles", "0", "--photo", "1.0", "--seed", "3"]),
                  ("blender_painted", n * 2, [L.PY, "scenes_to_shards.py", "--scenes", os.path.join(d, "scenes"), "--out", os.path.join(d, "blender_painted"),
                                              "--styles", "2", "--photo", "0", "--seed", "4"])]
    for tag, opt, val in (("library", "--library", X.get("library")), ("models", "--models", X.get("models"))):
        if not val:
            continue
        extra = [opt, os.path.abspath(val)] + (["--library-share", "1.0"] if tag == "library" else ["--model-share", "1.0", "--retexture", "0.5"])
        steps.append((f"scenes_{tag}", n, None if bl is None else bl + ["--out", os.path.join(d, f"scenes_{tag}"), "--n", str(n), "--seed0", str(20_000_000 + 1_000_000 * len(steps)),
                                                                        "--res", "256", "--mats", mats, "--device", dev] + extra))
        steps.append((f"blender_{tag}", int(n * 2.25), None if bl is None else
                      [L.PY, "scenes_to_shards.py", "--scenes", os.path.join(d, f"scenes_{tag}"), "--out", os.path.join(d, f"blender_{tag}"),
                       "--styles", "2", "--photo", "0.25", "--seed", "5"]))
    # painted-lights and ink-lines test sets (paint_fx.py), from the test sets that exist
    src = [L.glob_of(d, n) for n in PAINT_SRC if glob.glob(L.glob_of(d, n))] or [L.glob_of(d, "proc_test")]
    nt = P.get("style_test", P.get("test", 200))
    steps += [("paint_glow_test", nt, [L.PY, "paint_fx.py", "--src"] + src + ["--out", os.path.join(d, "paint_glow_test"),
                                                                            "--glow", "1", "--n", str(nt), "--seed", "71"]),
              ("paint_lines_test", nt, [L.PY, "paint_fx.py", "--src"] + src + ["--out", os.path.join(d, "paint_lines_test"),
                                                                             "--lines", "1", "--keep-clean", "--n", str(nt), "--seed", "72"])]
    return steps


def make_data(P, d, R, X):
    """Run the study's extra data steps (skipping finished ones, as local_train does)."""
    for name, n, cmd in study_datasets(P, d, X):
        out = os.path.join(d, name)
        if cmd is None:
            print(f"[study] {name}: skipped (Blender not found)")
            continue
        rec = L.recipe(cmd, d)
        if os.path.exists(L.done_marker(out)):
            try:
                if json.load(open(L.done_marker(out), encoding="utf-8")).get("recipe") == rec:
                    print(f"[study] {name}: done, skipped")
                    continue
            except (OSError, ValueError):
                pass
        if os.path.isdir(out) and (not name.startswith("scenes") or os.path.exists(L.done_marker(out))):
            import shutil
            shutil.rmtree(out)                           # Blender scenes resume only after an interruption
        R.run(cmd)
        if not R.dry:
            os.makedirs(out, exist_ok=True)
            json.dump(dict(recipe=rec), open(L.done_marker(out), "w", encoding="utf-8"))


def arm_sets(arm, d, have):
    adds = [x for k in ADD if k != "styles_paint" for x in ADD[k]] if arm == "all" else ADD.get(arm, [])
    sets = BASE + adds
    missing = [n for n, _ in adds if not have(n)]
    if arm != "all" and missing:
        return None, missing
    return [(n, w) for n, w in sets if have(n)], missing


def bootstrap(npz, name, n=500, seed=0):
    """95 % interval of pooled metal AP and false-positive rate, resampling pictures."""
    from evaluate import average_precision
    p, g, pic = npz[f"{name}__p"].astype(np.float32), npz[f"{name}__g"].astype(bool), npz[f"{name}__pic"]
    npic = int(pic.max()) + 1
    idx = [np.where(pic == k)[0] for k in range(npic)]
    rng = np.random.default_rng(seed)
    aps, fps = [], []
    for _ in range(n):
        take = np.concatenate([idx[k] for k in rng.integers(0, npic, npic)])
        gg, pp = g[take], p[take]
        if gg.any() and (~gg).any():
            aps.append(average_precision(pp, gg))
        fps.append(float(((pp > 0.5) & ~gg).sum() / max((~gg).sum(), 1)))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (float("nan"), float("nan"))
    return dict(metal_ap=q(aps), metal_false_pos=q(fps))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="the folder with the style preset's data (as for local_train.py)")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--library", default=None)
    ap.add_argument("--models", default=None)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--base", default="full", help="the preset whose m every arm starts from")
    ap.add_argument("--preset", default="style", help="the style preset whose data the study uses (style or style_quick)")
    ap.add_argument("--blender", default=None)
    ap.add_argument("--render-device", default="GPU", choices=["GPU", "CPU"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="only rewrite STUDY.md from the finished arms")
    a = ap.parse_args()
    P = L.preset_params(a.preset)
    d = os.path.abspath(a.data_dir) if a.data_dir else L.paths(P["base"])[0]
    init = os.path.join(L.paths(a.base)[1], "m", "ckpt_last.pt")
    runs = os.path.join(HERE, "runs", "local", "study")
    res = os.path.join(HERE, "results", "local", "study")
    os.makedirs(res, exist_ok=True)
    R = L.Runner(os.path.join(runs, "commands.log"), a.dry_run)
    if not os.path.exists(init) and not a.dry_run:
        raise SystemExit(f"no starting model: {init} (train the {a.base} preset first)")
    X = dict(labels=a.labels, library=a.library, models=a.models, device=a.render_device,
             blender=L.find_blender(a.blender) if (a.library or a.models or not a.report_only) else None)
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    for x in arms:
        if x not in ARMS:
            raise SystemExit(f"unknown arm {x} (one of {', '.join(ARMS)})")
    have = lambda n: bool(glob.glob(L.glob_of(d, n)))

    if not a.report_only:
        # the style preset's data (incl. the labelled pictures), then the study's own sets
        L.stage_data(P, d, R, max(1, (os.cpu_count() or 2) - 1), dict(labels=a.labels, blender=X["blender"], device=a.render_device))
        make_data(P, d, R, X)
        tests = [(t, L.glob_of(d, g)) for t, g in TESTS if a.dry_run or glob.glob(L.glob_of(d, g))]
        for arm in arms:
            sets, missing = arm_sets(arm, d, have if not a.dry_run else (lambda n: True))
            if sets is None:
                print(f"[study] arm {arm}: left out, no data for {', '.join(missing)}")
                continue
            for seed in range(a.seeds):
                name = f"{arm}_s{seed}"
                out = os.path.join(runs, name)
                cmd = [L.PY, "train.py", "--name", name, "--width", "m", "--init", init, "--steps", str(a.steps), "--seed", str(seed),
                       "--lr", "3e-4", "--min-lr", "1e-5", "--warmup", "300", "--ema", "0.999", "--val-every", str(max(50, a.steps // 4)),
                       "--props", "--train"] + [L.glob_of(d, n) for n, _ in sets] + ["--train-weights"] + [str(w) for _, w in sets] + \
                      ["--photo-aug", "0.3", "--batch", str(P["batch"]), "--crop", str(P["crop"]), "--val", L.glob_of(d, "proc_val"), "--out", runs] + \
                      FLAGS.get(arm, [])
                if not os.path.exists(L.done_marker(out)):
                    R.run(cmd)
                    if not R.dry:
                        open(L.done_marker(out), "w").close()
                ck = os.path.join(out, "ckpt_last.pt")
                for tag, g in tests:
                    j = os.path.join(res, f"{name}__{tag}.json")
                    if os.path.exists(j) and os.path.getmtime(j) > os.path.getmtime(ck if os.path.exists(ck) else j):
                        continue
                    R.run([L.PY, "evaluate_materials.py", "--test", g, "--models", ck, "--names", name, "--out", j] +
                          (["--save-pool", j[:-5] + ".npz"] if tag == "art" else []))
        # the starting model itself, once (with refine_maps.py's detector: the previous results to compare with)
        for tag, g in tests:
            j = os.path.join(res, f"start__{tag}.json")
            if not os.path.exists(j) or "refine_glow_f1" not in json.dumps(json.load(open(j, encoding="utf-8"))):
                R.run([L.PY, "evaluate_materials.py", "--test", g, "--models", init, "--names", "start", "--detector", "--out", j] +
                      (["--save-pool", j[:-5] + ".npz"] if tag == "art" else []))
    if not a.dry_run:
        report(res, arms, a.seeds, a.steps, a.base)


def report(res, arms, seeds, steps, base):
    rows = {}
    for f in glob.glob(os.path.join(res, "*__*.json")):
        stem = os.path.basename(f)[:-5]
        run, tag = stem.split("__")
        arm = "start" if run == "start" else run.rsplit("_s", 1)[0]
        J = json.load(open(f, encoding="utf-8"))
        S = next(iter(J["results"].values()))["summary"]
        rows.setdefault(arm, {}).setdefault(tag, []).append((run, S))
    order = ["start"] + [x for x in ARMS if x in rows]
    for label, mp in EXTRA_ROWS:                        # rows from the starting model's detector scores
        for tag, lst in rows.get("start", {}).items():
            got = [(run, {k: S[v] for k, v in mp.items() if v in S}) for run, S in lst]
            if any(S for _, S in got):
                rows.setdefault(label, {})[tag] = got
    order = order[:1] + [lab for lab, _ in EXTRA_ROWS if lab in rows] + order[1:]
    md = ["# Which data helps on painted art", "",
          f"Every arm fine-tunes {base}'s m for {steps} steps with the base data plus one addition, {seeds} seed(s) each; "
          "`start` is that model before any of it: the previous results to compare with. `start, generator glow` is the glow "
          "the Unity generator makes from it today (its brightness heuristic where the network supports it), `start + "
          "refine_maps` adds the painted-light detector and takes the lights out of the metal. Mean over seeds; on your "
          "labelled art also the 95 % interval from resampling pictures (first seed). An arm counts as a gain only where "
          "its interval clears the control's.", "",
          "paint_glow: test pictures with painted lights and look-alikes (paint_fx.py; glow F1 at 0.5, glow where none = "
          "not-glow pixels called glow). paint_lines: test pictures with painted ink lines; `lines change normals °` is "
          "the mean angle between the normals predicted with and without the lines, on the lines (0 = the lines are "
          "read as paint, not as grooves).", ""]
    for tag, _ in TESTS:
        if not any(tag in rows.get(arm, {}) for arm in order):
            continue
        mets = [m for m in METRICS if any(isinstance(S.get(m[0]), (int, float)) for arm in order for _, S in rows.get(arm, {}).get(tag, []))]
        md += [f"## {tag}", "", "| arm | " + " | ".join(m[1] for m in mets) + (" | metal AP 95 % | where-none 95 % |" if tag == "art" else " |"),
               "|" + "---|" * (len(mets) + 1 + (2 if tag == "art" else 0))]
        for arm in order:
            lst = rows.get(arm, {}).get(tag)
            if not lst:
                continue
            cells = []
            for k, _, _ in mets:
                v = [S.get(k) for _, S in lst if isinstance(S.get(k), (int, float))]
                cells.append("–" if not v else (f"{np.mean(v):.3f}" + (f" ±{np.std(v):.3f}" if len(v) > 1 else "")))
            if tag == "art":
                run = sorted(r for r, _ in lst)[0]
                npz = os.path.join(res, f"{run}__art.npz")
                if os.path.exists(npz) and arm not in dict(EXTRA_ROWS):
                    ci = bootstrap(np.load(npz), run)
                    cells += [f"{ci['metal_ap'][0]:.3f}–{ci['metal_ap'][1]:.3f}", f"{ci['metal_false_pos'][0]:.3f}–{ci['metal_false_pos'][1]:.3f}"]
                else:
                    cells += ["–", "–"]
            md.append(f"| {arm} | " + " | ".join(cells) + " |")
        md.append("")
        groups = sorted({g for arm in order for _, S in rows.get(arm, {}).get(tag, []) for g in (S.get("groups") or {})})
        if groups:
            md += ["Per group, metal AP (mean over seeds):", "", "| arm | " + " | ".join(groups) + " |", "|" + "---|" * (len(groups) + 1)]
            for arm in order:
                lst = rows.get(arm, {}).get(tag)
                if lst and arm not in dict(EXTRA_ROWS):
                    md.append(f"| {arm} | " + " | ".join(
                        f"{np.nanmean([(S.get('groups') or {}).get(g, {}).get('metal_ap', np.nan) for _, S in lst]):.3f}" for g in groups) + " |")
            md.append("")
    open(os.path.join(res, "STUDY.md"), "w", encoding="utf-8").write("\n".join(md))
    print(os.path.join(res, "STUDY.md"))


if __name__ == "__main__":
    sys.exit(main())
