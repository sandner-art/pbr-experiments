"""
The experiment plan as code: datasets, training runs and evaluations, with presets for the hardware.

  python experiments.py plan  --preset full            # what will run, disk and time estimates
  python experiments.py data  --preset full            # generate every dataset the plan needs
  python experiments.py run   E2 E3 --preset full      # train + evaluate those experiments (skips finished parts)
  python experiments.py run   all --preset full
  python experiments.py report                          # results/REPORT.md with tables and plots
  python experiments.py run all --preset quick          # 5-minute CPU smoke test of the whole chain

Every step is a plain command (data_gen.py / train.py / evaluate.py), logged to runs/commands.log; add
--dry-run to print them without running.

Experiments
  E0  Reproduce: the shipped configuration (xs, the same 1,400 training samples, 2,500 steps) in PyTorch, scored
      on the same 80-image 256 px test set next to the shipped JAX weights (learned 18.6 deg, hybrid 19.5 deg there).
  E1  Scale-up: 24k samples at 384 px, widths s / m / l, long schedule.             -> the model to ship
  E2  Input cues: none / de-lit luminance / chroma edges / both (3 seeds).          -> do the classical cues help?
  E3  Light colour: train with coloured vs white lights, test on both (3 seeds).    -> does the colour cue help?
  E4  Decoupling: train without flat paint decals / without emitters (3 seeds).     -> paint-edge error, glow
  E5  Data size: 500 ... 24k samples.                                               -> is more data still paying?
  E6  Hybrid detail sweep on the E1 model (lambda 0 ... 1).                          -> the shipped default
  E7  Baselines: standard tools, enhanced classical, external models if installed.
  E8  Renderer gap: numpy vs Blender Cycles vs mixed training data, tested on both (+ real PBR materials).
  E9  Integrability loss (curl penalty) on/off.
  E10 Property heads: shadow, AO, roughness, metal, flow, thickness, part edges, curvature, light direction;
      scored with evaluate_props.py against the classical estimators (and on Cycles renders when available).
"""
import argparse, glob, json, os, shlex, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
# the interpreter as one shell word: cmd.exe (Windows) does not understand the single quotes shlex.quote adds
QPY = subprocess.list2cmdline([PY]) if os.name == "nt" else shlex.quote(PY)

PRESETS = {
    # 16 GB GPU, 8+ cores, ~80 GB free disk, ~1.5-2 days of compute end to end (E8 Blender data extra)
    "full": dict(legacy_res=256, legacy_train=1400, legacy_test=80, e0_steps=2500, props_res=256, n_props=16000, n_props_test=300,
                 props_steps=60000,
                 res=384, n_main=24000, n_abl=8000, n_val=128, n_test=400, n_blender=4000, n_test_blender=200,
                 steps_main=100000, steps_abl=25000, batch=16, crop=256, width_abl="s", seeds=(0, 1, 2),
                 sizes=(500, 1500, 4000, 8000, 24000), val_every=2500, device=None, workers=6),
    # 8-12 GB GPU or a short first pass: about a third of the compute
    "medium": dict(legacy_res=256, legacy_train=1400, legacy_test=80, e0_steps=2500, props_res=256, n_props=8000, n_props_test=200,
                   props_steps=30000,
                   res=256, n_main=12000, n_abl=6000, n_val=96, n_test=300, n_blender=1500, n_test_blender=120,
                   steps_main=50000, steps_abl=15000, batch=16, crop=192, width_abl="s", seeds=(0, 1),
                   sizes=(500, 1500, 6000, 12000), val_every=2500, device=None, workers=6),
    # smoke test: CPU, minutes; numbers are meaningless, it only proves the chain runs
    "quick": dict(legacy_res=128, legacy_train=32, legacy_test=8, e0_steps=20, props_res=128, n_props=32, n_props_test=8,
                  props_steps=20,
                  res=128, n_main=48, n_abl=32, n_val=8, n_test=12, n_blender=0, n_test_blender=0,
                  steps_main=30, steps_abl=20, batch=4, crop=64, width_abl="xs", seeds=(0,),
                  sizes=(16, 32), val_every=10, device="cpu", workers=0),
}


def datasets(P):
    """name -> data_gen.py arguments."""
    r = P["res"]
    d = {
        "main": f"--source synth --n {P['n_main']} --res {r}",
        "white": f"--source synth --n {P['n_abl']} --res {r} --lights white",
        "nodecal": f"--source synth --n {P['n_abl']} --res {r} --no-decals",
        "noemis": f"--source synth --n {P['n_abl']} --res {r} --no-emission",
        "val": f"--source synth --split val --n {P['n_val']} --res {r}",
        "test": f"--source synth --split test --n {P['n_test']} --res {r}",
        "test_white": f"--source synth --split test --n {P['n_test']} --res {r} --lights white",
        # the CPU bench's data/train.npz and data/test.npz, regenerated bit for bit from their seeds
        "legacy_train": f"--source synth --seed0 0 --n {P['legacy_train']} --res {P['legacy_res']}",
        "legacy_test": f"--source synth --seed0 100000 --n {P['legacy_test']} --res {P['legacy_res']}",
        # property ground truth (shadow, AO, roughness, metal, parts, emitters, flow, thickness), brushed-metal panels on
        "props_train": f"--source synth --props --n {P['n_props']} --res {P['props_res']}",
        "props_val": f"--source synth --props --split val --n {max(8, P['n_val'] // 2)} --res {P['props_res']}",
        "props_test": f"--source synth --props --split test --n {P['n_props_test']} --res {P['props_res']}",
    }
    if P["n_blender"]:
        d["props_test_blender"] = f"--source blender --props --split test --n {max(16, P['n_props_test'] // 4)} --res {P['props_res']} --device GPU --samples 64"
        d["blender"] = f"--source blender --n {P['n_blender']} --res {r} --device GPU --samples 64"
        d["test_blender"] = f"--source blender --split test --n {P['n_test_blender']} --res {r} --device GPU --samples 64"
    return d


def shards(root, name):
    return os.path.join(root, name, "shard_*")


def runs(P, data):
    """experiment -> list of training runs: (run name, train.py arguments)."""
    S, B = P["steps_abl"], P["batch"]
    common = f"--batch {B} --crop {P['crop']} --val {shards(data, 'val')} --val-every {P['val_every']} --workers {P['workers']}"
    if P["device"]:
        common += f" --device {P['device']}"
    abl = f"--width {P['width_abl']} --steps {S} --ema 0.999 {common}"
    main_n = f"--train {shards(data, 'main')} --limit {P['n_abl']}"
    # the shared ablation baseline (main data capped at n_abl, both cues, coloured lights, decals, emitters, no curl
    # loss); E2 "both", E3 "colour", E4 "full", E5 at n_abl and E9 "curl 0" are all this run, trained once
    base = lambda sd: (f"A_base_s{sd}", f"{main_n} --cues both --seed {sd} {abl}")
    R = {
        # the JAX v2 recipe: xs + GroupNorm, both cues, batch 8, 128 crops, Adam 1.5e-3, warm-up 100, cosine, no EMA
        "E0": [("E0_reproduce", f"--train {shards(data, 'legacy_train')} --width xs --cues both --steps {P['e0_steps']} "
                                f"--batch {min(8, B)} --crop {min(128, P['crop'])} --warmup 100 --val {shards(data, 'val')} "
                                f"--val-every {P['val_every']} --workers {P['workers']}" + (f" --device {P['device']}" if P["device"] else ""))],
        "E1": [(f"E1_{w}", f"--train {shards(data, 'main')} --width {w} --cues both --steps {P['steps_main']} --ema 0.999 {common}")
               for w in ("s", "m", "l")],
        "E2": [base(sd) if c == "both" else (f"E2_{c}_s{sd}", f"{main_n} --cues {c} --seed {sd} {abl}")
               for c in ("none", "lum", "chroma", "both") for sd in P["seeds"]],
        "E3": [base(sd) if lc == "colour" else (f"E3_{lc}_s{sd}", f"--train {shards(data, 'white')} --limit {P['n_abl']} --cues both --seed {sd} {abl}")
               for lc in ("colour", "white") for sd in P["seeds"]],
        "E4": [base(sd) if v == "full" else (f"E4_{v}_s{sd}", f"--train {shards(data, v)} --limit {P['n_abl']} --cues both --seed {sd} {abl}")
               for v in ("full", "nodecal", "noemis") for sd in P["seeds"]],
        "E5": [base(0) if n == P["n_abl"] else (f"E5_n{n}", f"--train {shards(data, 'main')} --limit {n} --cues both --seed 0 {abl}")
               for n in P["sizes"] if n <= P["n_main"]],
        "E6": [],
        "E7": [],
        # same number of numpy and Cycles samples; "mixed" is both sets together
        "E8": ([(f"E8_{v}", f"--train {tr} --cues both --seed 0 {abl}") for v, tr in
                (("numpy", f"{shards(data, 'main')}@{P['n_blender']}"),
                 ("cycles", shards(data, "blender")),
                 ("mixed", f"{shards(data, 'main')}@{P['n_blender']} {shards(data, 'blender')}"))] if P["n_blender"] else []),
        "E9": [base(0) if w == "0" else (f"E9_curl{w}", f"{main_n} --cues both --w-curl {w} --seed 0 {abl}") for w in ("0", "0.05", "0.2")],
        # extra heads: the shipped width warm-started from the shipped weights, and a wider network from scratch
        "E10": [("E10_props_xs", f"--train {shards(data, 'props_train')} --val {shards(data, 'props_val')} --props --init models/pbr_net_v2_jax.pkl "
                                 f"--width xs --cues both --steps {P['props_steps']} --batch {B} --crop {min(P['crop'], P['props_res'])} --lr 1e-3 "
                                 f"--ema 0.999 --val-every {P['val_every']} --workers {P['workers']}" + (f" --device {P['device']}" if P["device"] else "")),
                ("E10_props_m", f"--train {shards(data, 'props_train')} --val {shards(data, 'props_val')} --props --width m --cues both "
                                f"--steps {P['props_steps']} --batch {B} --crop {min(P['crop'], P['props_res'])} --ema 0.999 "
                                f"--val-every {P['val_every']} --workers {P['workers']}" + (f" --device {P['device']}" if P["device"] else ""))],
    }
    return R


def evals(P, data, runs_dir, best_run="E1_m"):
    """experiment -> list of (result name, evaluate.py arguments)."""
    T, TW = shards(data, "test"), shards(data, "test_white")
    fit = f"--fit {os.path.join(data, 'main', 'shard_00000')}"
    ck = lambda n: os.path.join(runs_dir, n, "ckpt_best.pt")
    R = runs(P, data)
    E = {}
    jax_ref = os.path.join(HERE, "models", "pbr_net_v2_jax.pkl")
    E0 = ck("E0_reproduce")
    for e in ("E2", "E4", "E5", "E9"):
        E[e] = [(n, f"--test {T} --methods net:{ck(n)} hybrid:{ck(n)}") for n, _ in R[e]]
    E["E0"] = [("E0_reproduce", f"--test {shards(data, 'legacy_test')} --fit {os.path.join(data, 'legacy_train', 'shard_00000')} "
                                f"--methods flat sobel classic+ net:{jax_ref} hybrid:{jax_ref} net:{E0} hybrid:{E0}")]
    E["E1"] = [(n, f"--test {T} --methods net:{ck(n)} hybrid:{ck(n)}") for n, _ in R["E1"]]
    E["E3"] = [(f"{n}_on_{t}", f"--test {tt} --methods net:{ck(n)}") for n, _ in R["E3"] for t, tt in (("colour", T), ("white", TW))]
    best = ck(best_run)
    E["E6"] = [("E6_sweep", f"--test {T} --methods net:{best} " + " ".join(f"hybrid:{best}@{d}" for d in ("0", "0.15", "0.35", "0.6", "1.0")))]
    E["E7"] = [("E7_baselines", f"--test {T} {fit} --methods flat sobel multiscale retinex classic+ net:{best} hybrid:{best}")]
    if P["n_blender"]:
        E["E8"] = [(f"{n}_on_{t}", f"--test {tt} --methods net:{ck(n)}") for n, _ in R["E8"]
                   for t, tt in (("numpy", T), ("cycles", shards(data, "test_blender")))]
        if os.path.exists(os.path.join(data, "test_pbr")):
            E["E8"] += [(f"{n}_on_pbr", f"--test {shards(data, 'test_pbr')} --methods net:{ck(n)}") for n, _ in R["E8"]]
    else:
        E["E8"] = []
    # property heads: evaluate_props.py (classical estimators on the shipped pipeline vs the learned heads)
    E["E10"] = []
    for n, _ in R["E10"]:
        E["E10"].append((f"{n}_synth", f"PROPS --test {shards(data, 'props_test')} --base {os.path.join(HERE, 'models', 'pbr_net_v2_jax.pkl')} --learned {ck(n)}"))
        if P["n_blender"]:
            E["E10"].append((f"{n}_cycles", f"PROPS --test {shards(data, 'props_test_blender')} --base {os.path.join(HERE, 'models', 'pbr_net_v2_jax.pkl')} --learned {ck(n)}"))
        E["E10"].append((f"{n}_normals", f"--test {T} --methods net:{ck(n)} hybrid:{ck(n)}"))
    return E


# ------------------------------------------------------------------ execution
def sh(cmd, dry, log):
    print("$ " + cmd, flush=True)
    with open(log, "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + cmd + "\n")
    if dry:
        return 0
    r = subprocess.run(cmd, shell=True, cwd=HERE)
    if r.returncode:
        raise SystemExit(f"command failed ({r.returncode}): {cmd}")
    return r.returncode


def needed_datasets(exps, P):
    need = {"val", "test"}
    for e in exps:
        need |= {"E0": {"legacy_train", "legacy_test"}, "E1": {"main"}, "E2": {"main"}, "E3": {"main", "white", "test_white"}, "E4": {"main", "nodecal", "noemis"},
                 "E5": {"main"}, "E6": {"main"}, "E7": {"main"}, "E8": {"main", "blender", "test_blender"} if P["n_blender"] else set(),
                 "E9": {"main"}, "E10": {"props_train", "props_val", "props_test"} | ({"props_test_blender"} if P["n_blender"] else set())}[e]
    return need


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "data", "run", "train", "eval", "report"])
    ap.add_argument("exps", nargs="*", default=["all"])
    ap.add_argument("--preset", default="full", choices=list(PRESETS))
    ap.add_argument("--data", default=None, help="dataset root (default data/<preset>)")
    ap.add_argument("--runs", default=None, help="runs root (default runs/<preset>)")
    ap.add_argument("--results", default=None, help="results root (default results/<preset>)")
    ap.add_argument("--workers", type=int, default=None, help="data generation processes")
    ap.add_argument("--best", default="E1_m", help="run used for E6 / E7 (the model you would ship)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    P = dict(PRESETS[a.preset])
    data = a.data or os.path.join("data", a.preset)
    runs_dir = a.runs or os.path.join("runs", a.preset)
    res_dir = a.results or os.path.join("results", a.preset)
    os.makedirs(runs_dir, exist_ok=True)
    log = os.path.join(runs_dir, "commands.log")
    exps = [f"E{i}" for i in range(11)] if a.exps in (["all"], []) else a.exps
    R, D = runs(P, data), datasets(P)

    if a.cmd == "plan":
        need = needed_datasets(exps, P)
        gb = lambda n: n * P["res"] ** 2 * 10 / 1e9
        print(f"preset {a.preset}: datasets in {data}, runs in {runs_dir}")
        for k in sorted(need & set(D)):
            n = int(D[k].split("--n ")[1].split()[0])
            print(f"  data {k:13s} {n:6d} samples  ~{gb(n):5.1f} GB   data_gen.py {D[k]}")
        steps, seen = 0, set()
        for e in exps:
            for name, args in R.get(e, []):
                if name in seen:
                    continue
                seen.add(name)
                st = int(args.split("--steps ")[1].split()[0])
                steps += st
                print(f"  train {name:22s} {st:7d} steps   ({e})")
        print(f"total {steps} training steps in {len(seen)} runs; at ~15 it/s (an estimate for a 16 GB GPU, width s/m, "
              f"256 crops; measure yours with E0) about {steps / 15 / 3600:.0f} h")
        return

    if a.cmd == "data":
        for k in sorted(needed_datasets(exps, P) & set(D)):
            out = os.path.join(data, k)
            args = D[k] + (f" --workers {a.workers}" if a.workers else "")
            sh(f"{QPY} data_gen.py {args} --out {out}", a.dry_run, log)
        return

    if a.cmd in ("run", "train"):
        for e in exps:
            for name, args in R.get(e, []):
                if os.path.exists(os.path.join(runs_dir, name, "ckpt_best.pt")) and not a.dry_run:
                    print(f"{name}: trained, skipped")
                    continue
                sh(f"{QPY} train.py --name {name} --out {runs_dir} {args}", a.dry_run, log)
    if a.cmd in ("run", "eval"):
        E = evals(P, data, runs_dir, a.best)
        for e in exps:
            for name, args in E.get(e, []):
                out = os.path.join(res_dir, e, name + ".json")
                if os.path.exists(out) and not a.dry_run:
                    print(f"{name}: evaluated, skipped")
                    continue
                if any(not os.path.exists(tok.split(":", 1)[1].split("@")[0]) for tok in args.split()
                       if tok.startswith(("net:", "hybrid:"))) and not a.dry_run:
                    print(f"{name}: checkpoint missing (train {e} first, or {a.best} for E6/E7), skipped")
                    continue
                if args.startswith("PROPS "):
                    sh(f"{QPY} evaluate_props.py {args[6:]} --out {out}", a.dry_run, log)
                else:
                    sh(f"{QPY} evaluate.py {args} --out {out} --tag {e}", a.dry_run, log)
    if a.cmd in ("run", "report"):
        sh(f"{QPY} report.py --results {res_dir} --runs {runs_dir}", a.dry_run, log)


if __name__ == "__main__":
    main()
