"""
Collect results/<preset>/E*/*.json and runs/<preset>/*/val.csv into results/<preset>/REPORT.md (+ PNG plots).

Seeds are merged: a run named <stem>_s<seed> contributes to the row <stem>, shown as mean ± std over seeds
(and the number of seeds). The 95 % interval of a single run is the bootstrap over test images.
"""
import argparse, csv, glob, json, os, re
from collections import defaultdict
import numpy as np

COLS = [("err", "normal err °"), ("err_raw", "raw err °"), ("corr", "slope corr"), ("paint_edge", "paint-edge °"),
        ("err_low_light", "low light °"), ("curl", "curl"), ("albedo_rmse", "albedo RMSE"), ("glow_iou", "glow IoU"),
        ("glow_ap", "glow AP")]
QUESTIONS = {
    "E0": "Does the PyTorch port reproduce the shipped JAX model (about 10–11° hybrid error on the 256 px test set)?",
    "E1": "How much do more data and a wider network buy? The best row is the model to ship.",
    "E2": "Do the classical cue channels (de-lit luminance, chroma edges) help the network?",
    "E3": "Does training with coloured complementary lights help, also on white-lit test images?",
    "E4": "Does training with flat paint (decals) reduce paint-edge errors; do emitters in training help glow?",
    "E5": "Is the network still data-limited?",
    "E6": "Which hybrid detail amount is best on ground truth?",
    "E7": "Where do standard tools, enhanced classical and the network stand on the same protocol?",
    "E8": "Does the renderer matter (numpy vs Cycles), and what transfers to real PBR materials?",
    "E9": "Does an integrability (curl) penalty help?",
    "E10": "How do the learned property heads compare with the classical estimators, and do normals stay as good?",
}


def fmt(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return "–"
    if len(v) == 1:
        return f"{v[0]:.3f}"
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"


def table(rows):
    keys = [k for k, _ in COLS if any(k in r for _, r in rows)]
    head = "| run / method | " + " | ".join(dict(COLS)[k] for k in keys) + " | n |"
    out = [head, "|" + "---|" * (len(keys) + 2)]
    for name, r in rows:
        out.append(f"| {name} | " + " | ".join(r.get(k, "–") for k in keys) + f" | {r.get('n', '')} |")
    return "\n".join(out)


def collect(res_dir):
    by_exp = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    nseeds = defaultdict(set)
    bands = {}
    for f in sorted(glob.glob(os.path.join(res_dir, "E*", "*.json"))):
        exp = os.path.basename(os.path.dirname(f))
        stem = os.path.splitext(os.path.basename(f))[0]
        m = re.match(r"(.*)_s(\d+)(_on_.*)?$", stem)
        group = (m.group(1) + (m.group(3) or "")) if m else stem
        J = json.load(open(f))
        if "results" not in J:            # evaluate_props.py output: added verbatim from its .md below
            continue
        for meth, S in J["results"].items():
            short = meth.split(":")[0] + (("@" + meth.rsplit("@", 1)[1]) if "@" in meth else "")
            if short in ("net", "hybrid") or short.startswith("hybrid@"):
                label = f"{group} · {short}"
            else:
                label = meth
            for k, v in S.items():
                if isinstance(v, (int, float)):
                    by_exp[exp][label][k].append(float(v))
            nseeds[(exp, label)].add(stem)
            bk = [S.get(f"band_{b}") for b in range(6)]
            if all(x is not None for x in bk):
                bands[(exp, label)] = bk
    return by_exp, nseeds, bands


def plots(res_dir, runs_dir, by_exp, bands, n_abl=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    made = []
    # validation curves
    fig, ax = plt.subplots(figsize=(7, 4))
    for f in sorted(glob.glob(os.path.join(runs_dir, "*", "val.csv"))):
        rows = list(csv.DictReader(open(f)))
        if len(rows) < 2:
            continue
        name = os.path.basename(os.path.dirname(f))
        if not name.endswith(("_s0", "_m", "_s", "_l")) and not name.startswith(("E5", "E0")):
            continue
        ax.plot([int(r["step"]) for r in rows], [float(r["normal_err"]) for r in rows], label=name, lw=1)
    if ax.lines:
        ax.set_xlabel("step"); ax.set_ylabel("validation normal error (°, raw)"); ax.legend(fontsize=6, ncol=2); ax.grid(alpha=0.3)
        p = os.path.join(res_dir, "val_curves.png"); fig.tight_layout(); fig.savefig(p, dpi=130); made.append(p)
    plt.close(fig)
    # data-size curve
    pts = []
    for label, S in by_exp.get("E5", {}).items():
        m = re.search(r"E5_n(\d+) · net$", label)
        n = int(m.group(1)) if m else (n_abl if label.startswith("A_base") and label.endswith("· net") else None)
        if n and S.get("err"):
            pts.append((n, np.mean(S["err"])))
    if len(pts) >= 2:
        pts.sort()
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.semilogx([p[0] for p in pts], [p[1] for p in pts], "o-")
        ax.set_xlabel("training samples"); ax.set_ylabel("test normal error (°)"); ax.grid(alpha=0.3, which="both")
        p = os.path.join(res_dir, "data_size.png"); fig.tight_layout(); fig.savefig(p, dpi=130); made.append(p)
        plt.close(fig)
    # frequency bands
    sel = [(k, v) for k, v in bands.items() if k[0] in ("E7", "E6")]
    if sel:
        fig, ax = plt.subplots(figsize=(7, 4))
        names = ["0–1", "1–2", "2–4", "4–8", "8–16", "16+"]
        for (exp, label), v in sel:
            ax.plot(names, v, "o-", label=label.split(":")[0] if ":" in label else label, lw=1)
        ax.set_xlabel("frequency band (Gaussian σ, px)"); ax.set_ylabel("slope correlation"); ax.legend(fontsize=6); ax.grid(alpha=0.3)
        p = os.path.join(res_dir, "bands.png"); fig.tight_layout(); fig.savefig(p, dpi=130); made.append(p)
        plt.close(fig)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/full")
    ap.add_argument("--runs", default="runs/full")
    a = ap.parse_args()
    by_exp, nseeds, bands = collect(a.results)
    os.makedirs(a.results, exist_ok=True)
    n_abl = None
    cfg = os.path.join(a.runs, "A_base_s0", "config.json")
    if os.path.exists(cfg):
        n_abl = json.load(open(cfg)).get("n_train")
    made = plots(a.results, a.runs, by_exp, bands, n_abl)
    md = ["# Experiment report", "",
          "Normal errors are mean angles to ground truth after fitting one strength per image (shape only); "
          "`raw err` is without that fit. Values with ± are mean ± std over seeds. Lower is better except "
          "slope corr, glow IoU / AP.", ""]
    for exp in sorted(by_exp):
        md += [f"## {exp}", "", f"*{QUESTIONS.get(exp, '')}*", ""]
        rows = []
        for label, S in sorted(by_exp[exp].items()):
            r = {k: fmt(v) for k, v in S.items()}
            r["n"] = len(nseeds[(exp, label)])
            rows.append((label, r))
        md += [table(rows), ""]
    props_md = sorted(glob.glob(os.path.join(a.results, "E10", "*.md")))
    if props_md:
        md += ["## E10 property heads (evaluate_props.py)", "", f"*{QUESTIONS.get('E10', '')}*", ""]
        for f in props_md:
            md += [f"#### {os.path.splitext(os.path.basename(f))[0]}", "", open(f).read().replace("### ", "##### "), ""]
    for p in made:
        md += [f"![{os.path.basename(p)}]({os.path.basename(p)})", ""]
    out = os.path.join(a.results, "REPORT.md")
    open(out, "w", encoding="utf-8").write("\n".join(md))
    print("wrote", out)


if __name__ == "__main__":
    main()
