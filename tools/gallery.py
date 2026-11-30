r"""
The gallery: every picture of the work folder with every model's maps, and one manifest (gallery.json) that the
viewer and other tools read instead of you picking folders.

    python tools\gallery.py --root G:\pbr_work                                  # update: maps that are missing or stale
    python tools\gallery.py --root G:\pbr_work --model full-m=G:\pbr_work\runs\local\full\m\ckpt_last.pt
    python tools\gallery.py --root G:\pbr_work --serve                          # the viewer at http://localhost:8766

Work folder (docs/gallery.md):

    <root>\gallery\<set>\<picture>.png      pictures to look at, by set (boards, backgrounds, items ...)
    <root>\labels\train|test\<group>\...    your labelled pictures (docs/labeling.md); they join the gallery too,
                                            marked train or test
    <root>\models.json                      the models: {"models": [{"name": "v3", "path": "..."}]}; --model adds one
    <root>\maps\<model>\<set>\<picture>_*.png       written here: every map of every picture, per model
    <root>\maps\<model>+clean\<set>\...             the same after the clean-ups (--no-clean: off)
    <root>\gallery.json                     written here: the manifest

Picture names (without extension) are the key everywhere, so keep them unique; a second picture with a name already
used gets a suffix and a warning. A picture whose name is also under labels\ takes that split (train / test) and its
label files; test pictures should never be trained on.

Maps are made only when missing, when the picture or the model file changed, or with --force. Models are
checkpoints (.pt, from training) or ONNX files (.onnx, as the Unity generator uses; needs onnxruntime).
"""
import argparse, datetime, http.server, json, os, shutil, sys, threading, webbrowser
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

PICTURE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".tga", ".bmp", ".tif", ".tiff", ".jfif")
LABEL_KINDS = ("metal", "rough", "glow")
VERSION = 1


# ------------------------------------------------------------------ the work folder
def is_label(stem):
    return stem.lower().endswith(tuple("_" + k for k in LABEL_KINDS))


def scan_pictures(folder):
    """(relative directory, file) of every picture under folder, skipping dot-folders and label files."""
    out = []
    if not os.path.isdir(folder):
        return out
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for f in sorted(files):
            stem, ext = os.path.splitext(f)
            if ext.lower() in PICTURE_EXT and not is_label(stem):
                out.append((os.path.relpath(root, folder).replace("\\", "/"), f))
    return out


def collect(root):
    """-> {key: picture entry}, warnings. Gallery pictures first, then labelled pictures (which may add a split)."""
    pics, warn = {}, []
    lower = {}

    def add(key, entry):
        base, k = key, 2
        while key.lower() in lower and lower[key.lower()] != entry["file"]:
            key = f"{base}_{k}"; k += 1
        if key != base:
            warn.append(f"{entry['file']}: the name {base} is taken by {lower[base.lower()]}; listed as {key}")
        lower[key.lower()] = entry["file"]
        pics[key] = entry
        return key

    for rel, f in scan_pictures(os.path.join(root, "gallery")):
        stem = os.path.splitext(f)[0]
        set_name = "unsorted" if rel == "." else rel
        add(stem, dict(file=f"gallery/{rel}/{f}".replace("/./", "/"), set=set_name, split=None, group=None, labels={}))
    for rel, f in scan_pictures(os.path.join(root, "labels")):
        parts = rel.split("/")
        split = parts[0] if parts[0] in ("train", "test") else None
        group = parts[1] if split and len(parts) > 1 else (parts[0] if not split and parts[0] != "." else None)
        stem = os.path.splitext(f)[0]
        lab_dir = os.path.join(root, "labels", rel)
        labels = {k: f"labels/{rel}/{stem}_{k}.png" for k in LABEL_KINDS if os.path.exists(os.path.join(lab_dir, f"{stem}_{k}.png"))}
        hit = next((k for k in pics if k.lower() == stem.lower()), None)
        if hit is not None:                                     # the same picture is in the gallery: give it the split
            pics[hit].update(split=split, group=group, labels=labels, label_file=f"labels/{rel}/{f}")
            continue
        set_name = f"{split}/{group}" if split and group else (split or group or "labels")
        add(stem, dict(file=f"labels/{rel}/{f}", set=set_name, split=split, group=group, labels=labels))
    return pics, warn


def load_models(root, extra):
    """Models from <root>/models.json plus --model name=path (saved back); default: the repository's v3."""
    p = os.path.join(root, "models.json")
    models = json.load(open(p, encoding="utf-8")).get("models", []) if os.path.exists(p) else []
    for spec in extra:
        if "=" not in spec:
            raise SystemExit(f"--model {spec}: write it as name=path")
        name, path = spec.split("=", 1)
        models = [m for m in models if m["name"] != name] + [dict(name=name, path=os.path.abspath(path))]
    if not models:
        models = [dict(name="v3", path=os.path.join(REPO, "models", "pbr_net_v3.pt"))]
    json.dump(dict(models=models), open(p, "w", encoding="utf-8"), indent=1)
    for m in models:
        if "+" in m["name"] or "/" in m["name"] or "\\" in m["name"]:
            raise SystemExit(f"model name {m['name']}: no + / \\ in names")
    return models


def signature(path):
    st = os.stat(path)
    return f"{st.st_size}:{int(st.st_mtime)}"


# ------------------------------------------------------------------ networks
class OnnxNet:
    """An exported network (the Unity generator's format) run with onnxruntime; outputs as model_torch.predict_all."""

    def __init__(self, path):
        import onnxruntime as ort
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() \
            else ["CPUExecutionProvider"]
        self.s = ort.InferenceSession(path, providers=prov)
        self.names = [o.name for o in self.s.get_outputs()]

    def predict_all(self, img):
        H, W = img.shape[:2]
        x = np.pad(img, ((0, (-H) % 16), (0, (-W) % 16), (0, 0)), mode="reflect").transpose(2, 0, 1)[None].astype(np.float32)
        out = dict(zip(self.names, self.s.run(None, {"image": x})))
        cut = lambda t: t[0, :, :H, :W].transpose(1, 2, 0)
        r = dict(normal=cut(out["normal"]), albedo=cut(out["albedo"]), emissive=cut(out["emissive"])[..., 0])
        for k in ("shadow", "ao", "rough", "metal"):
            r[k] = cut(out[k])[..., 0] if k in out else None
        r["light"] = out["light"][0] if "light" in out else None
        return r


def load_net(path):
    if path.lower().endswith(".onnx"):
        return OnnxNet(path)
    from evaluate_materials import load_model
    return load_model(path)


def predict(net, img, detail=0.35):
    """The maps export_pbr.write_set writes, for a checkpoint or an ONNX network."""
    from methods import normal_to_slopes, hybrid_slopes, slopes_to_normal
    if isinstance(net, OnnxNet):
        o = net.predict_all(img)
    else:
        import torch
        import model_torch as MT
        with torch.no_grad():
            o = MT.predict_all(net, img)
    H, W = img.shape[:2]
    blank = lambda v: np.full((H, W), v, np.float32)
    p, q, z = hybrid_slopes(img, *normal_to_slopes(o["normal"]), detail=detail)
    return dict(albedo=np.clip(o["albedo"], 0, 1), normal=o["normal"], normal_hybrid=slopes_to_normal(p, q), height=z,
                rough=o.get("rough") if o.get("rough") is not None else blank(0.6),
                metal=o.get("metal") if o.get("metal") is not None else blank(0.0),
                ao=o.get("ao") if o.get("ao") is not None else blank(1.0),
                glow=o["emissive"], shadow=o.get("shadow") if o.get("shadow") is not None else blank(0.0),
                light=[float(x) for x in o["light"]] if o.get("light") is not None else None)


def clean(maps, img, alpha, root, pic_file):
    """The clean-ups on a copy: refine_maps.py (sky and lights out of the metal, painted lights into the glow) and the
    albedo from the picture's light (albedo_light.py), with Depth Anything 3's sky and depth when its files are there."""
    import refine_maps as RM
    H, W = img.shape[:2]
    pic_dir = os.path.dirname(os.path.join(root, pic_file))
    stem = os.path.splitext(os.path.basename(pic_file))[0]
    import albedo_light as AL
    sky, depth = RM.read_da3([pic_dir, os.path.join(root, "da3")], stem, (W, H))
    cur = RM.glow_fuse_current(RM.glow_heuristic_current(img), np.clip(maps["glow"], 0, 1))
    r = RM.refine(img, alpha, maps["metal"], maps["rough"], cur, maps["glow"], sky=sky)
    out = dict(maps)
    out.update(metal=r["metal"], rough=r["rough"], glow=r["glow"])
    # the albedo from the picture's light: the network's shading, the light model's colour, glows filled in
    out["albedo"], info = AL.albedo_combined(img, maps, glow=r["glow"], depth=depth, sky=sky, alpha=alpha)
    return out, dict(sky="Depth Anything 3" if sky is not None else "estimate", depth=depth is not None,
                     albedo="albedo_light.albedo_combined", light_coefs=info["coefs"])


# ------------------------------------------------------------------ build
def build(a):
    from export_pbr import load_picture, write_set, write_glb
    root = os.path.abspath(a.root)
    pics, warn = collect(root)
    for w in warn:
        print("[gallery] " + w, flush=True)
    if not pics:
        raise SystemExit(f"no pictures under {root}\\gallery or {root}\\labels (docs/gallery.md)")
    models = load_models(root, a.model)
    mp = os.path.join(root, "gallery.json")
    old = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
    old_pics = old.get("pictures", {})
    variants = [(m["name"], m, False) for m in models] + ([] if a.no_clean else [(m["name"] + "+clean", m, True) for m in models])
    nets, made = {}, 0
    for key, e in sorted(pics.items()):
        src = os.path.join(root, e["file"])
        e["source"] = signature(src)
        prev = old_pics.get(key, {})
        e["maps"] = {}
        img = alpha = None
        for vname, m, is_clean in variants:
            if not os.path.exists(m["path"]):
                print(f"[gallery] model {m['name']}: {m['path']} not found, skipped", flush=True)
                continue
            sig = f"{e['source']}|{signature(m['path'])}|{'clean2' if is_clean else 'raw'}|{a.work}|{a.detail}"
            if is_clean:                                        # Depth Anything 3 files added or remade: clean again
                stem0 = os.path.splitext(os.path.basename(e["file"]))[0]
                for d in (os.path.dirname(src), os.path.join(root, "da3")):
                    j = os.path.join(d, stem0 + "_da3.json")
                    if os.path.exists(j):
                        sig += "|da3:" + signature(j)
                        break
            folder_rel = f"maps/{vname}/{e['set']}"
            pm = prev.get("maps", {}).get(vname)
            if pm and pm.get("signature") == sig and not a.force and all(
                    os.path.exists(os.path.join(root, pm["dir"], f)) for f in pm["files"].values()):
                e["maps"][vname] = pm
                continue
            if img is None:
                img, alpha = load_picture(src, a.work)
                e.update(width=int(img.shape[1]), height=int(img.shape[0]), alpha=alpha is not None)
            if m["name"] not in nets:
                print(f"[gallery] loading {m['name']} ({m['path']})", flush=True)
                nets[m["name"]] = load_net(m["path"])
            raw_key = (key, m["name"])
            if raw_key not in nets:
                nets[raw_key] = predict(nets[m["name"]], img, a.detail)
            maps, extra = nets[raw_key], {}
            if is_clean:
                maps, extra = clean(maps, img, alpha, root, e["file"])
            stem = os.path.splitext(os.path.basename(e["file"]))[0]
            if stem != key:                                   # a renamed duplicate: files under its listed name
                stem = key
            ent = write_set(os.path.join(root, folder_rel), stem, maps, img, alpha)
            if a.glb:
                g = f"{stem}_{vname.replace('+', '_')}.glb"
                write_glb(os.path.join(root, folder_rel, g), os.path.join(root, folder_rel), ent["files"],
                          img.shape[1] / img.shape[0], alpha is not None, f"{stem}_{vname}")
                ent["files"]["glb"] = g
            e["maps"][vname] = dict(dir=folder_rel, files=ent["files"], stats=ent["stats"], height_px=ent["height_px"],
                                    light=ent["light"], signature=sig, made=datetime.datetime.now().isoformat(timespec="seconds"), **extra)
            made += 1
            print(f"[gallery] {key}: {vname}", flush=True)
        names = {m["name"] for m in models}
        for vname, pm in prev.get("maps", {}).items():          # columns not made this time (--no-clean): kept if there
            if vname not in e["maps"] and vname.split("+")[0] in names and all(
                    os.path.exists(os.path.join(root, pm["dir"], f)) for f in pm["files"].values()):
                e["maps"][vname] = pm
        if "width" not in e:
            e.update(width=prev.get("width"), height=prev.get("height"), alpha=prev.get("alpha", False))
        for k in list(nets):
            if isinstance(k, tuple) and k[0] == key:
                del nets[k]
    sets = {}
    for key, e in pics.items():
        sets.setdefault(e["set"], []).append(key)
    manifest = dict(version=VERSION, updated=datetime.datetime.now().isoformat(timespec="seconds"),
                    models=[dict(name=m["name"], path=m["path"]) for m in models],
                    variants=sorted({v for e in pics.values() for v in e["maps"]}, key=lambda v: (v.split("+")[0], "+" in v)),
                    sets=[dict(name=s, pictures=sorted(k)) for s, k in sorted(sets.items())], pictures=pics)
    json.dump(manifest, open(mp, "w", encoding="utf-8"), indent=1)
    n_test = sum(1 for e in pics.values() if e["split"] == "test")
    print(f"[gallery] {len(pics)} pictures in {len(sets)} sets ({n_test} test), {len(variants)} model columns, "
          f"{made} map sets made; wrote {mp}", flush=True)
    install_viewer(root)
    return manifest


def install_viewer(root):
    for f in ("viewer.html", "viewer.js"):
        s = os.path.join(REPO, "viewer", f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(root, f))


def serve(root, port, open_browser=True):
    root = os.path.abspath(root)
    if not os.path.exists(os.path.join(root, "gallery.json")):
        raise SystemExit(f"{root}: no gallery.json yet (run without --serve first)")
    install_viewer(root)

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *x, **k):
            super().__init__(*x, directory=root, **k)

        def log_message(self, *x):
            pass

        def list_directory(self, path):                 # the work folder holds the training data: no listings
            self.send_error(403)

    srv = None
    for p in list(range(port, port + 20)) + [0]:
        try:
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", p), H)
            break
        except OSError:
            continue
    url = f"http://localhost:{srv.server_address[1]}/viewer.html"
    print(f"[gallery] {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the work folder")
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PATH", help="add or replace a model (saved in <root>/models.json)")
    ap.add_argument("--force", action="store_true", help="remake every map set")
    ap.add_argument("--no-clean", action="store_true", help="no <model>+clean columns")
    ap.add_argument("--glb", action="store_true", help="also a .glb quad per picture and model")
    ap.add_argument("--work", type=int, default=1024, help="longest side the pictures are processed at")
    ap.add_argument("--detail", type=float, default=0.35, help="the Hybrid normal's share of picture detail")
    ap.add_argument("--serve", action="store_true", help="serve the work folder for the viewer (after updating, unless --no-update)")
    ap.add_argument("--no-update", action="store_true")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    if not (a.serve and a.no_update):
        build(a)
    if a.serve:
        serve(a.root, a.port)


if __name__ == "__main__":
    sys.exit(main())
