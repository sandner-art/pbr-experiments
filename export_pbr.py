"""
Map sets for looking at the networks' results in a real PBR renderer: your pictures and held-out test samples, one
folder per picture and model, with every map, the packed textures Unity / glTF / Unreal want and a .glb quad.

    python export_pbr.py --images art/*.png --models models/pbr_net_v3.pt runs/local/medium/m/ckpt_last.pt --names v3 m \
        --out results/local/medium/pbr
    python export_pbr.py --shards "data/local/medium/mat_test_mosaic/shard_*" --pick 6 --models ... --names ... --out ...
    python export_pbr.py --serve results/local/medium/pbr        # the comparison viewer at http://localhost:8765

Test samples (--shards) also get a "truth" set from their ground truth, so a model can be compared with the real
maps under the same light. Each call adds to <out>/index.json; the viewer (viewer.html in <out>) lists everything in it.

Per picture <p> and model <m>, in <out>/<p>/<m>/:
  <p>_albedo.png            base colour (sRGB; the picture's alpha kept)
  <p>_normal.png            the network's normal map (OpenGL / Unity / glTF / Blender convention: green = up)
  <p>_normal_hybrid.png     the network plus the picture's fine detail (the generator's Hybrid at --detail)
  <p>_height.png            16-bit height integrated from the hybrid normals (for parallax / displacement)
  <p>_roughness.png, <p>_metallic.png, <p>_ao.png
  <p>_emission.png          the picture's colour where the glow head fires (sRGB)
  <p>_metallic_smoothness.png   Unity Built-in Standard and URP Lit: R metal, A smoothness
  <p>_mask_map.png          Unity HDRP Lit: R metal, G AO, B detail mask (0), A smoothness
  <p>_orm.png               glTF / Unreal / three.js: R AO, G roughness, B metal
  <p>_material.png          the generator's _material pack (R roughness, G metal, B thin = 0, A cast shadow, 1 = shadow)
  <p>_<m>.glb               a quad with all of the above as a glTF PBR material (drag it into any glTF viewer)
For Unreal (DirectX normals) flip the green channel of the normal maps.
"""
import argparse, glob, json, os, shutil, struct, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
VIEWER = os.path.join(HERE, "viewer")


# ------------------------------------------------------------------ maps
def to8(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def normal_rgb(n):
    return to8(n * 0.5 + 0.5)


def height_from_normal(n):
    from methods import normal_to_slopes, robust_clip, frankot_chellappa
    p, q = normal_to_slopes(n)
    return frankot_chellappa(*robust_clip(p, q))


def predict(model, img, detail):
    """Network maps for one picture (float arrays) plus the hybrid normal and an integrated height."""
    import torch
    import model_torch as MT
    from methods import normal_to_slopes, hybrid_slopes, slopes_to_normal
    with torch.no_grad():
        o = MT.predict_all(model, img)
    p, q, z = hybrid_slopes(img, *normal_to_slopes(o["normal"]), detail=detail)
    return dict(albedo=np.clip(o["albedo"], 0, 1), normal=o["normal"], normal_hybrid=slopes_to_normal(p, q), height=z,
                rough=o["rough"], metal=o["metal"], ao=o["ao"], glow=o["emissive"], shadow=o["shadow"],
                light=[float(x) for x in o["light"]])


def truth(s):
    """Ground-truth maps of a test sample, in the same form as predict()."""
    H, W = s["render"].shape[:2]
    h = s.get("height")
    az, el = np.radians(s["meta"].get("az", 0.0)), np.radians(s["meta"].get("el", 45.0))     # the render's light
    return dict(albedo=s["albedo"], normal=s["normal"], normal_hybrid=None, height=h if h is not None else height_from_normal(s["normal"]),
                rough=s.get("rough", np.full((H, W), 0.6, np.float32)), metal=s.get("metal", np.zeros((H, W), np.float32)),
                ao=s.get("ao", np.ones((H, W), np.float32)), glow=np.clip(s["emissive"], 0, 1),
                shadow=s.get("shadow", np.zeros((H, W), np.float32)), light=[float(np.cos(el) * np.cos(az)), float(np.cos(el) * np.sin(az)), float(np.sin(el))])


def write_set(folder, stem, M, picture, alpha):
    """All files of one picture x model; returns the manifest entry (file names relative to the set folder)."""
    os.makedirs(folder, exist_ok=True)
    H, W = picture.shape[:2]
    f = {}

    def save(key, arr):
        name = f"{stem}_{key}.png"
        Image.fromarray(arr).save(os.path.join(folder, name), compress_level=6)      # uint16 -> 16-bit grey
        f[key] = name
        return name

    alb = to8(M["albedo"])
    save("albedo", np.dstack([alb, to8(alpha)]) if alpha is not None else alb)
    save("normal", normal_rgb(M["normal"]))
    if M.get("normal_hybrid") is not None:
        save("normal_hybrid", normal_rgb(M["normal_hybrid"]))
    z = M["height"].astype(np.float64)
    z = z - z.min()
    zr = float(z.max()) or 1.0
    save("height", (z / zr * 65535 + 0.5).astype(np.uint16))
    rough, metal, ao = (np.clip(M[k], 0, 1) for k in ("rough", "metal", "ao"))
    save("roughness", to8(rough)); save("metallic", to8(metal)); save("ao", to8(ao))
    glow = np.clip(M["glow"], 0, 1)
    save("emission", to8(picture * glow[..., None]))
    smooth = 1 - rough
    save("metallic_smoothness", np.dstack([to8(metal)] * 3 + [to8(smooth)]))
    save("mask_map", np.dstack([to8(metal), to8(ao), np.zeros((H, W), np.uint8), to8(smooth)]))
    save("orm", np.dstack([to8(ao), to8(rough), to8(metal)]))
    save("material", np.dstack([to8(rough), to8(metal), np.zeros((H, W), np.uint8), to8(np.clip(M["shadow"], 0, 1))]))
    return dict(files=f, height_px=zr, light=M.get("light"),
                stats=dict(metal_share=float((metal > 0.5).mean()), rough_mean=float(rough.mean()), glow_share=float((glow > 0.5).mean())))


# ------------------------------------------------------------------ glTF
def write_glb(path, folder, files, aspect, alpha, name):
    """A 1 x aspect quad (facing +Z, tangents included) with the set as a glTF metallic-roughness material."""
    w, h = (1.0, 1.0 / aspect) if aspect >= 1 else (aspect, 1.0)
    pos = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], np.float32)
    nrm = np.tile(np.array([0, 0, 1], np.float32), (4, 1))
    tan = np.tile(np.array([1, 0, 0, 1], np.float32), (4, 1))
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)          # glTF: uv (0, 0) is the image's top left
    idx = np.array([0, 1, 2, 0, 2, 3], np.uint16)
    blobs, views = [], []

    def add(data, target=None):
        off = sum(len(b) for b in blobs)
        blobs.append(data + b"\0" * (-len(data) % 4))
        v = dict(buffer=0, byteOffset=off, byteLength=len(data))
        if target:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    acc = []
    for arr, typ, extra in ((pos, "VEC3", dict(min=pos.min(0).tolist(), max=pos.max(0).tolist())), (nrm, "VEC3", {}), (tan, "VEC4", {}), (uv, "VEC2", {})):
        acc.append(dict(bufferView=add(arr.tobytes(), 34962), componentType=5126, count=4, type=typ, **extra))
    acc.append(dict(bufferView=add(idx.tobytes(), 34963), componentType=5123, count=6, type="SCALAR"))
    images, textures = [], []
    for key in ("albedo", "orm", "normal_hybrid" if "normal_hybrid" in files else "normal", "emission"):
        images.append(dict(bufferView=add(open(os.path.join(folder, files[key]), "rb").read()), mimeType="image/png", name=key))
        textures.append(dict(sampler=0, source=len(images) - 1))
    mat = dict(name=name, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicRoughnessTexture=dict(index=1), metallicFactor=1.0, roughnessFactor=1.0),
               normalTexture=dict(index=2, scale=1.0), occlusionTexture=dict(index=1, strength=1.0), emissiveTexture=dict(index=3),
               emissiveFactor=[1.0, 1.0, 1.0], alphaMode="MASK" if alpha else "OPAQUE")
    if alpha:
        mat["alphaCutoff"] = 0.5
    bin_ = b"".join(blobs)
    gl = dict(asset=dict(version="2.0", generator="texturemapgen export_pbr.py"), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0, name=name)],
              meshes=[dict(name=name, primitives=[dict(attributes=dict(POSITION=0, NORMAL=1, TANGENT=2, TEXCOORD_0=3), indices=4, material=0)])],
              materials=[mat], textures=textures, images=images, samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],
              accessors=acc, bufferViews=views, buffers=[dict(byteLength=len(bin_))])
    js = json.dumps(gl, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_)))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(bin_), 0x004E4942) + bin_)


# ------------------------------------------------------------------ inputs
def load_picture(p, work):
    im = Image.open(p)
    alpha = None
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
    s = work / max(im.size)
    if s < 1:
        im = im.resize((max(16, round(im.width * s)), max(16, round(im.height * s))), Image.LANCZOS)
    a = np.asarray(im, np.float32) / 255
    if a.ndim == 3 and a.shape[2] == 4:
        alpha = a[..., 3]
        if alpha.min() > 0.99:
            alpha = None
        a = a[..., :3]
    elif a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    return np.ascontiguousarray(a[..., :3]), alpha


PICTURE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".tga", ".bmp", ".tif", ".tiff")


def find_pictures(path):
    """A picture file, or every picture in a folder and its sub-folders (any letter case of the extensions)."""
    if not os.path.isdir(path):
        return [path] if os.path.isfile(path) else []
    out = []
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        out += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(PICTURE_EXT)]
    return out


def describe_folder(path, n=8):
    """What is in a folder that held no pictures (for the message)."""
    try:
        names = sorted(os.listdir(path))
    except OSError as e:
        return str(e)
    return (", ".join(names[:n]) + (f" ... ({len(names)} entries)" if len(names) > n else "")) if names else "the folder is empty"


def pick_samples(sh, n):
    """n test samples spread over the set, mixed metal / non-metal ones first (the most telling under a moving light)."""
    mixed, rest = [], []
    for j in range(len(sh)):
        s = sh.sample(j)
        m = s.get("metal")
        share = float((m > 0.5).mean()) if m is not None else 0.0
        (mixed if 0.08 < share < 0.92 else rest).append(j)
    take = lambda xs, k: [xs[int((i + 0.5) * len(xs) / k)] for i in range(k)] if xs and k > 0 else []     # evenly spread
    a = take(mixed, min(len(mixed), (n + 1) // 2))
    return sorted(set(a + take(rest, n - len(a))))


def safe(s):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)[:60]


# ------------------------------------------------------------------ viewer
def install_viewer(out):
    """Copy viewer.html (and its script) next to index.json."""
    for name in ("viewer.html", "viewer.js"):
        src = os.path.join(VIEWER, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out, name))


def serve(folder, port=8765, open_browser=True):
    """The viewer needs http (browsers refuse textures from file:// pages in WebGL); this serves <folder> locally."""
    import functools, http.server, threading, webbrowser
    folder = os.path.abspath(folder)
    if not os.path.exists(os.path.join(folder, "index.json")):
        raise SystemExit(f"{folder}: no index.json (run the export first)")
    install_viewer(folder)

    class H(http.server.SimpleHTTPRequestHandler):
        # explicit types: on Windows the registry can map .js to text/plain, which browsers refuse for scripts
        extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".json": "application/json",
                          ".png": "image/png", ".jpg": "image/jpeg", ".glb": "model/gltf-binary", ".html": "text/html"}

        def log_message(self, *a):
            pass

    handler = functools.partial(H, directory=folder)
    srv = None
    # Windows reserves port ranges (Hyper-V, WSL, Docker) and refuses them with WinError 10013: try the next ports,
    # then any free port the system picks
    for p in list(range(port, port + 20)) + [0]:
        try:
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", p), handler)
            break
        except OSError as e:
            if p == port:
                print(f"port {port} is not available ({e.strerror or e}); trying others", flush=True)
    if srv is None:
        raise SystemExit("could not open a local port for the viewer; open viewer.html from the folder directly and pick the folder")
    port = srv.server_address[1]
    url = f"http://localhost:{port}/viewer.html"
    print(f"serving {folder}\nopen {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="*", default=[], help="pictures (png / jpg; a folder takes every picture in it)")
    ap.add_argument("--shards", nargs="*", default=[], help="test shard globs: samples with ground truth")
    ap.add_argument("--pick", type=int, default=6, help="test samples per shard glob")
    ap.add_argument("--set-prefix", default="", help="prefix for the test sample set names, e.g. real_mosaic")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", type=int, default=1024, help="longest side the pictures are processed at (the generator: up to 1024)")
    ap.add_argument("--detail", type=float, default=0.35, help="the hybrid normal's share of picture detail (generator default 0.35)")
    ap.add_argument("--serve", default=None, metavar="FOLDER", help="serve an export folder for the viewer and open it")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-glb", action="store_true")
    a = ap.parse_args()
    if a.serve:
        return serve(a.serve, a.port)
    if not a.out or not a.models:
        ap.error("give --out and --models (or --serve FOLDER)")
    import torch
    from evaluate_materials import load_model
    from data import Shards
    names = a.names or [os.path.splitext(os.path.basename(m))[0] for m in a.models]
    if len(names) != len(a.models):
        ap.error("--names must match --models")
    models = [(n, load_model(p)) for n, p in zip(names, a.models)]
    dev = next(models[0][1].parameters()).device
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""), flush=True)
    os.makedirs(a.out, exist_ok=True)
    ip = os.path.join(a.out, "index.json")
    index = json.load(open(ip, encoding="utf-8")) if os.path.exists(ip) else dict(sets=[])
    sets = {s["name"]: s for s in index["sets"]}

    jobs = []                                            # (set name, picture, alpha, truth maps or None, source)
    pics = []
    for p in a.images:
        found = find_pictures(p)
        if not found:
            print(f"no pictures in {p} ({', '.join(PICTURE_EXT)}): {describe_folder(p) if os.path.isdir(p) else 'no such file'}", flush=True)
        pics += found
    used = set()
    for p in pics:
        try:
            img, alpha = load_picture(p, a.work)
        except Exception as e:                      # an unreadable file should not stop the export
            print(f"{p}: skipped ({e})", flush=True)
            continue
        name = base = safe(os.path.splitext(os.path.basename(p))[0])
        k = 2
        while name.lower() in used:                 # the same name in two sub-folders (Windows ignores letter case)
            name = f"{base}_{k}"; k += 1
        used.add(name.lower())
        jobs.append((name, img, alpha, None, dict(kind="picture", source=os.path.basename(p))))
    for g in a.shards:
        sh = Shards([g])
        tag = a.set_prefix or os.path.basename(os.path.dirname(g)) or "test"
        for j in pick_samples(sh, a.pick):
            s = sh.sample(j)
            mat = str(s["meta"].get("material", ""))
            jobs.append((safe(f"{tag}_{j:04d}"), s["render"], None, truth(s), dict(kind="test", source=f"{tag} #{j}", material=mat)))

    for name, img, alpha, gt, info in jobs:
        H, W = img.shape[:2]
        root = os.path.join(a.out, name)
        os.makedirs(root, exist_ok=True)
        Image.fromarray(np.dstack([to8(img), to8(alpha)]) if alpha is not None else to8(img)).save(os.path.join(root, "picture.png"))
        entry = sets.get(name, dict(name=name, models={}))
        entry.update(info, width=W, height=H, picture="picture.png", alpha=alpha is not None)
        runs = ([("truth", gt)] if gt is not None else []) + [(n, None) for n, _ in models]
        for n, maps in runs:
            if maps is None:
                maps = predict(dict(models)[n], img, a.detail)
            folder = os.path.join(root, n)
            e = write_set(folder, name, maps, img, alpha)
            if not a.no_glb:
                g = f"{name}_{n}.glb"
                write_glb(os.path.join(folder, g), folder, e["files"], W / H, alpha is not None, f"{name}_{n}")
                e["files"]["glb"] = g
            e["dir"] = f"{name}/{n}"
            entry["models"][n] = e
        sets[name] = entry
        print(f"{name}: {', '.join(entry['models'])}", flush=True)

    order = [s["name"] for s in index["sets"]]
    index["sets"] = [sets[k] for k in order if k in sets] + [sets[k] for k in sets if k not in order]
    index["detail"] = a.detail
    json.dump(index, open(ip, "w", encoding="utf-8"), indent=1)
    install_viewer(a.out)
    print(f"{len(jobs)} sets -> {a.out}  (view: python export_pbr.py --serve {a.out})")


if __name__ == "__main__":
    sys.exit(main())
