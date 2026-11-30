"""
Label your art by clicking regions: a small local web app for the label files docs/labeling.md describes.

    python label_tool.py --root G:\\art_labels [--model runs\\local\\full\\m\\ckpt_last.pt] [--regions auto|sam|slic]

then open http://localhost:8770 (it opens by itself). The picture is cut into regions (Segment Anything when the
transformers package and its weights are available, otherwise superpixels from scikit-image); a click sets a whole
region, a brush fixes details. Layers: metal (metal / not metal), roughness (glossy / satin / matte), glow (glows /
does not). Unset pixels stay transparent = not labelled. With --model, the model's guess can be shown and its sure
regions accepted in one go. Labels are written next to each picture as <name>_metal.png, <name>_rough.png,
<name>_glow.png at the picture's own size.

Region maps and model guesses are cached in <root>/.label_cache (delete it to recompute).
"""
import argparse, hashlib, io, json, os, sys, threading, urllib.parse, webbrowser
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PICTURE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".tga", ".bmp", ".tif", ".tiff")
LAYERS = ("metal", "rough", "glow")
WORK = 1024


# ------------------------------------------------------------------ pictures
def list_pictures(root):
    out = []
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for f in sorted(files):
            stem, ext = os.path.splitext(f)
            if ext.lower() in PICTURE_EXT and not stem.lower().endswith(tuple("_" + l for l in LAYERS)):
                out.append(os.path.relpath(os.path.join(dirpath, f), root).replace("\\", "/"))
    return out


def label_path(root, rel, layer):
    return os.path.join(root, os.path.splitext(rel)[0] + f"_{layer}.png")


def work_size(size):
    s = min(1.0, WORK / max(size))
    return max(1, round(size[0] * s)), max(1, round(size[1] * s))


def png_bytes(im):
    b = io.BytesIO()
    im.save(b, "PNG", compress_level=3)
    return b.getvalue()


# ------------------------------------------------------------------ regions
class Regions:
    def __init__(self, mode):
        self.mode, self.sam = mode, None
        if mode in ("auto", "sam"):
            try:
                from transformers import pipeline
                import torch
                self.sam = pipeline("mask-generation", model="facebook/sam-vit-base", device=0 if torch.cuda.is_available() else -1)
                print("regions: Segment Anything (facebook/sam-vit-base)", flush=True)
            except Exception as e:
                if mode == "sam":
                    raise SystemExit(f"Segment Anything is not available ({e}); pip install transformers, or use --regions slic")
                print(f"regions: superpixels (Segment Anything not available: {str(e).splitlines()[0][:120]})", flush=True)

    def compute(self, img, fine):
        """-> int32 region ids (H, W) for an RGB float image at working size. fine: many small regions."""
        H, W = img.shape[:2]
        if self.sam is not None and not fine:
            res = self.sam(Image.fromarray((img * 255).astype(np.uint8)), points_per_batch=64)
            masks = sorted((np.asarray(m, bool) for m in res["masks"]), key=lambda m: m.sum())
            ids = np.zeros((H, W), np.int32)
            for k, m in enumerate(masks, 1):                             # small masks first: details win
                ids[(ids == 0) & m] = k
            rest = ids == 0
            if rest.any():                                               # what no mask covers: superpixels
                sp = self._superpixels(img, 300) + ids.max()
                ids[rest] = sp[rest]
            return self._relabel(ids)
        return self._superpixels(img, 1500 if fine else 250)

    @staticmethod
    def _superpixels(img, n):
        try:
            from skimage.segmentation import slic
            return slic(img, n_segments=n, compactness=12, start_label=1, channel_axis=-1).astype(np.int32)
        except ImportError:
            from scipy import ndimage as ndi                            # without scikit-image: quantised colour + grid
            q = (np.clip(img, 0, 0.999) * 6).astype(np.int32)
            code = q[..., 0] * 36 + q[..., 1] * 6 + q[..., 2]
            H, W = code.shape
            step = max(8, int(np.sqrt(H * W / n)))
            yy, xx = np.mgrid[0:H, 0:W]
            code = code * 10000 + (yy // step) * 100 + (xx // step)
            ids = np.zeros((H, W), np.int32)
            nxt = 1
            for c in np.unique(code):
                lab, k = ndi.label(code == c)
                ids[lab > 0] = lab[lab > 0] + nxt - 1
                nxt += k
            return ids

    @staticmethod
    def _relabel(ids):
        _, inv = np.unique(ids, return_inverse=True)
        return (inv.reshape(ids.shape) + 1).astype(np.int32)


def ids_to_png(ids):
    rgb = np.stack([ids & 255, (ids >> 8) & 255, (ids >> 16) & 255], -1).astype(np.uint8)
    return png_bytes(Image.fromarray(rgb))


# ------------------------------------------------------------------ server
class App:
    def __init__(self, a):
        self.root, self.a = os.path.abspath(a.root), a
        self.cache = os.path.join(self.root, ".label_cache")
        os.makedirs(self.cache, exist_ok=True)
        self.regions = Regions(a.regions)
        self.model = None
        if a.model:
            from evaluate_materials import load_model
            self.model = load_model(a.model)
            print(f"model: {a.model}", flush=True)
        self.lock = threading.Lock()

    def key(self, rel, what):
        p = os.path.join(self.root, rel)
        st = os.stat(p)
        h = hashlib.md5(f"{rel}|{st.st_size}|{int(st.st_mtime)}|{what}".encode()).hexdigest()[:20]
        return os.path.join(self.cache, h + ".png")

    def picture(self, rel):
        im = Image.open(os.path.join(self.root, rel))
        im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")
        return im

    def work_image(self, rel):
        im = self.picture(rel).convert("RGB")
        return np.asarray(im.resize(work_size(im.size), Image.LANCZOS), np.float32) / 255, im.size

    def regions_png(self, rel, fine):
        k = self.key(rel, f"regions{int(fine)}{self.a.regions}")
        if not os.path.exists(k):
            with self.lock:
                img, _ = self.work_image(rel)
                open(k, "wb").write(ids_to_png(self.regions.compute(img, fine)))
        return open(k, "rb").read()

    def prob_png(self, rel, layer):
        if self.model is None:
            return None
        k = self.key(rel, f"prob_{layer}_{os.path.basename(self.a.model)}")
        if not os.path.exists(k):
            import torch
            import model_torch as MT
            with self.lock, torch.no_grad():
                img, _ = self.work_image(rel)
                o = MT.predict_all(self.model, img)
            for lay, arr in (("metal", o["metal"]), ("rough", o["rough"]), ("glow", o["emissive"])):
                kk = self.key(rel, f"prob_{lay}_{os.path.basename(self.a.model)}")
                Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)).save(kk)
        return open(k, "rb").read()

    def label_png(self, rel, layer):
        p = label_path(self.root, rel, layer)
        if not os.path.exists(p):
            return None
        im = Image.open(p).convert("RGBA")
        size = self.picture(rel).size
        return png_bytes(im.resize(work_size(size), Image.NEAREST))

    def save_label(self, rel, layer, data):
        im = Image.open(io.BytesIO(data)).convert("RGBA")
        size = self.picture(rel).size
        im = im.resize(size, Image.NEAREST)
        a = np.asarray(im)
        p = label_path(self.root, rel, layer)
        if a[..., 3].max() == 0:                                         # nothing labelled: no file
            if os.path.exists(p):
                os.remove(p)
            return
        im.save(p)

    def status(self, rel):
        return {l: os.path.exists(label_path(self.root, rel, l)) for l in LAYERS}


def make_handler(app):
    import http.server

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body=b"", ctype="application/octet-stream"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def q(self):
            u = urllib.parse.urlparse(self.path)
            return u.path, {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}

        def safe_rel(self, rel):
            p = os.path.abspath(os.path.join(app.root, rel))
            if not p.startswith(app.root + os.sep) or not os.path.isfile(p):
                raise ValueError("not a picture under the root")
            return rel

        def do_GET(self):
            path, q = self.q()
            try:
                if path in ("/", "/index.html"):
                    return self.send(200, open(os.path.join(HERE, "label_tool.html"), "rb").read(), "text/html; charset=utf-8")
                if path == "/api/list":
                    pics = list_pictures(app.root)
                    body = json.dumps(dict(root=app.root, model=bool(app.model), regions=app.a.regions,
                                           pictures=[dict(rel=r, labels=app.status(r)) for r in pics])).encode()
                    return self.send(200, body, "application/json")
                rel = self.safe_rel(q.get("rel", ""))
                if path == "/api/image":
                    im = app.picture(rel)
                    return self.send(200, png_bytes(im.resize(work_size(im.size), Image.LANCZOS)), "image/png")
                if path == "/api/regions":
                    return self.send(200, app.regions_png(rel, q.get("fine") == "1"), "image/png")
                if path == "/api/prob":
                    b = app.prob_png(rel, q.get("layer", "metal"))
                    return self.send(200, b, "image/png") if b else self.send(404)
                if path == "/api/label":
                    b = app.label_png(rel, q.get("layer", "metal"))
                    return self.send(200, b, "image/png") if b else self.send(204)          # no label yet
                return self.send(404)
            except Exception as e:
                return self.send(500, str(e).encode(), "text/plain")

        def do_POST(self):
            path, q = self.q()
            try:
                if path == "/api/label":
                    rel = self.safe_rel(q.get("rel", ""))
                    layer = q.get("layer", "metal")
                    if layer not in LAYERS:
                        raise ValueError("unknown layer")
                    n = int(self.headers.get("Content-Length", 0))
                    app.save_label(rel, layer, self.rfile.read(n))
                    return self.send(200, json.dumps(app.status(rel)).encode(), "application/json")
                return self.send(404)
            except Exception as e:
                return self.send(500, str(e).encode(), "text/plain")
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the labels folder (docs/labeling.md): pictures in train/ and test/")
    ap.add_argument("--model", default=None, help="a checkpoint whose guesses can be shown and accepted")
    ap.add_argument("--regions", default="auto", choices=["auto", "sam", "slic"])
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    import http.server
    app = App(a)
    srv = None
    for p in list(range(a.port, a.port + 20)) + [0]:
        try:
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", p), make_handler(app))
            break
        except OSError:
            continue
    url = f"http://localhost:{srv.server_address[1]}/"
    print(f"{len(list_pictures(app.root))} pictures in {app.root}\nopen {url}  (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
