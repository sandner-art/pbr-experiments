"""
glTF 2.0 models -> material folders for pbr_materials.py (one sub-folder per texture set).

A glTF metal-rough material keeps its maps in UV atlases: base colour, a normal map (OpenGL convention), and
metallicRoughnessTexture (G = roughness, B = metalness, both multiplied by the material's factors). This writes
basecolor.png, normalgl.png, roughness.png, metallic.png (and emission.png) per texture set, so atlases from
sample models (Khronos glTF-Sample-Assets, your own game assets) can be relit and scored like scanned materials.

    python tools/gltf_materials.py Models/*/glTF/*.gltf --out data/mats_gltf [--min-size 256]

The atlases' unused areas are kept (they are a small share and the crops are random). Materials without a
base-colour texture are skipped; without a normal map the surface is flat; without a metal-rough texture the
factors fill the maps. Embedded (data: URI) and KTX2 images are skipped.
"""
import argparse, hashlib, json, os, re, sys
import numpy as np
from PIL import Image


def load_rgba(path):
    im = Image.open(path)
    return np.asarray(im.convert("RGBA")).astype(np.float32) / 255.0


def resize(a, w, h):
    if a.shape[1] == w and a.shape[0] == h:
        return a
    chans = [np.asarray(Image.fromarray(a[..., c].astype(np.float32), "F").resize((w, h), Image.BILINEAR)) for c in range(a.shape[-1])]
    return np.stack(chans, -1)


def save8(path, a):
    a = np.clip(a, 0, 1)
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(path)


def convert(gltf_path, out_dir, min_size=256, seen=None):
    g = json.load(open(gltf_path))
    base = os.path.dirname(gltf_path)
    model = os.path.basename(os.path.dirname(os.path.dirname(gltf_path))) or os.path.splitext(os.path.basename(gltf_path))[0]
    images, textures = g.get("images", []), g.get("textures", [])
    seen = seen if seen is not None else set()

    def tex_path(info):
        if not info or "index" not in info:
            return None
        t = textures[info["index"]]
        src = t.get("source")
        for ext in ("EXT_texture_webp", "KHR_texture_basisu", "MSFT_texture_dds"):
            if ext in t.get("extensions", {}) and ext == "EXT_texture_webp":
                src = t["extensions"][ext]["source"]
        if src is None:
            return None
        uri = images[src].get("uri", "")
        if not uri or uri.startswith("data:") or uri.lower().endswith(".ktx2"):
            return None
        p = os.path.join(base, uri.replace("%20", " "))
        return p if os.path.exists(p) else None

    written = []
    for mi, m in enumerate(g.get("materials", [])):
        pbr = m.get("pbrMetallicRoughness", {})
        bc_p = tex_path(pbr.get("baseColorTexture"))
        if bc_p is None:
            continue
        n_p = tex_path(m.get("normalTexture"))
        mr_p = tex_path(pbr.get("metallicRoughnessTexture"))
        em_p = tex_path(m.get("emissiveTexture"))
        bcf = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1]), np.float32)
        mf, rf = float(pbr.get("metallicFactor", 1.0)), float(pbr.get("roughnessFactor", 1.0))
        ef = np.array(m.get("emissiveFactor", [0, 0, 0]), np.float32)
        key = hashlib.md5(json.dumps([bc_p, n_p, mr_p, em_p, bcf.tolist(), mf, rf]).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        bc = load_rgba(bc_p)
        h, w = bc.shape[:2]
        if min(h, w) < min_size:
            continue
        # base colour factor multiplies in linear space; most factors are 1
        lin = np.where(bc[..., :3] <= 0.04045, bc[..., :3] / 12.92, ((bc[..., :3] + 0.055) / 1.055) ** 2.4) * bcf[:3]
        bc_srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.clip(lin, 0, 1) ** (1 / 2.4) - 0.055)
        nrm = resize(load_rgba(n_p), w, h)[..., :3] if n_p else np.tile(np.array([0.5, 0.5, 1.0], np.float32), (h, w, 1))
        if mr_p:
            mr = resize(load_rgba(mr_p), w, h)
            rough, metal = np.clip(mr[..., 1] * rf, 0, 1), np.clip(mr[..., 2] * mf, 0, 1)
        else:
            rough, metal = np.full((h, w), rf, np.float32), np.full((h, w), mf, np.float32)
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{model}__{m.get('name') or 'mat'}_{mi}")
        d = os.path.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        save8(os.path.join(d, "basecolor.png"), bc_srgb)
        save8(os.path.join(d, "normalgl.png"), nrm)
        save8(os.path.join(d, "roughness.png"), rough)
        save8(os.path.join(d, "metallic.png"), metal)
        if em_p and ef.max() > 0:
            em = resize(load_rgba(em_p), w, h)[..., :3] * ef
            save8(os.path.join(d, "emission.png"), em)
        json.dump(dict(model=model, material=m.get("name"), source=os.path.relpath(gltf_path), size=[w, h],
                       metal_share=float((metal > 0.5).mean()), rough_mean=float(rough.mean()),
                       has_normal=bool(n_p), has_mr=bool(mr_p)),
                  open(os.path.join(d, "source.json"), "w"), indent=1)
        written.append(name)
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gltf", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-size", type=int, default=256)
    a = ap.parse_args()
    seen, total = set(), 0
    for p in a.gltf:
        try:
            w = convert(p, a.out, a.min_size, seen)
            total += len(w)
            print(f"{p}: {len(w)} texture sets", flush=True)
        except Exception as e:
            print(f"{p}: skipped ({e})", flush=True)
    print(f"{total} texture sets -> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
