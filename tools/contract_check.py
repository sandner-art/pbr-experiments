"""Checks generated map files against the Eryxian map contract (BACKGROUND_FX_MAPS_HANDOFF.md, sections 2-4).

    python tools/contract_check.py <folder> [<folder> ...]

For every <name>_maps.json found: the files beside it, their sizes and encodings, the exact indices in _ids against
the sidecar, the order masks' uniform histograms, _flowdir unit vectors, exclusive glow groups, fuel sources inside
the warm glow, the optional v0.5 _scene and v0.6 _solid_normal / _fluid_normal files, and (when a
<name>_importer_manifest.json or Unity .meta files are present) the import settings.
Exit code 1 when anything fails."""
import sys, os, json, glob, re
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

PACKS = {"_relief": ["Height|Depth", "AO", "Cavity", "EdgeWear"], "_material": ["Roughness", "Metal", "Thin", "CastShadow"],
         "_ids": ["EmitterIndex", "PartIndex", "PartID", "PartEdges"], "_order": ["SnowOrder", "WetOrder", "DissolveOrder", "CreepOrder"],
         "_fuel": ["FuelBurnable", "FuelSource", "None", "None"], "_fx": ["Heat", "FogLow", "Scorch", "Wet"],
         "_scene": ["GroundHeight", "Sky", "DepthEdges", "Distance"]}       # v0.5, optional (Scene depth)
EXPECTED = ["_normal", "_glow", "_fx", "_relief", "_material", "_ids", "_order", "_fuel", "_horizon", "_horizon2", "_flowdir"]


def load(path):
    im = Image.open(path)
    a = np.asarray(im)
    bits = 16 if a.dtype == np.uint16 or im.mode in ("I;16", "I;16B", "I") else 8
    return a, bits


class Report:
    def __init__(self, name): self.name, self.rows = name, []
    def check(self, what, ok, detail=""): self.rows.append((what, bool(ok), detail))
    def show(self):
        print(f"\n== {self.name}")
        for w, ok, d in self.rows:
            print(f"  {'PASS' if ok else 'FAIL'}  {w}" + (f"  ({d})" if d else ""))
        return all(ok for _, ok, _ in self.rows)


def meta_settings(png):
    """Importer settings from a Unity .meta file, when there is one."""
    m = png + ".meta"
    if not os.path.exists(m):
        return None
    t = open(m).read()
    g = lambda k: (re.search(rf"^\s*{k}:\s*(-?\d+)", t, re.M) or [None, None])[1]
    return dict(srgb=g("sRGBTexture") == "1", mips=g("enableMipMap") == "1", filter=g("filterMode"), compression=g("textureCompression"))


def check_one(side):
    stem = side[:-len("_maps.json")]
    R = Report(os.path.basename(stem))
    try:
        sc = json.load(open(side))
    except Exception as e:
        R.check("sidecar parses as JSON", False, str(e)); return R.show()
    W, H = sc.get("width"), sc.get("height")
    R.check("sidecar schema 2", sc.get("schema") == 2, f"schema {sc.get('schema')}")
    for k in ("generator", "source", "width", "height", "strength", "emitters"):
        R.check(f"sidecar has '{k}'", k in sc)
    files = {suf: stem + suf + ".png" for suf in EXPECTED}
    present = {suf: p for suf, p in files.items() if os.path.exists(p)}
    missing = [s for s in EXPECTED if s not in present]
    R.check("all Eryxian pack files present", not missing, "missing " + ", ".join(missing) if missing else f"{len(present)} files")
    img = {}
    for suf, p in present.items():
        a, bits = load(p)
        img[suf] = a
        R.check(f"{suf}: {W}x{H}", a.shape[1] == W and a.shape[0] == H, f"{a.shape[1]}x{a.shape[0]}")
    for suf in ("_height", "_depth"):
        p = stem + suf + ".png"
        if os.path.exists(p):
            R.check(f"{suf}: 16-bit", load(p)[1] == 16)
    # packs listed in the sidecar match the contract
    packs = sc.get("packs", {})
    for suf, kinds in PACKS.items():
        if suf in packs:
            ok = all(re.fullmatch(k, v) for k, v in zip(kinds, packs[suf]))
            R.check(f"sidecar packs[{suf}] = contract layout", ok, ", ".join(packs[suf]))
    # --- v0.5 scene depth (optional): the _scene file and the sidecar's depth block agree
    if os.path.exists(stem + "_scene.png"):
        a, _ = load(stem + "_scene.png")
        R.check(f"_scene: {W}x{H}", a.shape[1] == W and a.shape[0] == H, f"{a.shape[1]}x{a.shape[0]}")
        dj = sc.get("depth")
        R.check("sidecar has 'depth' (scene depth was used)", isinstance(dj, dict), "" if dj else "no depth block: _scene is black")
        if isinstance(dj, dict) and a.ndim == 3:
            sky = (a[..., 1] > 127).mean()
            R.check("_scene G sky fraction matches the sidecar", abs(sky - dj.get("sky_fraction", 0)) < 0.02, f"{sky:.3f} vs {dj.get('sky_fraction', 0):.3f}")
            g = dj.get("ground")
            if g:
                n = np.array(g["plane"][:3], float)
                R.check("ground plane normal is unit length", abs(np.linalg.norm(n) - 1) < 1e-3, f"|n| {np.linalg.norm(n):.4f}")
                R.check("ground tilt consistent with the plane", abs(np.degrees(np.arccos(min(1, abs(n[2])))) - g["tilt_deg"]) < 0.5 or g.get("snapped"),
                        f"tilt {g['tilt_deg']:.1f}, snapped {g.get('snapped')}")
    # --- v0.6 normal variants (optional): unit normals facing the viewer, the sidecar's normals block
    variants = [suf for suf in ("_solid_normal", "_fluid_normal") if os.path.exists(stem + suf + ".png")]
    for suf in variants:
        a, bits = load(stem + suf + ".png")
        R.check(f"{suf}: {W}x{H}", a.shape[1] == W and a.shape[0] == H, f"{a.shape[1]}x{a.shape[0]}")
        n = a[..., :3].astype(np.float64) / (65535.0 if bits == 16 else 255.0) * 2 - 1
        ln = np.linalg.norm(n, axis=-1)
        R.check(f"{suf}: unit normals facing the viewer (B > 0.5)", np.abs(ln - 1).max() < 0.03 and (a[..., 2] > (32767 if bits == 16 else 127)).all(),
                f"max |len-1| {np.abs(ln - 1).max():.4f}, min z {n[..., 2].min():.3f}")
        present[suf] = stem + suf + ".png"
    if variants:
        nb = sc.get("normals")
        R.check("sidecar has 'normals' (solid / fluid written)", isinstance(nb, dict), "" if nb else "missing")
        if isinstance(nb, dict):
            if "_solid_normal" in variants:
                R.check("normals.solid: steady, shape", "steady" in nb.get("solid", {}) and "shape" in nb.get("solid", {}), json.dumps(nb.get("solid"))[:80])
            if "_fluid_normal" in variants:
                R.check("normals.fluid: blur_px, strength", "blur_px" in nb.get("fluid", {}) and "strength" in nb.get("fluid", {}), json.dumps(nb.get("fluid"))[:80])
            rb = nb.get("rubber_px_per_step")
            if rb:
                R.check("rubber score: solid <= normal <= fluid (when measured)", rb.get("solid", 0) <= rb.get("normal", 1e9) * 1.05 and rb.get("normal", 0) <= rb.get("fluid", 1e9) * 1.05,
                        ", ".join(f"{k} {v:.3f}" for k, v in rb.items()))
    # --- _ids: exact indices matching the sidecar
    em = sc.get("emitters", [])
    if "_ids" in img:
        ids = img["_ids"].astype(np.int32)
        er, pg = ids[..., 0], ids[..., 1]
        idx = [e.get("index", 0) for e in em]
        nz = [i for i in idx if i > 0]
        R.check("emitter indices unique, 1..255", len(nz) == len(set(nz)) and all(1 <= i <= 255 for i in nz), f"{len(nz)} indexed of {len(em)}")
        R.check("_ids R holds exactly the sidecar's emitter indices", set(np.unique(er)) - {0} == set(nz),
                f"{len(set(np.unique(er)) - {0})} in the map")
        bad = 0
        for e in em:
            if not e.get("index"):
                continue
            u0, v0, u1, v1 = e["bbox"]
            x0, x1 = int(np.floor(u0 * W)), int(np.ceil(u1 * W)); y0, y1 = int(np.floor((1 - v1) * H)), int(np.ceil((1 - v0) * H))
            if not (er[y0:y1, x0:x1] == e["index"]).any():
                bad += 1
        R.check("each emitter's index is inside its bbox", bad == 0, f"{bad} misplaced")
        parts = sc.get("part_list", [])
        R.check("part_list length = parts", len(parts) == sc.get("parts", -1), f"{len(parts)} / {sc.get('parts')}")
        pidx = {p["index"] for p in parts}
        R.check("_ids G holds exactly the sidecar's part indices", set(np.unique(pg)) - {0} == pidx, f"{len(pidx)} distinct")
        badp = 0
        for p in parts:
            u0, v0, u1, v1 = p["bbox"]
            x0, x1 = int(np.floor(u0 * W)), int(np.ceil(u1 * W)); y0, y1 = int(np.floor((1 - v1) * H)), int(np.ceil((1 - v0) * H))
            if not (pg[y0:y1, x0:x1] == p["index"]).any():
                badp += 1
        R.check("each part's index is inside its bbox", badp == 0, f"{badp} misplaced")
        R.check("parts past 255 wrap into 1..255", all(1 <= p["index"] <= 255 for p in parts))
    # --- order masks: uniform histograms (rank-equalised)
    if "_order" in img:
        o = img["_order"].astype(np.float64) / 255
        for c, name in enumerate(["snow", "wet", "dissolve", "creep"]):
            v = np.sort(o[..., c].ravel())
            ks = np.abs(v - (np.arange(v.size) + 0.5) / v.size).max()
            R.check(f"_order {name}: uniform (KS < 0.02)", ks < 0.02, f"KS {ks:.4f}")
    # --- flowdir: unit vectors where it flows, neutral elsewhere
    if "_flowdir" in img:
        f = img["_flowdir"].astype(np.float64) / 255
        a = f[..., 3]
        d = f[..., :2] * 2 - 1
        on = a > 0.1
        ln = np.hypot(d[..., 0], d[..., 1])
        R.check("_flowdir RG unit length where A > 0.1", (np.abs(ln[on] - 1) < 0.02).all() if on.any() else True,
                f"{on.mean() * 100:.1f} % flowing, max |len-1| {np.abs(ln[on] - 1).max() if on.any() else 0:.4f}")
        off = img["_flowdir"][..., 3] == 0
        R.check("_flowdir neutral (128, 128, 0) where A = 0", (np.abs(img["_flowdir"][off][:, :2].astype(int) - 128) <= 1).all() and (img["_flowdir"][off][:, 2] == 0).all())
    # --- glow groups exclusive
    if "_glow" in img and img["_glow"].ndim == 3:
        g = img["_glow"][..., :3] > 0
        multi = (g.sum(-1) > 1).mean()
        R.check("_glow groups exclusive (one channel per pixel)", multi < 1e-3, f"{multi * 100:.3f} % in several")
        groups = sc.get("glow_groups", [])
        R.check("glow_groups name channels R/G/B", all(gr["channel"] in "RGB" and gr["kind"] in ("neutral", "warm", "cool") for gr in groups), f"{len(groups)} groups")
    # --- fuel sources sit on warm glow
    if "_fuel" in img and "_glow" in img and img["_glow"].ndim == 3:
        warm = [gr["channel"] for gr in sc.get("glow_groups", []) if gr["kind"] == "warm"]
        ch = "RGB".index(warm[0]) if warm else 1
        src = img["_fuel"][..., 1] > 0
        near = ndi.maximum_filter(img["_glow"][..., ch], size=7) > 0
        R.check("_fuel G only around warm lights", not (src & ~near).any(), f"{src.mean() * 100:.3f} % source")
    # --- importer settings
    man = stem + "_importer_manifest.json"
    if os.path.exists(man):
        m = json.load(open(man))
        b = os.path.basename(stem)
        for suf in present:
            e = m.get(b + suf + ".png")
            if not e:
                continue
            if suf in ("_normal", "_solid_normal", "_fluid_normal"):
                R.check(f"{suf} imported as a normal map", e["normal_map"])
            elif suf == "_ids":
                R.check("_ids: linear, uncompressed, Point, no mipmaps", not e["srgb"] and e["uncompressed"] and e["point_no_mips"])
            else:
                R.check(f"{suf}: linear (sRGB off)", not e["srgb"])
    for suf, p in present.items():
        ms = meta_settings(p)
        if ms is None:
            continue
        if suf == "_ids":
            R.check("_ids .meta: Point, no mips, uncompressed", ms["filter"] == "0" and not ms["mips"] and ms["compression"] == "0")
        elif suf not in ("_normal", "_solid_normal", "_fluid_normal"):
            R.check(f"{suf} .meta: sRGB off", not ms["srgb"])
    return R.show()


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    ok = True
    for folder in sys.argv[1:]:
        for side in sorted(glob.glob(os.path.join(folder, "*_maps.json"))):
            ok &= check_one(side)
    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
