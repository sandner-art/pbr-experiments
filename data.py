"""
Shard format and loaders.

A shard is a directory of memory-mapped .npy files, so tens of thousands of 512 px samples train without
being loaded into RAM:

  render.npy    uint8  (n, R, R, 3)   lit image, sRGB (the network input)
  albedo.npy    uint8  (n, R, R, 3)   diffuse colour, sRGB
  normal.npy    uint8  (n, R, R, 2)   tangent-space normal x, y (OpenGL), stored as (v + 1) * 127.5
  emissive.npy  uint8  (n, R, R)      emission mask 0..1
  decal.npy     uint8  (n, R, R)      height-independent paint mask (for the paint-edge metric); zeros if unknown
  height.npy    float16 (n, R, R)     optional, pixel units, zero mean
  meta.json     {"source", "res", "n", "options", "items": [{"seed", "kind", "el", "az", ...}, ...]}

Property shards (data_gen.py --props) add ground truth for the extra maps:

  shadow.npy  uint8 (n,R,R)    key-light cast shadow, 1 = lit        ao.npy     uint8   ambient occlusion
  rough.npy   uint8            roughness                              metal.npy  uint8   metalness
  part.npy    uint16           part / instance ids (0 = base)         emit.npy   uint16  emitter instance ids
  flow.npy    uint8 (n,R,R,3)  m*cos2θ, m*sin2θ (as (v+1)/2), m = 1 where an orientation is defined
  radius.npy  uint8            tube radius * 16 (px), 0 where no tube is on top
  and meta items carry the key light "az", "el" (degrees).

Hand-labelled pictures (art_labels.py) add lmask.npy (uint8: bit 1 = metal labelled here, bit 2 = roughness labelled
here, bit 4 = glow labelled here) and list "base_unknown": ["normal", "albedo"] in their meta items (no normal or albedo targets).

The older single-file data/train.npz from the CPU bench is read as well (normal stored as float16 xy).
"""
import glob, json, os
import numpy as np

ARRAYS = ("render", "albedo", "normal", "emissive", "decal")
PROPS = ("shadow", "ao", "rough", "metal", "part", "emit", "flow", "radius")
# optional per-pixel label mask (hand-labelled pictures, art_labels.py): bit 1 = metal known, bit 2 = roughness known,
# bit 4 = glow known; without it every pixel of a known property is known
OPTIONAL = ("height", "lmask", "render_clean", "ink") + PROPS      # render_clean / ink: paint_fx.py test sets
LMASK_ALL = 7
# the loss terms of the property heads, in train.py's order; a sample's meta item may list the ones whose ground
# truth it has ("known", e.g. real PBR materials have no part ids or flow); without the list every term is known
PROP_NAMES = ("shadow", "ao", "rough", "metal", "flow", "thick", "edges", "curv", "light")


def part_edges_gt(part):
    """2-pixel-wide boundaries between different part ids."""
    p = np.asarray(part, np.int32)
    e = np.zeros(p.shape, bool)
    dh, dv = p[:, :-1] != p[:, 1:], p[:-1] != p[1:]
    e[:, :-1] |= dh; e[:, 1:] |= dh; e[:-1] |= dv; e[1:] |= dv
    return e.astype(np.uint8)


def curvature_gt(height, sigma=1.5, gain=4.0):
    """tanh(gain * Laplacian of Gaussian) of the true height: + creases (cavity), - edges (convex)."""
    from scipy import ndimage as ndi
    return np.tanh(gain * ndi.gaussian_laplace(np.asarray(height, np.float32), sigma)).astype(np.float16)


def encode_props(shadow, ao, rough, metal, gt):
    """Ground truth of one sample (synth.sample()["gt"] plus passes) -> dict of stored arrays."""
    th, m = gt["theta"], gt["flow"].astype(np.float32)
    flow = np.stack([np.cos(2 * th) * m, np.sin(2 * th) * m], -1) * 0.5 + 0.5
    return dict(shadow=q8(shadow), ao=q8(ao), rough=q8(rough), metal=q8(metal),
                part=np.clip(gt["part"], 0, 65535).astype(np.uint16), emit=np.clip(gt["emit"], 0, 65535).astype(np.uint16),
                flow=np.concatenate([q8(flow), q8(m)[..., None]], -1),
                radius=np.clip(gt["radius"] * 16 + 0.5, 0, 255).astype(np.uint8))


def decode_props(r):
    """Stored arrays -> floats: shadow, ao, rough, metal (0..1), part, emit (int), flow_c, flow_s, flow_m, radius (px)."""
    out = {}
    for k in ("shadow", "ao", "rough", "metal"):
        if k in r:
            out[k] = r[k].astype(np.float32) / 255
    for k in ("part", "emit"):
        if k in r:
            out[k] = r[k].astype(np.int32)
    if "flow" in r:
        f = r["flow"].astype(np.float32) / 255
        out["flow_c"], out["flow_s"], out["flow_m"] = f[..., 0] * 2 - 1, f[..., 1] * 2 - 1, f[..., 2]
    if "radius" in r:
        out["radius"] = r["radius"].astype(np.float32) / 16
    return out


def q8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def enc_normal(n):
    return (np.clip(n[..., :2], -1, 1) * 127.5 + 127.5 + 0.5).clip(0, 255).astype(np.uint8)


def dec_normal(v):
    if v.dtype == np.uint8:
        xy = v.astype(np.float32) / 127.5 - 1.0
    else:
        xy = v.astype(np.float32)
    nz = np.sqrt(np.clip(1 - (xy ** 2).sum(-1, keepdims=True), 0, 1))
    n = np.concatenate([xy, nz], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


class ShardWriter:
    """Collects samples and writes them as one shard directory."""

    def __init__(self, path, res, source, options=None, keep_height=False):
        self.path, self.res, self.source, self.options = path, res, source, options or {}
        self.keep_height = keep_height
        self.buf = {k: [] for k in ARRAYS + (("height",) if keep_height else ())}
        self.items = []

    def add(self, render, albedo, normal, emissive, decal=None, height=None, extras=None, **meta):
        R = self.res
        assert render.shape[:2] == (R, R), render.shape
        self.buf["render"].append(q8(render))
        self.buf["albedo"].append(q8(albedo))
        self.buf["normal"].append(enc_normal(normal))
        self.buf["emissive"].append(q8(emissive))
        self.buf["decal"].append(q8(decal) if decal is not None else np.zeros((R, R), np.uint8))
        if self.keep_height:
            self.buf["height"].append((height if height is not None else np.zeros((R, R))).astype(np.float16))
        for k, v in (extras or {}).items():
            self.buf.setdefault(k, []).append(v)
        self.items.append({k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in meta.items()})

    def close(self):
        os.makedirs(self.path, exist_ok=True)
        for k, v in self.buf.items():
            np.save(os.path.join(self.path, k + ".npy"), np.stack(v))
        json.dump(dict(source=self.source, res=self.res, n=len(self.items), options=self.options, items=self.items),
                  open(os.path.join(self.path, "meta.json"), "w"), indent=0)
        return len(self.items)


class Shards:
    """Random access over one or more shard directories (glob patterns allowed) or legacy .npz files.
    A pattern may end in @N to take only the first N samples it matches, e.g. "data/main/shard_*@8000"."""

    def __init__(self, patterns, limit=None):
        if isinstance(patterns, str):
            patterns = [patterns]
        groups = []
        for p in patterns:
            cap = None
            if "@" in os.path.basename(p):
                p, c = p.rsplit("@", 1)
                cap = int(c)
            hits = sorted(glob.glob(p))
            if not hits:
                raise FileNotFoundError(f"no shards match {p}")
            groups.append((hits, cap))
        self.parts, self.index, self.meta, self.paths = [], [], [], []
        for hits, cap in groups:
            taken = 0
            for p in hits:
                if cap is not None and taken >= cap:
                    break
                taken += self._add(p, None if cap is None else cap - taken)
        if limit:
            self.index = self.index[:limit]
        self.res = self.parts[0]["render"].shape[1]

    def _add(self, p, cap):
        if p.endswith(".npz"):
            d = np.load(p)
            arr = {k: d[k] for k in ("render", "albedo", "normal", "emissive") if k in d}
            arr["decal"] = d["decal"] if "decal" in d else np.zeros(arr["render"].shape[:3], np.uint8)
            items = [{"kind": "scifi" if s else "organic"} for s in d["scifi"]] if "scifi" in d else [{}] * len(arr["render"])
            meta = dict(source="legacy-npz", res=arr["render"].shape[1])
        else:
            arr = {k: np.load(os.path.join(p, k + ".npy"), mmap_mode="r") for k in ARRAYS}
            for k in OPTIONAL:
                if os.path.exists(os.path.join(p, k + ".npy")):
                    arr[k] = np.load(os.path.join(p, k + ".npy"), mmap_mode="r")
            meta = json.load(open(os.path.join(p, "meta.json")))
            items = meta["items"]
        k = len(self.parts)
        self.parts.append(arr)
        self.paths.append(p)
        self.meta.append(meta)
        n = len(arr["render"]) if cap is None else min(cap, len(arr["render"]))
        self.index += [(k, i, items[i]) for i in range(n)]
        return n

    def __len__(self):
        return len(self.index)

    # DataLoader workers on Windows (and macOS) are spawned, not forked: the dataset is pickled into each worker.
    # A memory-mapped array would be pickled with all its data, so pass the paths and map them again there.
    def __getstate__(self):
        st = dict(self.__dict__)
        st["parts"] = None
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        self.parts = [self._open(p) for p in self.paths]

    @staticmethod
    def _open(p):
        if p.endswith(".npz"):
            d = np.load(p)
            arr = {k: d[k] for k in ("render", "albedo", "normal", "emissive") if k in d}
            arr["decal"] = d["decal"] if "decal" in d else np.zeros(arr["render"].shape[:3], np.uint8)
            return arr
        arr = {k: np.load(os.path.join(p, k + ".npy"), mmap_mode="r") for k in ARRAYS}
        for k in OPTIONAL:
            if os.path.exists(os.path.join(p, k + ".npy")):
                arr[k] = np.load(os.path.join(p, k + ".npy"), mmap_mode="r")
        return arr

    def raw(self, j, extra=False):
        """uint8 / float arrays of sample j (no decoding), for the training loader."""
        k, i, item = self.index[j]
        a = self.parts[k]
        names = ARRAYS + (OPTIONAL if extra else ())
        return {n: np.asarray(a[n][i]) for n in names if n in a}, item

    def has_props(self):
        return all(all(k in a for k in PROPS) for a in self.parts)

    def sample(self, j):
        """Decoded float sample: render, albedo (H,W,3 sRGB), normal (H,W,3 unit), emissive, decal (H,W)."""
        r, item = self.raw(j, extra=True)
        out = dict(render=r["render"].astype(np.float32) / 255, albedo=r["albedo"].astype(np.float32) / 255,
                   normal=dec_normal(r["normal"]), emissive=r["emissive"].astype(np.float32) / 255,
                   decal=r["decal"].astype(np.float32) / 255, meta=item)
        if "height" in r:
            out["height"] = r["height"].astype(np.float32)
        out.update(decode_props(r))
        if "lmask" in r:
            out["lmask"] = np.asarray(r["lmask"])
        if "render_clean" in r:                         # paint_fx.py --keep-clean: the picture without the effects
            out["render_clean"] = r["render_clean"].astype(np.float32) / 255
            out["ink"] = r["ink"].astype(np.float32) / 255
        if r["emissive"].dtype != np.uint8:
            out["emissive"] = r["emissive"].astype(np.float32)
        return out


try:
    import torch
    from torch.utils.data import Dataset

    class TorchShards(Dataset):
        """Returns uint8 tensors; decoding, augmentation and preprocessing happen on the GPU (train.py)."""

        def __init__(self, patterns, limit=None, props=False, paint=None):
            self.s = Shards(patterns, limit)
            self.props = props
            self.paint = paint if paint and any(v > 0 for v in paint.values()) else None   # paint_fx.py, on the fly
            self._calls = 0
            if props and not self.s.has_props():
                raise SystemExit("--props training needs property shards (data_gen.py --props, pbr_materials.py)")

        def sample_weights(self, patterns, weights):
            """Per-sample weights so that each pattern's samples are drawn with its share of the weights."""
            if isinstance(patterns, str):
                patterns = [patterns]
            sizes, w = [], np.zeros(len(self.s), np.float64)
            start = 0
            for p in patterns:
                n = len(Shards([p]))
                sizes.append((start, n)); start += n
            for (s0, n), wt in zip(sizes, weights):
                w[s0:s0 + n] = wt / max(n, 1)
            return w

        def __len__(self):
            return len(self.s)

        def __getitem__(self, j):
            r, item = self.s.raw(j, extra=self.props)
            if self.paint and self.props and "base_unknown" not in item:     # not on hand-labelled pictures
                import paint_fx
                self._calls += 1
                rng = np.random.default_rng([torch.initial_seed() % 2 ** 32, j, self._calls])
                r, item = paint_fx.paint_raw(r, item, rng, glow=self.paint.get("glow", 0), lines=self.paint.get("lines", 0))
            n = r["normal"]
            if n.dtype != np.uint8:                              # legacy float16 xy
                n = enc_normal(n.astype(np.float32))
            e = r["emissive"]
            if e.dtype != np.uint8:
                e = q8(e.astype(np.float32))
            # np.array copies out of the read-only memory map
            base = (torch.from_numpy(np.array(r["render"])), torch.from_numpy(np.array(r["albedo"])),
                    torch.from_numpy(np.array(n)), torch.from_numpy(np.array(e)))
            if not self.props:
                return base
            # property targets: shadow, ao, rough, metal (uint8), flow (uint8 x3), radius (uint8), part edges (uint8),
            # curvature (float16, tanh(4 * LoG(height, 1.5))), light direction (3 floats, OpenGL tangent space).
            # Edges and curvature do not change under rot90 / mirror, so they are computed here on the CPU.
            az, el = np.radians(item.get("az", 0.0)), np.radians(item.get("el", 45.0))
            light = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], np.float32)
            extra = tuple(torch.from_numpy(np.array(r[k])) for k in ("shadow", "ao", "rough", "metal", "flow", "radius"))
            kn = item.get("known")
            # the nine property terms, then the emissive head (a material without an emission map in its "known"
            # list says nothing about glow: most real materials have none, and a lamp's atlas may glow everywhere),
            # then normal and albedo (hand-labelled pictures have neither)
            bu = item.get("base_unknown", ())
            known = np.array([1.0 if (kn is None or k in kn) else 0.0 for k in PROP_NAMES + ("emissive",)] +
                             [0.0 if k in bu else 1.0 for k in ("normal", "albedo")], np.float32)
            lm = np.array(r["lmask"]) if "lmask" in r else np.full(r["render"].shape[:2], LMASK_ALL, np.uint8)
            return base + extra + (torch.from_numpy(part_edges_gt(r["part"])), torch.from_numpy(curvature_gt(r["height"])),
                                   torch.from_numpy(light), torch.from_numpy(lm), torch.from_numpy(known))
except ImportError:      # numpy-only use (data generation, evaluation of classical methods)
    pass
