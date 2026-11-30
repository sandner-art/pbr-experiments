"""
Blender (Cycles) version of the synthetic pass generator.

Takes a height map + albedo (+ optional roughness/metal/emission) as real
displaced geometry, renders it top-down with an orthographic camera and writes
the passes a de-lighting / normal network needs:

  render_lit.png        Combined, sun with cast shadows + fill + world ambient
  render_noshadow.png   same lights, cast shadows switched off
  albedo.png            Diffuse Color pass
  normal.png            Normal pass (world == tangent space here, OpenGL, green up)
  ao.png                Ambient Occlusion pass
  shading.png           Diffuse Direct + Indirect (light only, no albedo)
  shadow.png            key-light shadow = diffuse direct(lit) / diffuse direct(no shadow)
  emission.png          Emission pass

Run either with the Blender app:
  blender -b -P blender_passes.py -- --height h.png --albedo a.png --out outdir --seed 3
or with the pip `bpy` module:
  python blender_passes.py --height h.png --albedo a.png --out outdir --seed 3
"""
import sys, os, math, argparse, random
import numpy as np
import bpy


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", required=True, help="16-bit or 8-bit grey PNG, or .npy in pixel units")
    ap.add_argument("--albedo", required=True)
    ap.add_argument("--emission", default=None)
    ap.add_argument("--emission_strength", type=float, default=4.0)
    ap.add_argument("--roughness_map", default=None, help="grey PNG (non-colour), overrides --roughness")
    ap.add_argument("--metallic_map", default=None, help="grey PNG (non-colour), overrides --metallic")
    ap.add_argument("--white", action="store_true", help="grey key, fill and world light (colour-cue ablation)")
    ap.add_argument("--device", default="CPU", choices=["CPU", "GPU"], help="GPU tries OPTIX, CUDA, HIP, METAL, ONEAPI")
    ap.add_argument("--ao_distance_px", type=float, default=0.0, help="AO pass ray length in pixels (0 = Blender default)")
    ap.add_argument("--roughness", type=float, default=0.55)
    ap.add_argument("--metallic", type=float, default=0.0)
    ap.add_argument("--height_px", type=float, default=12.0, help="height range in pixels if PNG")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def load_height(path, res, height_px):
    if path.endswith(".npy"):
        h = np.load(path).astype(np.float32)
    else:
        img = bpy.data.images.load(path)
        w, hgt = img.size
        px = np.empty(w * hgt * img.channels, np.float32)
        img.pixels.foreach_get(px)
        h = px.reshape(hgt, w, img.channels)[::-1, :, 0] * height_px   # Blender stores bottom row first
        bpy.data.images.remove(img)
    if h.shape[0] != res:
        ys = np.linspace(0, h.shape[0] - 1, res).astype(int)
        xs = np.linspace(0, h.shape[1] - 1, res).astype(int)
        h = h[np.ix_(ys, xs)]
    return h - h.mean()


def build_scene(a, rng):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    N = a.res
    size = 2.0
    px = size / N

    # --- displaced grid: one vertex per pixel centre --------------------------------
    h = load_height(a.height, N, a.height_px)
    ys, xs = np.mgrid[0:N, 0:N].astype(np.float32)
    X = (xs + 0.5) * px - size / 2
    Y = size / 2 - (ys + 0.5) * px                     # image row 0 = top = +Y
    Z = h * px
    verts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    idx = np.arange(N * N).reshape(N, N)
    faces = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new("surf")
    me.from_pydata(verts.tolist(), [], faces.tolist())
    uv = me.uv_layers.new(name="UVMap")
    loop_v = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", loop_v)
    u = (loop_v % N + 0.5) / N
    v = 1 - (loop_v // N + 0.5) / N
    uv.data.foreach_set("uv", np.stack([u, v], -1).astype(np.float32).ravel())
    me.shade_smooth()
    ob = bpy.data.objects.new("surf", me)
    sc.collection.objects.link(ob)

    # --- material --------------------------------------------------------------------
    mat = bpy.data.materials.new("m")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(a.albedo)
    tex.interpolation = "Closest"
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = a.roughness
    bsdf.inputs["Metallic"].default_value = a.metallic
    for path, socket in ((a.roughness_map, "Roughness"), (a.metallic_map, "Metallic")):
        if path:
            mt = nt.nodes.new("ShaderNodeTexImage")
            mt.image = bpy.data.images.load(path)
            mt.image.colorspace_settings.name = "Non-Color"
            mt.interpolation = "Closest"
            nt.links.new(mt.outputs["Color"], bsdf.inputs[socket])
    if a.emission:
        et = nt.nodes.new("ShaderNodeTexImage")
        et.image = bpy.data.images.load(a.emission)
        et.interpolation = "Closest"
        nt.links.new(et.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = a.emission_strength
    ob.data.materials.append(mat)

    # --- camera ------------------------------------------------------------------------
    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cam.ortho_scale = size
    co = bpy.data.objects.new("cam", cam)
    co.location = (0, 0, 5)
    sc.collection.objects.link(co)
    sc.camera = co

    # --- lights: coloured key sun (shadows), complementary fill, world ambient -----------
    warm = rng.random() < 0.6
    def col(w):
        c = (1.0, rng.uniform(0.55, 0.9), rng.uniform(0.3, 0.7)) if w else (rng.uniform(0.4, 0.8), rng.uniform(0.6, 0.9), 1.0)
        if a.white:                       # same luminance, no colour
            y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
            c = (y, y, y)
        return c
    az, el = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(15, 80))
    key = bpy.data.lights.new("key", "SUN")
    key.energy = rng.uniform(2, 5)
    key.color = col(warm)
    key.angle = math.radians(rng.uniform(1, 6))
    ko = bpy.data.objects.new("key", key)
    # sun points along its local -Z; aim it so light arrives FROM (az, el)
    ko.rotation_euler = (math.pi / 2 - el, 0, az + math.pi / 2)
    sc.collection.objects.link(ko)
    fill = bpy.data.lights.new("fill", "SUN")
    fill.energy = rng.uniform(0, 1.5)
    fill.color = col(not warm)
    fill.use_shadow = False
    fo = bpy.data.objects.new("fill", fill)
    fo.rotation_euler = (math.pi / 2 - math.radians(rng.uniform(25, 70)), 0, az + math.pi + math.pi / 2 + rng.uniform(-1, 1))
    sc.collection.objects.link(fo)
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*col(rng.random() < 0.5), 1)
    bg.inputs["Strength"].default_value = rng.uniform(0.05, 0.4)
    if a.ao_distance_px > 0:
        world.light_settings.distance = a.ao_distance_px * px
    sc.world = world

    # --- render settings ---------------------------------------------------------------
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    if a.device == "GPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
                if any(d.type == kind for d in prefs.devices):
                    for d in prefs.devices:
                        d.use = d.type == kind
                    sc.cycles.device = "GPU"
                    break
            except TypeError:
                continue
        if sc.cycles.device != "GPU":
            print("no GPU device found for Cycles, rendering on the CPU")
    sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x = sc.render.resolution_y = N
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in sc.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
    vl = sc.view_layers[0]
    for p in ("use_pass_combined", "use_pass_diffuse_color", "use_pass_normal", "use_pass_ambient_occlusion",
              "use_pass_emit", "use_pass_diffuse_direct", "use_pass_diffuse_indirect"):
        setattr(vl, p, True)
    ims = sc.render.image_settings
    if hasattr(ims, "media_type"):          # Blender 5.x
        ims.media_type = "MULTI_LAYER_IMAGE"
        ims.file_format = "OPEN_EXR_MULTILAYER"
    else:                                   # Blender 3.x / 4.x
        ims.file_format = "OPEN_EXR_MULTILAYER"
    sc.render.image_settings.color_depth = "32"
    return sc, key, dict(az=az, el=el, warm=warm)


def render_exr(sc, path):
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    return path


def read_exr(path):
    """All passes from a (multi-part or single-part) multilayer EXR -> {pass name: HxWxC}."""
    import OpenEXR
    out = {}
    with OpenEXR.File(path) as f:
        parts = list(f.parts) if hasattr(f, "parts") else [f]
        for part in parts:
            chans = part.channels if not callable(part.channels) else part.channels()
            groups = {}
            for k, v in chans.items():
                pix = np.asarray(v.pixels, np.float32)
                name = k.split(".")[1] if k.count(".") >= 1 else k     # ViewLayer.<Pass>[.X]
                if pix.ndim == 2:
                    groups.setdefault(name, []).append((k.split(".")[-1], pix))
                else:
                    out[name] = pix
            for name, lst in groups.items():
                order = {c: i for i, c in enumerate("RGBAXYZ")}
                lst.sort(key=lambda t: order.get(t[0], 9))
                out[name] = np.stack([p for _, p in lst], -1)
    return out


ALIASES = {"Combined": ["Combined"], "DiffCol": ["Diffuse Color", "DiffCol"], "Normal": ["Normal"],
           "AO": ["Ambient Occlusion", "AO"], "DiffDir": ["Diffuse Direct", "DiffDir"],
           "DiffInd": ["Diffuse Indirect", "DiffInd"], "Emit": ["Emission", "Emit"]}


def get(d, name):
    for alias in ALIASES[name]:
        if alias in d:
            return d[alias][..., :3]
    raise KeyError(name + " not in " + ", ".join(d))


def tonemap(x):
    x = np.clip(x, 0, None)
    y = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)
    y = np.clip(y, 0, 1)
    return np.where(y <= 0.0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - 0.055)


def save_png(path, a):
    from PIL import Image
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)


def main():
    a = args()
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    sc, key, light = build_scene(a, rng)
    lit = read_exr(render_exr(sc, os.path.join(a.out, "lit.exr")))
    key.use_shadow = False
    ns = read_exr(render_exr(sc, os.path.join(a.out, "noshadow.exr")))

    comb = get(lit, "Combined")
    save_png(os.path.join(a.out, "render_lit.png"), tonemap(comb))
    save_png(os.path.join(a.out, "render_noshadow.png"), tonemap(get(ns, "Combined")))
    alb = get(lit, "DiffCol")
    save_png(os.path.join(a.out, "albedo.png"), np.where(alb <= 0.0031308, alb * 12.92, 1.055 * np.clip(alb, 0, 1) ** (1 / 2.4) - 0.055))
    n = get(lit, "Normal")
    save_png(os.path.join(a.out, "normal.png"), n * 0.5 + 0.5)
    save_png(os.path.join(a.out, "ao.png"), get(lit, "AO"))
    dd, di = get(lit, "DiffDir"), get(lit, "DiffInd")
    shading = dd + di
    save_png(os.path.join(a.out, "shading.png"), tonemap(shading / (np.percentile(shading, 99) + 1e-6) * 0.6))
    dd_ns = get(ns, "DiffDir")
    shadow = np.clip(dd.mean(-1) / (dd_ns.mean(-1) + 1e-4), 0, 1)
    save_png(os.path.join(a.out, "shadow.png"), shadow)
    save_png(os.path.join(a.out, "emission.png"), tonemap(get(lit, "Emit")))
    np.savez_compressed(os.path.join(a.out, "passes.npz"), combined=comb, combined_noshadow=get(ns, "Combined"),
                        albedo=alb, normal=n, shading=shading, shadow=shadow, ao=get(lit, "AO"),
                        emission=get(lit, "Emit"), az=light["az"], el=light["el"])
    print("light", light)


if __name__ == "__main__":
    main()
