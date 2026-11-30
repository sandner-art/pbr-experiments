"""
Blender (Cycles) scenes for the stylized material data: random kitbashed hard-surface objects (a core shape with
pipes, rings, boxes and bolts, bevelled), each part with its own material, lit by a coloured key, a rim and a
painted-sky world, seen from a random angle through a perspective or orthographic camera. Every scene is written as a
multilayer EXR with the light passes (diffuse / glossy, direct / indirect, colour), normal, depth, AO, emission,
object index and three exact label passes (AOVs): metal, roughness, base colour. scenes_to_shards.py turns each EXR
into several painted-style pictures with those labels.

Materials: ambientCG folders (--mats: basecolor, roughness, metallic, normalgl; UV-mapped), bare metals (steel,
aluminium, gold, copper, chrome), painted metal with bare metal worn through on the edges (the paint is not metal,
the worn edges are: the physical convention), glossy and matte non-metals (plastic, ceramic, rubber), small
emissive parts, and any Blender material library (--library: .blend files, e.g. procedural wear-and-tear sets).
Shapes: the kitbash generator, or imported models (--models: .glb / .gltf / .fbx / .obj) with their own materials
or re-textured from the palette (--retexture).

Labels come from two extra renders per scene in which every surface shader is swapped for an emission of its own
label values (metal and roughness in one, base colour in the other), so any node setup works: a library's layered
materials blend their labels exactly as they blend their shaders. Principled BSDF and Metallic BSDF give their
inputs; Glossy BSDF counts as metal; diffuse, glass, sheen, subsurface and the rest as not metal.

  blender -b -P blender_scenes.py -- --out data/scenes --n 500 --mats data/local/full/mats/train --device GPU
  python blender_scenes.py --out data/scenes --n 20 --mats ...          (with the pip bpy module)

Runs with Blender 4.2 or later (tested with bpy 5.2). Already written scenes are skipped, so an interrupted run
continues where it stopped.
"""
import sys, os, math, json, random, glob, time
import bpy
from mathutils import Vector, Matrix


def args():
    import argparse
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--device", default="GPU", choices=["CPU", "GPU"])
    ap.add_argument("--mats", default=None, help="folder of ambientCG material folders (the train side only)")
    ap.add_argument("--max-mats", type=int, default=60, help="materials loaded per Blender run (memory)")
    ap.add_argument("--library", default=None, help="a folder of .blend files whose materials join the palette")
    ap.add_argument("--library-share", type=float, default=0.4, help="share of the palette taken from --library")
    ap.add_argument("--models", default=None, help="a folder of .glb / .gltf / .fbx / .obj models to use as shapes")
    ap.add_argument("--model-share", type=float, default=0.5, help="share of the scenes built from --models instead of kitbash")
    ap.add_argument("--retexture", type=float, default=0.5, help="share of the imported models whose materials are replaced from the palette")
    ap.add_argument("--label-samples", type=int, default=8)
    return ap.parse_args(argv)


# ------------------------------------------------------------------ helpers
def inp(node, *names):
    for n in names:
        if n in node.inputs:
            return node.inputs[n]
    return None


def set_in(node, names, value):
    s = inp(node, *([names] if isinstance(names, str) else names))
    if s is not None:
        s.default_value = value


def hsv(h, s, v):
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, max(0, min(1, s)), max(0, min(1, v)))
    return (r, g, b, 1.0)


def srgb_to_lin(c):
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c[:3]) + (1.0,)


def find_maps(folder):
    maps = {}
    for f in os.listdir(folder):
        low = f.lower()
        for key, tags in (("base", ("basecolor", "_color", "albedo", "diffuse")), ("rough", ("roughness",)),
                          ("metal", ("metallic", "metalness")), ("normal", ("normalgl", "normal_gl"))):
            if key not in maps and any(t in low for t in tags) and low.endswith((".png", ".jpg", ".jpeg")):
                maps[key] = os.path.join(folder, f)
    return maps if "base" in maps else None


# ------------------------------------------------------------------ one-time setup
def setup(a):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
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
        print("Cycles device:", sc.cycles.device, flush=True)
    sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.render.resolution_x = sc.render.resolution_y = a.res
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = True
    try:
        sc.view_settings.view_transform = "Standard"      # the EXR is scene-linear either way; this only affects previews
    except TypeError:
        pass
    vl = sc.view_layers[0]
    for p in ("use_pass_combined", "use_pass_z", "use_pass_normal", "use_pass_object_index", "use_pass_ambient_occlusion",
              "use_pass_emit", "use_pass_diffuse_direct", "use_pass_diffuse_indirect", "use_pass_diffuse_color",
              "use_pass_glossy_direct", "use_pass_glossy_indirect", "use_pass_glossy_color"):
        if hasattr(vl, p):
            setattr(vl, p, True)
    for name, kind in (("metal", "VALUE"), ("rough", "VALUE"), ("base", "COLOR")):
        aov = vl.aovs.add()
        aov.name, aov.type = name, kind
    ims = sc.render.image_settings
    if hasattr(ims, "media_type"):          # Blender 5.x
        ims.media_type = "MULTI_LAYER_IMAGE"
    ims.file_format = "OPEN_EXR_MULTILAYER"
    ims.color_depth = "16"
    ims.exr_codec = "ZIP"
    world = bpy.data.worlds.new("w")
    sc.world = world
    return sc


def clear_scene(sc):
    for ob in list(bpy.data.objects):                     # every scene is built from nothing (imports may add collections)
        bpy.data.objects.remove(ob, do_unlink=True)
    for coll in list(bpy.data.collections):
        if coll.users == 0 or not coll.objects:
            bpy.data.collections.remove(coll)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras, bpy.data.images, bpy.data.node_groups):
        for x in list(coll):
            if x.users == 0:
                coll.remove(x)


# ------------------------------------------------------------------ materials
def aov(nt, name, socket_or_value, kind="VALUE"):
    n = nt.nodes.new("ShaderNodeOutputAOV")
    if hasattr(n, "aov_name"):
        n.aov_name = name
    else:
        n.name = name
    target = n.inputs["Value"] if kind == "VALUE" else n.inputs["Color"]
    if isinstance(socket_or_value, (int, float, tuple)):
        target.default_value = socket_or_value
    else:
        nt.links.new(socket_or_value, target)


def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    return m, nt, bsdf


def mat_acg(maps, rng, images):
    m, nt, bsdf = new_mat("acg")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    s = rng.uniform(0.6, 3.0)
    mp.inputs["Scale"].default_value = (s, s, s)
    mp.inputs["Rotation"].default_value = (0, 0, rng.uniform(0, 6.28))
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    def tex(path, noncolor):
        t = nt.nodes.new("ShaderNodeTexImage")
        if path not in images:
            images[path] = bpy.data.images.load(path, check_existing=True)
            images[path].use_fake_user = True                    # kept between scenes
            if noncolor:
                images[path].colorspace_settings.name = "Non-Color"
        t.image = images[path]
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        return t
    b = tex(maps["base"], False)
    nt.links.new(b.outputs["Color"], inp(bsdf, "Base Color"))
    aov(nt, "base", b.outputs["Color"], "COLOR")
    if "rough" in maps:
        r = tex(maps["rough"], True)
        nt.links.new(r.outputs["Color"], inp(bsdf, "Roughness"))
        aov(nt, "rough", r.outputs["Color"])
    else:
        v = rng.uniform(0.4, 0.9); set_in(bsdf, "Roughness", v); aov(nt, "rough", v)
    if "metal" in maps:
        me = tex(maps["metal"], True)
        nt.links.new(me.outputs["Color"], inp(bsdf, "Metallic"))
        aov(nt, "metal", me.outputs["Color"])
    else:
        set_in(bsdf, "Metallic", 0.0); aov(nt, "metal", 0.0)
    if "normal" in maps:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = rng.uniform(0.5, 1.2)
        nt.links.new(tex(maps["normal"], True).outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], inp(bsdf, "Normal"))
    return m, "acg:" + os.path.basename(os.path.dirname(maps["base"]))


METALS = {"steel": (0.56, 0.57, 0.58), "aluminium": (0.91, 0.92, 0.92), "gold": (1.0, 0.77, 0.34), "copper": (0.95, 0.64, 0.54),
          "brass": (0.91, 0.78, 0.42), "chrome": (0.55, 0.55, 0.55), "iron": (0.53, 0.51, 0.49), "titanium": (0.54, 0.50, 0.45)}


def mat_metal(rng):
    m, nt, bsdf = new_mat("metal")
    kind = rng.choice(list(METALS))
    col = METALS[kind] + (1.0,)
    r = rng.uniform(0.03, 0.2) if kind == "chrome" else rng.uniform(0.08, 0.6)
    set_in(bsdf, "Base Color", col); set_in(bsdf, "Metallic", 1.0); set_in(bsdf, "Roughness", r)
    if rng.random() < 0.3:
        set_in(bsdf, ("Anisotropic",), rng.uniform(0.3, 0.9))
    aov(nt, "base", col, "COLOR"); aov(nt, "metal", 1.0); aov(nt, "rough", r)
    return m, "metal:" + kind


def mat_painted(rng):
    """Paint (not metal) with bare metal worn through on the convex edges (metal)."""
    m, nt, bsdf = new_mat("painted")
    paint = srgb_to_lin(hsv(rng.uniform(0, 1), rng.uniform(0.1, 0.9), rng.uniform(0.15, 0.85)))
    metal = METALS[rng.choice(["steel", "iron", "aluminium", "brass"])] + (1.0,)
    rp, rm = rng.uniform(0.25, 0.75), rng.uniform(0.15, 0.45)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    bev = nt.nodes.new("ShaderNodeBevel")
    bev.inputs["Radius"].default_value = rng.uniform(0.01, 0.05)
    dot = nt.nodes.new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"
    nt.links.new(geo.outputs["Normal"], dot.inputs[0]); nt.links.new(bev.outputs["Normal"], dot.inputs[1])
    edge = nt.nodes.new("ShaderNodeMapRange")
    edge.inputs["From Min"].default_value = rng.uniform(0.985, 0.998)
    edge.inputs["From Max"].default_value = rng.uniform(0.85, 0.95)
    nt.links.new(dot.outputs["Value"], edge.inputs["Value"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = rng.uniform(4, 30)
    mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"
    nt.links.new(edge.outputs["Result"], mul.inputs[0]); nt.links.new(noise.outputs["Fac"], mul.inputs[1])
    thr = nt.nodes.new("ShaderNodeMapRange")
    t = rng.uniform(0.15, 0.45)
    thr.inputs["From Min"].default_value, thr.inputs["From Max"].default_value = t, t + 0.04
    nt.links.new(mul.outputs["Value"], thr.inputs["Value"])
    wear = thr.outputs["Result"]
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
    nt.links.new(wear, mix.inputs["Factor"])
    cA, cB = [x for x in mix.inputs if x.type == "RGBA"][:2]                     # the colour A / B sockets
    cA.default_value, cB.default_value = paint, metal
    res = next(x for x in mix.outputs if x.type == "RGBA")
    nt.links.new(res, inp(bsdf, "Base Color"))
    nt.links.new(wear, inp(bsdf, "Metallic"))
    rmix = nt.nodes.new("ShaderNodeMapRange")
    rmix.inputs["To Min"].default_value, rmix.inputs["To Max"].default_value = rp, rm
    nt.links.new(wear, rmix.inputs["Value"])
    nt.links.new(rmix.outputs["Result"], inp(bsdf, "Roughness"))
    aov(nt, "base", res, "COLOR"); aov(nt, "metal", wear); aov(nt, "rough", rmix.outputs["Result"])
    return m, "painted_metal"


def mat_dielectric(rng):
    m, nt, bsdf = new_mat("dielectric")
    kind = rng.choice(["glossy_plastic", "matte_plastic", "rubber", "ceramic", "lacquer"])
    col = srgb_to_lin(hsv(rng.uniform(0, 1), rng.uniform(0, 0.9), rng.uniform(0.05, 0.9)))
    r = {"glossy_plastic": rng.uniform(0.05, 0.25), "matte_plastic": rng.uniform(0.4, 0.7), "rubber": rng.uniform(0.7, 0.95),
         "ceramic": rng.uniform(0.1, 0.3), "lacquer": rng.uniform(0.02, 0.12)}[kind]
    set_in(bsdf, "Base Color", col); set_in(bsdf, "Metallic", 0.0); set_in(bsdf, "Roughness", r)
    if kind == "lacquer":
        set_in(bsdf, ("Coat Weight", "Clearcoat"), 1.0)
    aov(nt, "base", col, "COLOR"); aov(nt, "metal", 0.0); aov(nt, "rough", r)
    return m, "dielectric:" + kind


def mat_emissive(rng):
    m, nt, bsdf = new_mat("emissive")
    col = hsv(rng.uniform(0, 1), rng.uniform(0.3, 1.0), 1.0)
    set_in(bsdf, "Base Color", (0.05, 0.05, 0.05, 1)); set_in(bsdf, "Roughness", 0.4)
    set_in(bsdf, ("Emission Color", "Emission"), col)
    set_in(bsdf, "Emission Strength", rng.uniform(3, 15))
    aov(nt, "base", (0.05, 0.05, 0.05, 1.0), "COLOR"); aov(nt, "metal", 0.0); aov(nt, "rough", 0.4)
    return m, "emissive"


# ------------------------------------------------------------------ geometry
def add_prim(kind, loc, rot, scale):
    ops = bpy.ops.mesh
    if kind == "box":
        ops.primitive_cube_add(size=1, location=loc, rotation=rot)
    elif kind == "cyl":
        ops.primitive_cylinder_add(vertices=32, radius=0.5, depth=1, location=loc, rotation=rot)
    elif kind == "sphere":
        ops.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.5, location=loc, rotation=rot)
    elif kind == "torus":
        ops.primitive_torus_add(major_radius=0.5, minor_radius=0.12, major_segments=40, minor_segments=12, location=loc, rotation=rot)
    ob = bpy.context.active_object
    ob.scale = scale
    me = ob.data
    if kind in ("cyl", "sphere", "torus"):
        me.shade_smooth()
        if hasattr(me, "set_sharp_from_angle"):
            me.set_sharp_from_angle(angle=math.radians(40))
        elif hasattr(me, "use_auto_smooth"):
            me.use_auto_smooth = True
    if kind in ("box", "cyl"):
        bev = ob.modifiers.new("bevel", "BEVEL")
        bev.width = 0.03 * min(scale)
        bev.segments = 3
        bev.limit_method = "ANGLE"
    return ob


def kitbash(rng):
    """A core shape with greebles on its faces; returns the objects (pass_index = part id from 1)."""
    parts = []
    core_kind = rng.choice(["box", "box", "cyl", "sphere"])
    cs = (rng.uniform(0.8, 2.0), rng.uniform(0.8, 2.0), rng.uniform(0.6, 1.6))
    if core_kind == "sphere":
        cs = (cs[0],) * 3
    parts.append(add_prim(core_kind, (0, 0, 0), (0, 0, 0), cs))
    for _ in range(rng.randint(4, 18)):
        kind = rng.choice(["box", "box", "cyl", "cyl", "torus", "sphere"])
        axis = rng.randint(0, 2)
        sign = rng.choice([-1, 1])
        p = [rng.uniform(-0.45, 0.45) * cs[k] for k in range(3)]
        p[axis] = sign * cs[axis] * 0.5
        s = rng.uniform(0.08, 0.45)
        if kind == "cyl" and rng.random() < 0.5:                      # pipes along the surface
            sc_ = (s * 0.4, s * 0.4, rng.uniform(0.5, 1.6))
            rot = [0, 0, 0]; rot[(axis + 1) % 3 if axis != 2 else 0] = math.pi / 2
        else:
            sc_ = (s * rng.uniform(0.5, 2.0), s * rng.uniform(0.5, 2.0), s * rng.uniform(0.3, 1.2))
            rot = [0, 0, 0]
            if axis == 0: rot[1] = math.pi / 2
            if axis == 1: rot[0] = math.pi / 2
        p[axis] += sign * sc_[2] * 0.35
        parts.append(add_prim(kind, tuple(p), tuple(rot), sc_))
    return parts


# ------------------------------------------------------------------ lights, world, camera
def temp_colour(rng, warm):
    return hsv(rng.uniform(0.03, 0.12), rng.uniform(0.15, 0.7), 1.0) if warm else hsv(rng.uniform(0.52, 0.66), rng.uniform(0.1, 0.6), 1.0)


def lights_and_world(sc, rng, centre, radius):
    warm = rng.random() < 0.6
    az, el = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(15, 75))
    to_light = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    key_col = temp_colour(rng, warm)
    if rng.random() < 0.5:
        L = bpy.data.lights.new("key", "SUN"); L.energy = rng.uniform(2.5, 6); L.angle = math.radians(rng.uniform(1, 10))
        ko = bpy.data.objects.new("key", L)
        ko.rotation_euler = to_light.to_track_quat("Z", "Y").to_euler()
    else:
        L = bpy.data.lights.new("key", "AREA"); L.size = radius * rng.uniform(0.5, 2.0)
        L.energy = rng.uniform(300, 1500) * radius * radius
        ko = bpy.data.objects.new("key", L)
        ko.location = centre + to_light * radius * 4
        ko.rotation_euler = (-to_light).to_track_quat("-Z", "Y").to_euler()
    L.color = key_col[:3]
    sc.collection.objects.link(ko)
    if hasattr(ko, "visible_camera"):
        ko.visible_camera = False
    if rng.random() < 0.7:                                             # rim light from behind
        R = bpy.data.lights.new("rim", "AREA"); R.size = radius * rng.uniform(0.3, 1.5)
        R.energy = rng.uniform(100, 1200) * radius * radius
        R.color = temp_colour(rng, not warm)[:3]
        ro = bpy.data.objects.new("rim", R)
        d = Vector((-to_light.x, -to_light.y, rng.uniform(0.2, 0.9))).normalized()
        ro.location = centre + d * radius * 4
        ro.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(ro)
        if hasattr(ro, "visible_camera"):
            ro.visible_camera = False
    w = sc.world
    w.use_nodes = True
    nt = w.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    tc, sep = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp, bg, out = nt.nodes.new("ShaderNodeValToRGB"), nt.nodes.new("ShaderNodeBackground"), nt.nodes.new("ShaderNodeOutputWorld")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = -1, 1
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, srgb_to_lin(hsv(rng.uniform(0.02, 0.15), rng.uniform(0.2, 0.7), rng.uniform(0.05, 0.3)))
    els[1].position, els[1].color = 1.0, srgb_to_lin(hsv(rng.uniform(0.5, 0.68), rng.uniform(0.1, 0.6), rng.uniform(0.4, 1.0)))
    mid = els.new(0.5 + rng.uniform(-0.05, 0.05))
    mid.color = srgb_to_lin(hsv(rng.uniform(0, 1), rng.uniform(0, 0.3), rng.uniform(0.6, 1.0)))
    bg.inputs["Strength"].default_value = rng.uniform(0.2, 1.2)
    return dict(to_light=tuple(to_light), key_colour=key_col[:3], key_energy=L.energy)


def camera(sc, rng, centre, radius, res):
    cam = bpy.data.cameras.new("cam")
    ortho = rng.random() < 0.3
    az, el = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(-10, 65))
    d = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    fill = rng.uniform(0.8, 1.7)                                       # how much of the frame the object fills (>1: cropped)
    if ortho:
        cam.type = "ORTHO"
        cam.ortho_scale = 2 * radius / fill
        dist = radius * 4
        tan_half = 0.0
    else:
        cam.lens = rng.uniform(28, 100)
        cam.sensor_width = 36
        tan_half = 18 / cam.lens
        dist = radius / fill / math.sin(math.atan(tan_half))
    co = bpy.data.objects.new("cam", cam)
    co.location = centre + d * dist
    co.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    co.rotation_euler.rotate_axis("Z", rng.uniform(-0.3, 0.3))       # a little roll
    cam.clip_start, cam.clip_end = dist * 0.05, dist * 4
    sc.collection.objects.link(co)
    sc.camera = co
    bpy.context.view_layer.update()
    return co, dict(ortho=ortho, tan_half=tan_half, dist=dist)


# ------------------------------------------------------------------ material libraries (.blend)
def index_library(folder):
    """[(blend path, material name)] for every material in every .blend under folder."""
    out = []
    for root, dirs, files in os.walk(folder):
        for f in sorted(files):
            if not f.lower().endswith(".blend"):
                continue
            p = os.path.join(root, f)
            try:
                with bpy.data.libraries.load(p, link=False) as (src, dst):
                    names = [n for n in src.materials if not n.startswith((".", "__"))]
            except Exception as e:
                print(f"{p}: not read ({e})", flush=True)
                continue
            out += [(p, n) for n in names]
    return out


def library_material(entry, cache):
    """Append one library material (kept between scenes)."""
    if entry in cache and cache[entry].name in bpy.data.materials:
        return cache[entry]
    path, name = entry
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        dst.materials = [name]
    m = dst.materials[0]
    if m is None:
        return None
    m.use_fake_user = True
    cache[entry] = m
    return m


# ------------------------------------------------------------------ imported models
def import_model(path):
    """Import a model file; returns its mesh objects, scaled to about 2 units and centred."""
    before = set(bpy.data.objects)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".obj":
        (bpy.ops.wm.obj_import if hasattr(bpy.ops.wm, "obj_import") else bpy.ops.import_scene.obj)(filepath=path)
    else:
        return []
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    if not meshes:
        return []
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    size = max((hi - lo).length, 1e-6)
    root = bpy.data.objects.new("model_root", None)
    bpy.context.scene.collection.objects.link(root)
    for o in new:
        if o.parent is None:
            o.parent = root
    root.scale = (2.0 / size,) * 3
    root.location = -(lo + hi) / 2 * (2.0 / size)
    bpy.context.view_layer.update()
    return meshes


# ------------------------------------------------------------------ label renders (any material)
BSDF_METAL = {"ShaderNodeBsdfGlossy", "ShaderNodeBsdfAnisotropic", "ShaderNodeBsdfMetallic"}


def _src(sock):
    """What feeds an input: its link's output socket, or its value."""
    if sock is None:
        return None
    if sock.is_linked and sock.links:
        return sock.links[0].from_socket
    v = sock.default_value
    try:
        return tuple(v)
    except TypeError:
        return float(v)


def _feed(nt, target, src, default):
    v = default if src is None else src
    if isinstance(v, (int, float)):
        target.default_value = v if target.type == "VALUE" else (v, v, v, 1.0)
    elif isinstance(v, tuple):
        target.default_value = v if target.type != "VALUE" else sum(v[:3]) / 3
    else:
        nt.links.new(v, target)


def _swap(nt, node, mode):
    bid = node.bl_idname
    I = lambda *names: next((node.inputs[n] for n in names if n in node.inputs), None)
    if bid == "ShaderNodeBsdfPrincipled":
        metal, rough, base = _src(I("Metallic")), _src(I("Roughness")), _src(I("Base Color"))
    elif bid in BSDF_METAL:
        metal, rough, base = 1.0, _src(I("Roughness")), _src(I("Base Color", "Color"))
    elif bid == "ShaderNodeBsdfDiffuse":
        metal, rough, base = 0.0, 1.0, _src(I("Color"))
    elif bid == "ShaderNodeEmission":
        metal, rough, base = 0.0, 1.0, (0.0, 0.0, 0.0, 1.0)
    else:
        metal, rough, base = 0.0, _src(I("Roughness")), _src(I("Color", "Base Color"))
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    if mode == "mr":
        comb = nt.nodes.new("ShaderNodeCombineColor")
        _feed(nt, comb.inputs[0], metal, 0.0)
        _feed(nt, comb.inputs[1], rough, 0.5)
        comb.inputs[2].default_value = 0.0
        nt.links.new(comb.outputs[0], em.inputs["Color"])
    else:
        _feed(nt, em.inputs["Color"], base, 0.5)
    for out in node.outputs:
        for to in [l.to_socket for l in out.links]:
            nt.links.new(em.outputs[0], to)                     # replaces the BSDF's link into that socket


def _label_tree(nt, mode, groups):
    for node in list(nt.nodes):
        if node.bl_idname == "ShaderNodeGroup" and node.node_tree is not None:
            key = (node.node_tree.name, mode)
            if key not in groups:
                g = node.node_tree.copy()
                groups[key] = g
                _label_tree(g, mode, groups)
            node.node_tree = groups[key]
        elif node.bl_idname == "ShaderNodeOutputMaterial":
            for name in ("Volume",):                                 # volumes would tint the label render
                if name in node.inputs:
                    for link in list(node.inputs[name].links):
                        nt.links.remove(link)
        elif any(o.type == "SHADER" for o in node.outputs) and node.bl_idname not in (
                "ShaderNodeMixShader", "ShaderNodeAddShader", "ShaderNodeHoldout", "ShaderNodeBsdfTransparent") \
                and not node.bl_idname.startswith("ShaderNodeVolume") and node.bl_idname != "ShaderNodeOutputAOV":
            _swap(nt, node, mode)


def render_labels(sc, objects, stem, samples):
    """Two quick renders with every material's shaders swapped for emissions of its labels: <stem>_mr.exr (R metal,
    G roughness) and <stem>_base.exr (base colour). Materials and node groups are copied and restored afterwards."""
    vl = sc.view_layers[0]
    saved = {p: getattr(vl, p) for p in dir(vl) if p.startswith("use_pass_") and p != "use_pass_combined" and isinstance(getattr(vl, p), bool)}
    for p in saved:
        setattr(vl, p, False)
    aovs = [(a.name, a.type) for a in vl.aovs]
    try:
        while len(vl.aovs):
            vl.aovs.remove(vl.aovs[0])
    except (AttributeError, TypeError, RuntimeError):
        aovs = []                                                # cannot remove: they stay (harmless)
    lights = [o for o in bpy.data.objects if o.type == "LIGHT" and not o.hide_render]
    for o in lights:
        o.hide_render = True
    keep = dict(samples=sc.cycles.samples, denoise=sc.cycles.use_denoising, bounces=sc.cycles.max_bounces, path=sc.render.filepath)
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces = samples, False, 0
    slots = [(o, i, s.material) for o in objects for i, s in enumerate(o.material_slots)]
    try:
        for mode in ("mr", "base"):
            groups, copies = {}, {}
            for o, i, m in slots:
                if m is None or not m.use_nodes:
                    continue
                if m.name not in copies:
                    c = m.copy()
                    _label_tree(c.node_tree, mode, groups)
                    copies[m.name] = c
                o.material_slots[i].material = copies[m.name]
            sc.render.filepath = f"{stem}_{mode}.exr"
            bpy.ops.render.render(write_still=True)
            for o, i, m in slots:
                o.material_slots[i].material = m
            for c in copies.values():
                bpy.data.materials.remove(c)
            for g in groups.values():
                bpy.data.node_groups.remove(g)
    finally:
        for o, i, m in slots:
            o.material_slots[i].material = m
        for p, v in saved.items():
            setattr(vl, p, v)
        for name, kind in aovs:
            a = vl.aovs.add(); a.name, a.type = name, kind
        for o in lights:
            o.hide_render = False
        sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces = keep["samples"], keep["denoise"], keep["bounces"]
        sc.render.filepath = keep["path"]


# ------------------------------------------------------------------ main
def main():
    a = args()
    os.makedirs(a.out, exist_ok=True)
    sc = setup(a)
    folders = []
    if a.mats:
        for f in sorted(glob.glob(os.path.join(a.mats, "*"))):
            if os.path.isdir(f) and find_maps(f):
                folders.append(find_maps(f))
    rng0 = random.Random(a.seed0)
    rng0.shuffle(folders)
    folders = folders[:a.max_mats]
    images = {}
    lib = index_library(a.library) if a.library else []
    lib_cache = {}
    if a.library:
        print(f"library: {len(lib)} materials in {a.library}", flush=True)
    models = []
    if a.models:
        for root, dirs, files in os.walk(a.models):
            models += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith((".glb", ".gltf", ".fbx", ".obj"))]
        print(f"models: {len(models)} in {a.models}", flush=True)
    t0 = time.time()
    done = 0
    for i in range(a.n):
        seed = a.seed0 + i
        stem = os.path.join(a.out, f"scene_{seed:07d}")
        if os.path.exists(stem + ".json"):
            continue
        rng = random.Random(seed)
        clear_scene(sc)
        source, own_mats = "kitbash", False
        parts = []
        if models and rng.random() < a.model_share:
            path = rng.choice(models)
            try:
                parts = import_model(path)
            except Exception as e:
                print(f"{os.path.basename(path)}: import failed ({e})", flush=True)
                clear_scene(sc)
                parts = []
            if parts:
                source = "model:" + os.path.basename(path)
                own_mats = rng.random() >= a.retexture and any(s.material for o in parts for s in o.material_slots)
        if not parts:
            parts = kitbash(rng)
        subject = list(parts)
        if rng.random() < 0.3:                                          # a floor under it
            parts.append(add_prim("box", (0, 0, -1.3), (0, 0, 0), (8, 8, 0.2)))
        # materials: a small palette per scene, one per part
        pal = []
        for _ in range(rng.randint(2, 5)):
            r = rng.random()
            if lib and rng.random() < a.library_share:
                entry = rng.choice(lib)
                try:
                    m = library_material(entry, lib_cache)
                except Exception as e:
                    print(f"{entry[1]}: not appended ({e})", flush=True)
                    m = None
                if m is not None:
                    pal.append((m, f"library:{os.path.basename(entry[0])}:{entry[1]}"))
                    continue
            if folders and r < 0.35:
                pal.append(mat_acg(rng.choice(folders), rng, images))
            elif r < 0.55:
                pal.append(mat_metal(rng))
            elif r < 0.75:
                pal.append(mat_painted(rng))
            else:
                pal.append(mat_dielectric(rng))
        info = []
        for k, ob in enumerate(parts, 1):
            ob.pass_index = k
            if own_mats and ob in subject:                               # an imported model keeps its own materials
                info.append("own:" + ",".join(s.material.name for s in ob.material_slots if s.material))
                continue
            small = max(ob.dimensions) < 0.3 if source != "kitbash" else max(ob.scale) < 0.3
            m, name = mat_emissive(rng) if small and rng.random() < 0.08 else pal[0 if k == 1 else rng.randrange(len(pal))]
            ob.data.materials.clear()
            ob.data.materials.append(m)
            info.append(name)
        bpy.context.view_layer.update()
        pts = [ob.matrix_world @ Vector(c) for ob in subject for c in ob.bound_box]
        lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
        centre, radius = (lo + hi) / 2, max((hi - lo).length / 2, 0.5)
        light = lights_and_world(sc, rng, centre, radius)
        co, cam = camera(sc, rng, centre, radius, a.res)
        sc.render.filepath = stem + ".exr"
        bpy.ops.render.render(write_still=True)
        render_labels(sc, parts, stem, a.label_samples)
        rot = co.matrix_world.to_3x3()                                   # camera -> world
        to_light_cam = rot.transposed() @ Vector(light["to_light"])
        json.dump(dict(seed=seed, res=a.res, camera_to_world=[list(r) for r in rot], ortho=cam["ortho"], tan_half=cam["tan_half"],
                       key_dir_view=list(to_light_cam), key_colour=list(light["key_colour"]), parts=info, source=source, labels="override",
                       blender=bpy.app.version_string), open(stem + ".json", "w"), indent=0)
        done += 1
        if done % 10 == 0 or done == 1:
            print(f"{done} scenes, {(time.time() - t0) / done:.2f} s/scene", flush=True)
    print(f"{done} scenes rendered in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
