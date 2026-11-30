"""A local light moving through a perspective backdrop, three ways (a video, side by side):

  1. screen-space light + the shipped _normal      (what a 2D Lit block does today: L from the screen offset)
  2. screen-space light + _solid_normal            (the true shape in the ground frame: the ground stays flat)
  3. depth light + _solid_normal                   (the pixel's 3D position from the depth file, L = light - P turned
                                                    into the solid map's frame by the sidecar's to_ground, falloff by
                                                    3D distance: NormalVariants.DepthLight, the editor's "Point in the
                                                    scene (depth)" light)

The light circles above the fitted ground plane among the objects; panels 1 and 2 put it at the same screen point.
Make the solid normal with "Solid: shape from scene depth" = 1 so it carries the full orientation; the sidecar
(STEM_maps.json) says its frame (ground: the default; camera: then panel 2 shows why a 2D light needs the ground frame).

    python local_light_demo.py ART.png --maps STEM --depth DEPTHSTEM [--out out.mp4]

STEM: the generator's output path without the suffix (STEM_normal.png, STEM_solid_normal.png).
DEPTHSTEM: the depth file's stem (DEPTHSTEM_da3.json, DEPTHSTEM_da3_depth.f32 [, DEPTHSTEM_da3_sky.f32]), as
da3_maps.py writes it. The shader version of panel 3 is in BACKGROUND_FX_MAPS_HANDOFF.md ("Depth-lit local lights")."""
import argparse, json, math, os, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import depth_tools as DT                                   # noqa: E402
import normals_alt as NA                                   # noqa: E402
from compare_video import read_normal, label               # noqa: E402

LIGHT = np.array([1.0, 0.82, 0.55], np.float32)


def load_depth(stem, W, H):
    meta = json.load(open(stem + "_da3.json"))
    w, h = meta["width"], meta["height"]
    d = np.fromfile(stem + "_da3_depth.f32", "<f4").reshape(h, w)
    d = np.asarray(Image.fromarray(d).resize((W, H), Image.BILINEAR), np.float32)
    sky = None
    if os.path.exists(stem + "_da3_sky.f32"):
        s = np.fromfile(stem + "_da3_sky.f32", "<f4").reshape(h, w)
        sky = np.asarray(Image.fromarray(s).resize((W, H), Image.BILINEAR), np.float32)
    return d, sky, float(meta.get("fov_v") or 0.0), bool(meta.get("larger_is_farther", True))


def shade(art, n, L, atten, neutral, share):
    """The Lit block with the light's share scaled by its falloff, plus the light's own pool (additive)."""
    ndl = (n * L).sum(-1)
    relief = ndl / np.maximum(neutral, 0.2)
    s = share * atten
    c = art * (1 + (np.maximum(relief, 0) - 1) * s)[..., None]
    c = c + LIGHT * (np.clip(relief - 1, 0, 1) * 0.3 * s)[..., None]
    c = c + art * LIGHT * (0.9 * atten * np.maximum(ndl, 0))[..., None]
    return np.clip(c, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art"); ap.add_argument("--maps", required=True); ap.add_argument("--depth", required=True)
    ap.add_argument("--share", type=float, default=0.6); ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--fps", type=int, default=24); ap.add_argument("--fov", type=float, default=60.0, help="deg, when the file has none")
    ap.add_argument("--anchor", type=float, nargs=2, default=(0.5, 0.62), help="screen point (0..1) whose ground the light circles")
    ap.add_argument("--radius", type=float, default=0.3, help="circle radius / distance to its centre")
    ap.add_argument("--height", type=float, default=0.12, help="light height above the ground / distance to the centre")
    ap.add_argument("--directx", action="store_true"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    art = np.asarray(Image.open(a.art).convert("RGB"), np.float32) / 255
    H, W = art.shape[:2]
    n0 = read_normal(a.maps + "_normal.png", a.directx)
    ns = read_normal(a.maps + "_solid_normal.png", a.directx)
    d, sky, fov, lif = load_depth(a.depth, W, H)
    sc = DT.prepare(d, lif, sky, fov, a.fov)
    if not DT.fit_ground(sc):
        sys.exit("no ground plane in this depth")
    nrm, cc = sc["plane"]                                   # camera space (x right, y up, z forward), camera side +
    f = (H / 2.0) / math.tan(sc["fov_v"] / 2.0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.array([nrm[0], nrm[1], -nrm[2]], np.float32)    # the ground normal in the normal maps' frame (z to the viewer)
    R, neutral, frame = None, g, "camera"
    side = a.maps + "_maps.json"
    if os.path.exists(side):
        sj = json.load(open(side)).get("normals", {}).get("solid", {})
        frame = sj.get("frame", "camera")
        if sj.get("to_ground"):
            R, neutral = np.array(sj["to_ground"], np.float32).reshape(3, 3), None
    Dc = float(NA.depth_light_position(sc["dist"], sc["fov_v"], (nrm, cc), a.anchor[0], a.anchor[1], 0, 0, 0)[3])
    rs = 0.22 * H                                           # screen falloff distance (px)
    S = H / 2.0                                             # screen units for the 2D light's direction
    hz = 0.35                                               # 2D light height (in S)
    tmp = tempfile.mkdtemp()
    for k in range(a.frames):
        th = 2 * math.pi * k / a.frames
        Pl = NA.depth_light_position(sc["dist"], sc["fov_v"], (nrm, cc), a.anchor[0], a.anchor[1], a.height, a.radius, th)
        ul, vl = f * Pl[0] / Pl[2] + W / 2, -f * Pl[1] / Pl[2] + H / 2
        # 2D light: direction from the screen offset, falloff by screen distance
        dx, dy = (ul - (xx + 0.5)) / S, -(vl - (yy + 0.5)) / S
        L2 = np.stack([dx, dy, np.full_like(dx, hz)], -1)
        L2 /= np.linalg.norm(L2, axis=-1, keepdims=True)
        a2 = 1 / (1 + ((np.hypot(dx, dy) * S) / rs) ** 2)
        p1 = shade(art, n0, L2, a2, L2[..., 2], a.share)
        p2 = shade(art, ns, L2, a2, L2[..., 2], a.share)
        # depth light (NormalVariants.DepthLight): reach 0.6 x the circle = 0.6 * radius of the centre's distance
        p3 = NA.depth_light(art, ns, sc["dist"], sc["fov_v"], sc["sky01"], Pl, 0.6 * a.radius, R, neutral, LIGHT, a.share, 0.9)
        cols = []
        for im_, name in ((p1, "2D light + normal (shipped)"), (p2, f"2D light + solid ({frame} frame)"), (p3, f"depth light + solid ({frame} frame)")):
            im = Image.fromarray((im_ * 255).astype(np.uint8))
            label(im, name)
            dr = ImageDraw.Draw(im)
            r_ = max(3, 10 * Dc / max(Pl[2], 1e-6))
            dr.ellipse((ul - r_, vl - r_, ul + r_, vl + r_), outline=(255, 240, 200))
            cols.append(np.pad(np.asarray(im), ((0, 0), (0, 4), (0, 0))))
        Image.fromarray(np.concatenate(cols, 1)).save(os.path.join(tmp, f"f{k:04d}.png"))
    out = a.out or a.maps + "_local_light.mp4"
    if shutil.which("ffmpeg") and out.endswith(".mp4"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", os.path.join(tmp, "f%04d.png"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out], check=True)
    else:
        out = os.path.splitext(out)[0] + ".gif"
        fr = [Image.open(os.path.join(tmp, f"f{k:04d}.png")) for k in range(a.frames)]
        fr[0].save(out, save_all=True, append_images=fr[1:], duration=int(1000 / a.fps), loop=0)
    shutil.rmtree(tmp, ignore_errors=True)
    print(out)


if __name__ == "__main__":
    main()
