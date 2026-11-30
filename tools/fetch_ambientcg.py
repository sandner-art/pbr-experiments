"""
Download CC0 PBR materials from ambientCG (https://ambientcg.com, CC0 1.0) as folders for pbr_materials.py.

    python tools/fetch_ambientcg.py --out data/mats_acg --limit 400 --res 1K [--test-share 0.1]
    python tools/fetch_ambientcg.py --out data/mats_metal --q metal --limit 150      # metals, painted metal, rust ...

Each material becomes <out>/<train|test>/<AssetId>/ with basecolor, normalgl, roughness, metallic (metals only;
ambientCG leaves it out for non-metals, which pbr_materials.py reads as metal 0) and displacement. A quarter of
--limit is searched as "metal" first (the popular materials are mostly not metal). The split is a stable hash
of the asset id; the test side is then topped up with metals from the new downloads to --test-share of all
metals. Reruns and bigger --limit values keep earlier materials where they are (a trained-on material never
moves to the test side).
Already-downloaded materials are skipped. Uses the public API v2 (full_json, include=downloadData).
"""
import argparse, hashlib, io, json, math, os, shutil, sys, time, urllib.parse, urllib.request, zipfile

API = "https://ambientcg.com/api/v2/full_json"
KEEP = {"_Color": "basecolor", "_NormalGL": "normalgl", "_Roughness": "roughness", "_Metalness": "metallic", "_Displacement": "displacement"}
UA = {"User-Agent": "texturemapgen-fetch/1.0"}


def get_json(params):
    url = API + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def pick_download(asset, attribute):
    try:
        dl = asset["downloadFolders"]["default"]["downloadFiletypeCategories"]["zip"]["downloads"]
    except (KeyError, TypeError):
        return None
    for d in dl:
        if d.get("attribute") == attribute:
            return d
    return None


def hash01(asset_id):
    return int(hashlib.md5(asset_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def has_metal(folder):
    return any(f.startswith("metallic") for f in os.listdir(folder))


def where(out, aid):
    for side in ("pool", "train", "test"):
        f = os.path.join(out, side, aid)
        if os.path.isdir(f) and any(x.startswith("basecolor") for x in os.listdir(f)):
            return f
    return None


def fetch(out, query, limit, attribute, sort, pause, seen):
    """Download up to `limit` materials matching `query` into <out>/pool (skipping ones already there or split)."""
    got, offset = 0, 0
    while got < limit:
        page = get_json(dict(type="Material", limit=min(100, limit - got + 20), offset=offset, include="downloadData", sort=sort, q=query))
        assets = page.get("foundAssets", [])
        if not assets:
            break
        offset += len(assets)
        for asset in assets:
            if got >= limit:
                break
            aid = asset.get("assetId")
            d = pick_download(asset, attribute)
            if not aid or d is None or aid in seen:
                continue
            if where(out, aid):
                seen.add(aid); got += 1
                continue
            folder = os.path.join(out, "pool", aid)
            try:
                req = urllib.request.Request(d.get("fullDownloadPath") or d["downloadLink"], headers=UA)
                with urllib.request.urlopen(req, timeout=300) as r:
                    z = zipfile.ZipFile(io.BytesIO(r.read()))
                os.makedirs(folder, exist_ok=True)
                n = 0
                for name in z.namelist():
                    base, ext = os.path.splitext(os.path.basename(name))
                    for key, dst in KEEP.items():
                        if base.endswith(key) and ext.lower() in (".png", ".jpg", ".jpeg"):
                            open(os.path.join(folder, dst + ext.lower()), "wb").write(z.read(name)); n += 1
                if not any(f.startswith("basecolor") for f in os.listdir(folder)) or not any(f.startswith("normalgl") for f in os.listdir(folder)):
                    print(f"{aid}: no colour or normal map, skipped", flush=True)
                    shutil.rmtree(folder, ignore_errors=True)
                    continue
                json.dump(dict(model="ambientCG", material=aid, licence="CC0-1.0", source=f"https://ambientcg.com/view?id={aid}",
                               metal_share=1.0 if has_metal(folder) else 0.0), open(os.path.join(folder, "source.json"), "w"), indent=1)
                seen.add(aid); got += 1
                print(f"{len(seen):4d} {aid}: {n} maps{' (metal)' if has_metal(folder) else ''}", flush=True)
                time.sleep(pause)
            except Exception as e:
                print(f"{aid}: failed ({e})", flush=True)
                shutil.rmtree(folder, ignore_errors=True)
    return got


def split(out, test_share):
    """Move <out>/pool/* into train / test: a stable hash per material. The hash alone can leave the test side with
    very few metals (2 of 54 in one run), so metals are then topped up to test_share of all metals, taken only from
    this run's new arrivals: a material an earlier run trained on never moves to the test side."""
    os.makedirs(os.path.join(out, "train"), exist_ok=True)
    os.makedirs(os.path.join(out, "test"), exist_ok=True)
    pool = os.path.join(out, "pool")
    new_train = []
    for aid in sorted(os.listdir(pool)) if os.path.isdir(pool) else []:
        side = "test" if hash01(aid) < test_share else "train"
        os.replace(os.path.join(pool, aid), os.path.join(out, side, aid))
        if side == "train":
            new_train.append(aid)
    metals = {side: [a for a in os.listdir(os.path.join(out, side)) if has_metal(os.path.join(out, side, a))] for side in ("train", "test")}
    n = len(metals["train"]) + len(metals["test"])
    want = max(1 if n >= 3 else 0, int(math.ceil(test_share * n)))
    for aid in sorted((a for a in new_train if a in metals["train"]), key=hash01):
        if len(metals["test"]) >= want:
            break
        os.replace(os.path.join(out, "train", aid), os.path.join(out, "test", aid))
        metals["test"].append(aid)
    plain = [a for a in os.listdir(os.path.join(out, "test")) if a not in metals["test"]]
    if not plain:                                    # and at least one non-metal on the test side
        cand = sorted((a for a in new_train if a not in metals["train"] and os.path.isdir(os.path.join(out, "train", a))), key=hash01)
        if cand:
            os.replace(os.path.join(out, "train", cand[0]), os.path.join(out, "test", cand[0]))
    for side in ("train", "test"):
        ms = os.listdir(os.path.join(out, side))
        print(f"{side}: {len(ms)} materials, {sum(has_metal(os.path.join(out, side, a)) for a in ms)} with metal", flush=True)
    if os.path.isdir(pool) and not os.listdir(pool):
        os.rmdir(pool)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--res", default="1K", choices=["1K", "2K", "4K"])
    ap.add_argument("--format", default="PNG", choices=["PNG", "JPG"])
    ap.add_argument("--q", default="", help="search keywords, e.g. 'metal' or 'painted metal'")
    ap.add_argument("--metal-share", type=float, default=0.25,
                    help="this share of --limit is fetched with the search 'metal' first (popular materials are mostly not metal)")
    ap.add_argument("--sort", default="Popular", choices=["Latest", "Popular", "Alphabet", "Downloads"])
    ap.add_argument("--test-share", type=float, default=0.1)
    ap.add_argument("--pause", type=float, default=0.5, help="seconds between downloads (be kind to the server)")
    a = ap.parse_args()
    attribute = f"{a.res}-{a.format}"
    seen = set()
    n_metal = int(round(a.limit * a.metal_share)) if not a.q else 0
    if n_metal:
        fetch(a.out, "metal", n_metal, attribute, a.sort, a.pause, seen)
    fetch(a.out, a.q, a.limit - len(seen), attribute, a.sort, a.pause, seen)
    split(a.out, a.test_share)
    print(f"{len(seen)} materials in {a.out}")


if __name__ == "__main__":
    sys.exit(main())
