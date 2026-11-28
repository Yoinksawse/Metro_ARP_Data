#!/usr/bin/env python3
"""
make_zones.py - build zones.tif-style exclusion-zone rasters (zone ID per pixel)
from rivers, forests and mountains for Singapore, Tokyo, Hong Kong, Shanghai,
Beijing.

Output per city (./out/):
  zones_<city>.tif      float32 GeoTIFF, EPSG:4326, 0.0009 deg pixels, value = zone ID
  geofences_<city>.geojson   one polygon per zone with its id (needs rasterio)
  mask_river/forest/mountain_<city>.tif   the input layers, for checking in ArcGIS

Usage:
  (interrupted or rate-limited? just rerun - answered tiles are cached in ./osm_cache)
  pip install requests numpy scipy scikit-image rasterio tifffile
  python make_zones.py                          # all five cities
  python make_zones.py --city tokyo
  python make_zones.py --city tokyo --bbox 139.6 35.6 139.8 35.75
  python make_zones.py --dem-dir ./dems         # your own Copernicus DEM tiles
  python make_zones.py --selftest               # offline synthetic test
"""
import argparse, json, math, os, sys, time
import numpy as np
from scipy import ndimage as ndi

# ----------------------------------------------------------------- settings
PIXEL = 0.0009          # degrees per pixel (as in zones.tif, ~100 m)
MIN_ZONE_PX = 6         # smaller zones are merged into the nearest zone
MOUNTAIN_ELEV_M = 100   # DEM threshold for "mountain" ...
MOUNTAIN_REL_M = 60     # ... or local relief (max-min in 5x5 px) above this

# name: (west, south, east, north) -- same extents as the population rasters
CITIES = {
    "hong_kong": (113.83, 22.15, 114.45, 22.57),
    "singapore": (103.60, 1.15, 104.10, 1.48),
    "tokyo":     (139.30, 35.45, 140.05, 35.95),
    "shanghai":  (120.85, 30.65, 122.05, 31.90),
    "beijing":   (115.40, 39.40, 117.50, 41.10),
}

OVERPASS = ["https://overpass-api.de/api/interpreter",
            "https://overpass.private.coffee/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter"]
TILE_DEG = 0.2          # first-pass tile size; tiles that time out are split in 4
MAX_SPLIT = 3           # ... up to this many times
POLITE_S = 2.0          # pause between requests (public servers rate-limit)
CACHE_DIR = "osm_cache" # every answered request is cached here -> reruns resume

# three small queries per tile instead of one big one (much less likely to time out)
QUERIES = {
    "river":  'way["waterway"~"^(river|canal)$"]{b};',
    "water":  'way["natural"="water"]{b}; way["waterway"="riverbank"]{b}; '
              'relation["natural"="water"]{b};',
    "forest": 'way["landuse"="forest"]{b}; way["natural"="wood"]{b}; '
              'relation["landuse"="forest"]{b}; relation["natural"="wood"]{b};',
}


class TooHeavy(Exception):
    """server timed out / out of memory on this tile -> caller splits the tile"""


# Public Overpass servers throttle/block anonymous clients: identify yourself.
USER_AGENT = "zones-research-script/1.0 (academic research; contact: YOUR_EMAIL@example.edu)"


def _post(query):
    """POST to Overpass, rotating mirrors. Prints every non-200 reply it gets."""
    import requests
    hdr = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    n429 = 0
    for attempt in range(9):
        url = OVERPASS[attempt % len(OVERPASS)]
        host = url.split("/")[2]
        try:
            r = requests.post(url, data={"data": query}, headers=hdr, timeout=300)
        except requests.exceptions.Timeout:
            raise TooHeavy(f"{host}: client timeout")
        except requests.exceptions.RequestException as e:
            print(f"      {host}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(10); continue
        if r.status_code == 200:
            try:
                j = r.json()
            except ValueError:
                print(f"      {host}: 200 but not JSON: {r.text[:150]!r}", flush=True)
                time.sleep(10); continue
            if "remark" in j and "runtime error" in j["remark"]:
                raise TooHeavy(j["remark"])
            time.sleep(POLITE_S)
            return j
        body = " ".join(r.text.split())[:150]
        print(f"      {host}: HTTP {r.status_code} {body!r}", flush=True)
        if r.status_code in (502, 503):                  # server at capacity: just wait
            time.sleep(45); continue
        if r.status_code in (504, 400):                  # query timed out -> too big
            raise TooHeavy(f"{host}: HTTP {r.status_code}")
        if r.status_code == 429:
            n429 += 1
            if n429 >= 4:
                raise RuntimeError(
                    "Overpass keeps answering 429 (rate limit / blocked). Wait ~15 min "
                    "and rerun (progress is cached), try another network/VPN, or set "
                    "USER_AGENT to include your email.")
            wait = min(int(r.headers.get("Retry-After", 30)), 60)
            print(f"      waiting {wait}s", flush=True); time.sleep(wait)
        else:
            time.sleep(10)
    raise RuntimeError("Overpass gave up after 9 attempts")


def fetch(kind, sw_ne, depth=0):
    """Elements for one query kind in one tile; cached; splits tile if too heavy."""
    import gzip, hashlib
    s, w, n, e = sw_ne
    key = hashlib.md5(f"{kind}{s:.5f}{w:.5f}{n:.5f}{e:.5f}".encode()).hexdigest()[:16]
    path = os.path.join(CACHE_DIR, f"{kind}_{key}.json.gz")
    if os.path.exists(path):
        with gzip.open(path, "rt") as f:
            return json.load(f)
    b = f"({s},{w},{n},{e})"
    q = f"[out:json][timeout:180];({QUERIES[kind].format(b=b)});out geom;"
    marker = path + ".split"            # remembers "this tile is too heavy" across reruns
    try:
        if os.path.exists(marker):
            raise TooHeavy("known heavy tile")
        els = _post(q)["elements"]
    except TooHeavy as err:
        if depth >= MAX_SPLIT:
            raise RuntimeError(f"{kind} tile {sw_ne} too heavy even after splitting: {err}")
        if not os.path.exists(marker):
            print(f"      {kind} tile too heavy ({err}); splitting", flush=True)
            os.makedirs(CACHE_DIR, exist_ok=True); open(marker, "w").close()
        ms, mw = (s + n) / 2, (w + e) / 2
        els = []
        for sub in ((s, w, ms, mw), (s, mw, ms, e), (ms, w, n, mw), (ms, mw, n, e)):
            els += fetch(kind, sub, depth + 1)
        return els                      # parts are cached individually
    os.makedirs(CACHE_DIR, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(els, f)
    return els


def parse(elements, kind):
    """-> (lines, polys). Forest/water polygons are [outer, *holes] ring lists."""
    lines, polys = [], []
    for el in elements:
        if el["type"] == "way" and "geometry" in el:
            pts = [(p["lon"], p["lat"]) for p in el["geometry"]]
            closed = len(pts) > 3 and pts[0] == pts[-1]
            if kind == "river" and not closed:
                lines.append(pts)
            elif closed and kind != "river":
                polys.append([pts])
        elif el["type"] == "relation" and kind != "river":
            outers = [[(p["lon"], p["lat"]) for p in m["geometry"]]
                      for m in el.get("members", [])
                      if m.get("role") == "outer" and "geometry" in m]
            inners = [[(p["lon"], p["lat"]) for p in m["geometry"]]
                      for m in el.get("members", [])
                      if m.get("role") == "inner" and "geometry" in m]
            for o in outers:            # only closed outer ways (multi-way rings not stitched)
                if o[0] == o[-1]:
                    polys.append([o] + [x for x in inners if x[0] == x[-1]])
    return lines, polys


def osm_masks(g):
    w0, s0, e0, n0 = g.bb
    river = np.zeros(g.shape, bool); forest = np.zeros(g.shape, bool)
    tiles = [(y, x) for y in np.arange(s0, n0, TILE_DEG) for x in np.arange(w0, e0, TILE_DEG)]
    for k, (s, w) in enumerate(tiles, 1):
        sw_ne = (float(s), float(w), float(min(s + TILE_DEG, n0)), float(min(w + TILE_DEG, e0)))
        print(f"    OSM tile {k}/{len(tiles)}", flush=True)
        lines, _ = parse(fetch("river", sw_ne), "river")
        river |= burn_lines(lines, g)
        _, wp = parse(fetch("water", sw_ne), "water")
        river |= burn_polys(wp, g)
        _, fp = parse(fetch("forest", sw_ne), "forest")
        forest |= burn_polys(fp, g)
    return river, forest


# ------------------------------------------------------------ grid helpers
class Grid:
    def __init__(self, bb):
        w, s_, e, n = bb
        self.ul = (w, n)
        self.ncol = int(math.ceil((e - w) / PIXEL - 1e-6))
        self.nrow = int(math.ceil((n - s_) / PIXEL - 1e-6))
        self.shape = (self.nrow, self.ncol)
        self.bb = (w, s_, w + self.ncol * PIXEL, n)

    def to_pix(self, lon, lat):
        return (lon - self.ul[0]) / PIXEL, (self.ul[1] - lat) / PIXEL   # col, row


def burn_lines(lines, g):
    from skimage.draw import line as skline
    m = np.zeros(g.shape, bool)
    for pts in lines:
        xy = [g.to_pix(lo, la) for lo, la in pts]
        for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
            rr, cc = skline(int(round(y0)), int(round(x0)), int(round(y1)), int(round(x1)))
            ok = (rr >= 0) & (rr < g.nrow) & (cc >= 0) & (cc < g.ncol)
            m[rr[ok], cc[ok]] = True
    return m


def burn_polys(polys, g):
    from skimage.draw import polygon as skpoly
    m = np.zeros(g.shape, bool)
    for rings in polys:
        layer = np.zeros(g.shape, bool)
        for i, ring in enumerate(rings):
            xy = np.array([g.to_pix(lo, la) for lo, la in ring])
            rr, cc = skpoly(xy[:, 1], xy[:, 0], g.shape)
            layer[rr, cc] = (i == 0)          # outer ring fills, inner ring cuts a hole
        m |= layer
    return m


# ------------------------------------------------- ESA WorldCover (no Overpass)
WC_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          "ESA_WorldCover_10m_2021_v200_{t}_Map.tif")
WC_SUB = 3              # sample the 10 m map 3x finer than the output pixel
FOREST_FRAC = 0.5       # a 100 m cell is "forest" if >= this share is tree cover/mangrove
                        # (water: ANY water in the cell, so thin rivers survive)


def wc_tile_names(bb):
    w, s, e, n = bb
    names = []
    for la in range(int(math.floor(s / 3)) * 3, int(math.ceil(n / 3)) * 3, 3):
        for lo in range(int(math.floor(w / 3)) * 3, int(math.ceil(e / 3)) * 3, 3):
            names.append(f"{'N' if la >= 0 else 'S'}{abs(la):02d}"
                         f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}")
    return names


def wc_classes_to_masks(fine, sub=WC_SUB, forest_frac=FOREST_FRAC):
    """fine: class codes on a grid `sub` times finer than the output grid."""
    r, c = fine.shape[0] // sub, fine.shape[1] // sub
    blocks = lambda m: m[:r * sub, :c * sub].reshape(r, sub, c, sub)
    water = blocks(fine == 80).any(axis=(1, 3))
    forest = blocks((fine == 10) | (fine == 95)).mean(axis=(1, 3)) >= forest_frac
    return water, forest


def worldcover_masks(g, wc_dir=None):
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    fine = np.zeros((g.nrow * WC_SUB, g.ncol * WC_SUB), np.uint8)
    tf = from_origin(g.ul[0], g.ul[1], PIXEL / WC_SUB, PIXEL / WC_SUB)
    for t in wc_tile_names(g.bb):
        src = (os.path.join(wc_dir, f"ESA_WorldCover_10m_2021_v200_{t}_Map.tif")
               if wc_dir else WC_URL.format(t=t))
        print(f"    WorldCover tile {t}", flush=True)
        with rasterio.open(src) as ds:
            tmp = np.zeros_like(fine)
            reproject(rasterio.band(ds, 1), tmp, dst_transform=tf, dst_crs="EPSG:4326",
                      resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
        fine = np.where(fine == 0, tmp, fine)
    return wc_classes_to_masks(fine)


# ------------------------------------------------------------------ DEM
def dem_mountain_mask(g, dem_dir=None):
    """Mountain = elevation > MOUNTAIN_ELEV_M  OR  local relief > MOUNTAIN_REL_M.
    DEM: Copernicus GLO-30 (AWS open data) unless --dem-dir holds the tiles."""
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    dst_tf = from_origin(g.ul[0], g.ul[1], PIXEL, PIXEL)
    dem = np.full(g.shape, np.nan, np.float32)
    w, s_, e, n = g.bb
    for la in range(math.floor(s_), math.floor(n) + 1):
        for lo in range(math.floor(w), math.floor(e) + 1):
            name = (f"Copernicus_DEM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_"
                    f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM")
            src = (os.path.join(dem_dir, name + ".tif") if dem_dir else
                   f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif")
            try:
                with rasterio.open(src) as ds:
                    tmp = np.full(g.shape, np.nan, np.float32)
                    reproject(rasterio.band(ds, 1), tmp, dst_transform=dst_tf,
                              dst_crs="EPSG:4326", resampling=Resampling.average,
                              dst_nodata=np.nan)
                    dem = np.where(np.isnan(dem), tmp, dem)
            except Exception as ex:
                print(f"    DEM tile {name} unavailable ({ex}); treated as sea level",
                      file=sys.stderr)
    dem = np.nan_to_num(dem, nan=0.0)
    relief = ndi.maximum_filter(dem, 5) - ndi.minimum_filter(dem, 5)
    return (dem > MOUNTAIN_ELEV_M) | (relief > MOUNTAIN_REL_M)


# ------------------------------------------------------- core classification
def label_zones(river, forest, mountain):
    """Exclusion-zone IDs, like zones.tif (each zone = one integer, numbered
    top-to-bottom, left-to-right by first pixel):
      * every connected barrier feature (river/forest/mountain union) is a zone
      * every connected region of land that the barriers separate is a zone
    Barriers are labelled 8-connected, regions 4-connected, so a diagonal river
    line really does seal the regions on either side.
    Zones smaller than MIN_ZONE_PX are merged into the nearest zone, so the
    whole map is covered (no 0 / gaps)."""
    barrier = river | forest | mountain
    b_lab, nb = ndi.label(barrier, structure=np.ones((3, 3)))
    r_lab, nr = ndi.label(~barrier)                       # 4-connected
    comp = np.zeros(barrier.shape, np.int64)
    comp[barrier] = b_lab[barrier]
    comp[~barrier] = r_lab[~barrier] + nb                 # unique labels
    ids, first, counts = np.unique(comp.ravel(), return_index=True, return_counts=True)
    keep = counts >= MIN_ZONE_PX
    if not keep.any():
        keep[:] = True
    # specks too small to be a zone are absorbed by the nearest real zone,
    # so every pixel of the city ends up with an ID (no 0 / gaps)
    small = ~np.isin(comp, ids[keep])
    if small.any():
        _, (ri, ci) = ndi.distance_transform_edt(small, return_indices=True)
        comp = comp[ri, ci]
    ids, first = np.unique(comp.ravel(), return_index=True)
    order = np.argsort(first)                             # raster-scan order
    lut = np.zeros(int(ids.max()) + 1, np.float32)
    lut[ids[order]] = np.arange(1, len(ids) + 1, dtype=np.float32)
    out = lut[comp]
    kinds = {k + 1: ("barrier" if int(i) <= nb else "region")
             for k, i in enumerate(ids[order])}
    return out, kinds


# --------------------------------------------------------------- GeoTIFF IO
def write_zones(path, arr, g):
    """Same tags as zones.tif: float32, EPSG:4326, ModelPixelScale/Tiepoint."""
    import tifffile
    tags = [
        (33550, 'd', 3, (PIXEL, PIXEL, 0.0)),
        (33922, 'd', 6, (0.0, 0.0, 0.0, g.ul[0], g.ul[1], 0.0)),
        (34735, 'H', 16, (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326)),
    ]
    tifffile.imwrite(path, arr.astype(np.float32), extratags=tags,
                     resolution=(1.0, 1.0), resolutionunit=1)


def write_geofences(path, zones, kinds, g):
    """Optional vector geofences (GeoJSON, one polygon feature per zone, with id)."""
    try:
        import rasterio.features as rf
        from rasterio.transform import from_origin
    except ImportError:
        print("    (rasterio not installed: skipping GeoJSON geofences)"); return
    feats = []
    tf = from_origin(g.ul[0], g.ul[1], PIXEL, PIXEL)
    for geom, v in rf.shapes(zones, mask=zones > 0, transform=tf, connectivity=4):
        feats.append({"type": "Feature", "geometry": geom,
                      "properties": {"id": int(v), "kind": kinds[int(v)]}})
    with open(path, "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)


def run_city(name, bb, outdir, dem_dir, source="worldcover", wc_dir=None):
    g = Grid(bb)
    print(f"[{name}] grid {g.ncol} x {g.nrow} px, UL=({g.ul[0]}, {g.ul[1]})")
    river, forest = worldcover_masks(g, wc_dir) if source == "worldcover" else osm_masks(g)
    mountain = dem_mountain_mask(g, dem_dir)
    print(f"    river px={river.sum()}  forest px={forest.sum()}  mountain px={mountain.sum()}")
    z, kinds = label_zones(river, forest, mountain)
    print(f"    {len(kinds)} zones ({sum(k=='barrier' for k in kinds.values())} barrier, "
          f"{sum(k=='region' for k in kinds.values())} region)")
    os.makedirs(outdir, exist_ok=True)
    write_zones(os.path.join(outdir, f"zones_{name}.tif"), z, g)
    write_geofences(os.path.join(outdir, f"geofences_{name}.geojson"), z, kinds, g)
    for nm, m in (("river", river), ("forest", forest), ("mountain", mountain)):
        write_zones(os.path.join(outdir, f"mask_{nm}_{name}.tif"), m.astype(np.float32), g)


# ------------------------------------------------------------------ selftest
def selftest(ref="/mnt/user-data/uploads/zones.tif"):
    import tifffile
    g = Grid((103.7, 1.31, 103.79, 1.4))                  # same extent as zones.tif
    assert g.shape == (100, 100), g.shape
    yy, xx = np.mgrid[:100, :100]
    river = np.abs(yy - (50 + 4 * np.sin(xx / 8.0))) < 0.8     # wiggly river
    forest = (yy > 75) & (xx < 40)
    mountain = ((yy - 20) ** 2 + (xx - 80) ** 2) < 10 ** 2
    z, kinds = label_zones(river, forest, mountain)
    os.makedirs("selftest", exist_ok=True)
    write_zones("selftest/zones_synthetic.tif", z, g)
    a = tifffile.imread("selftest/zones_synthetic.tif")
    assert a.shape == (100, 100) and a.dtype == np.float32
    print("zone ids:", np.unique(a).astype(int).tolist(), kinds)
    if os.path.exists(ref):
        with tifffile.TiffFile("selftest/zones_synthetic.tif") as t, tifffile.TiffFile(ref) as r:
            for tg in (33550, 33922, 34735):
                assert tuple(t.pages[0].tags[tg].value) == tuple(r.pages[0].tags[tg].value), tg
        print("georeferencing tags identical to zones.tif")
    # leak test: a diagonal 1-px line must separate the two sides
    d = np.zeros((20, 20), bool); d[np.arange(20), np.arange(20)] = True
    zz, kk = label_zones(d, np.zeros_like(d), np.zeros_like(d))
    assert sorted(set(kk.values())) == ["barrier", "region"] and len(kk) == 3, kk
    assert (a > 0).all(), "gaps found"
    # specks: a 1-px river blob in open land must not leave a gap or a stray ID
    sp = np.zeros((30, 30), bool); sp[10, 10] = True
    zs, ks = label_zones(sp, np.zeros_like(sp), np.zeros_like(sp))
    assert (zs > 0).all() and len(ks) == 1, ks
    assert wc_tile_names((103.60, 1.15, 104.10, 1.48)) == ["N00E102"]
    assert wc_tile_names((113.83, 22.15, 114.45, 22.57)) == ["N21E111", "N21E114"]
    assert wc_tile_names((115.40, 39.40, 117.50, 41.10)) == ["N39E114", "N39E117"]
    f = np.zeros((6, 6), np.uint8); f[:3, :3] = 10; f[3:, 3:] = 80; f[0, 5] = 80
    wtr, frs = wc_classes_to_masks(f, sub=3)
    assert frs.tolist() == [[True, False], [False, False]]
    assert wtr.tolist() == [[False, True], [False, True]]
    print("selftest OK (whole map covered, no 0s; WorldCover mapping ok)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", choices=list(CITIES))
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"),
                    help="custom area; use with --city to set the output name")
    ap.add_argument("--out", default="out")
    ap.add_argument("--source", choices=["worldcover", "osm"], default="worldcover",
                    help="where rivers/water and forests come from (default: ESA WorldCover)")
    ap.add_argument("--wc-dir", help="folder with downloaded WorldCover tiles (optional)")
    ap.add_argument("--dem-dir")
    ap.add_argument("--cache", default="osm_cache", help="folder for cached OSM answers")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    CACHE_DIR = a.cache
    if a.selftest:
        selftest(); sys.exit()
    todo = {a.city or "custom": tuple(a.bbox)} if a.bbox else \
           ({a.city: CITIES[a.city]} if a.city else CITIES)
    for c, bb in todo.items():
        try:
            run_city(c, bb, a.out, a.dem_dir, a.source, a.wc_dir)
        except Exception as e:
            print(f"[{c}] FAILED: {e}", file=sys.stderr)
