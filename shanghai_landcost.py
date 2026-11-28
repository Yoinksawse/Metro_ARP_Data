"""Shanghai 2026 benchmark land price -> COARSE / APPROXIMATE 100 m GeoTIFFs.

Shanghai publishes no grade boundaries, only the price per grade (1-11). The grade zones
here are an ASSUMPTION built from the ring roads and anchors, guided by press descriptions
(grades 1-3 roughly inside the Middle Ring, 4-6 along the Middle/Outer Rings and next to
the core, 7-11 in the outer suburbs). They are not official. Tune the CONFIG block.

Zone rules (first applied = lowest priority, later ones overwrite):
  outside the Outer Ring: bands by distance  -> 5 / 6 / 7 / 8 / 9 / 10
  inside Outer Ring                           -> 4
  inside Middle Ring                          -> 3
  inside Inner Ring                           -> 2
  within 2 km of People's Square, Lujiazui, Xujiahui, Jing'an -> 1
  new-town cores (Jiading, Songjiang, Qingpu -> at least 6; Fengxian, Lingang -> at least 7)
  Chongming and other islands                 -> 11
Ring roads come from OpenStreetMap (Overpass); if a ring cannot be closed, a circle of
typical area around People's Square is used instead (reported in the output).

Prices are floor-area land prices (楼面价), CNY/m^2, base date 2026-01-01.

Requires: pip install numpy scipy rasterio geopandas shapely pyproj requests overturemaps pandas
Usage:    python shanghai_landcost.py [--boundary shanghai.geojson] [--offline] [--like popdensity.tif]
"""
import argparse
import math
import os

import geopandas as gpd
import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy import ndimage as ndi
from shapely.geometry import MultiPolygon, Point, box
from shapely.geometry import LineString
from shapely.ops import unary_union

EPSG = 32651
BBOX = (120.85, 30.65, 122.05, 31.90)
RES = 100
NODATA = -9999.0
OUT = "landcost"

# ------------------------------------------------------------------ CONFIG
CORE = {"People's Square": (121.4737, 31.2304), "Lujiazui": (121.5025, 31.2397),
        "Xujiahui": (121.4375, 31.1946), "Jing'an Temple": (121.4437, 31.2237)}
CORE_RADIUS_KM = 2.0
NEW_TOWNS = {  # name: (lon, lat, radius km, minimum grade)
    "Jiading": (121.2650, 31.3750, 3.0, 6), "Songjiang": (121.2280, 31.0320, 3.0, 6),
    "Qingpu": (121.1240, 31.1510, 3.0, 6), "Fengxian": (121.4740, 30.9180, 3.5, 7),
    "Lingang": (121.9300, 30.9000, 3.5, 7)}
# distance outside the Outer Ring (km) -> grade, applied from far to near
BANDS = [(50, 9), (35, 8), (22, 7), (12, 6), (5, 5)]
FAR_GRADE = 10
ISLAND_GRADE = 11
# (name regex, plausible enclosed area km^2, fallback circle area km^2)
RINGS = {
    "inner":  (r"内环高架|内环线", (60, 200), 115),
    "middle": (r"^中环路|中环线|中环高架", (200, 480), 330),
    "outer":  (r"外环高速|绕城高速|外环线|^S20", (450, 1000), 680),
}
# CNY/m^2 floor area, grades 1..11 (PDF 成果表 楼面价)
PRICES = {
    "residential": [52600, 44800, 37200, 29140, 23290, 17240, 12900, 9190, 5880, 3320, 2510],
    "commercial":  [36670, 29790, 21030, 16780, 12100, 8800, 6160, 4370, 3090, 2230, 1760],
}
CENTER = CORE["People's Square"]
# -------------------------------------------------------------------------

to_utm = Transformer.from_crs(4326, EPSG, always_xy=True)


def get_boundary(path):
    """Shanghai land boundary in UTM (multipolygon: mainland + islands)."""
    if path:
        g = gpd.read_file(path)
        if g.crs is None:
            g = g.set_crs(4326)
    else:
        import shapely
        from overturemaps import core
        tbl = core.record_batch_reader("division_area", (120.5, 30.5, 122.5, 32.0)).read_all()
        df = tbl.to_pandas()
        g = gpd.GeoDataFrame(df.drop(columns="geometry"),
                             geometry=shapely.from_wkb(df["geometry"].values), crs=4326)
        if "subtype" in g:
            g = g[g["subtype"] == "region"]
        if "class" in g:
            g = g[g["class"] == "land"]
        g = g[g.contains(Point(*CENTER))]
        if g.empty:
            raise RuntimeError("Overture returned no Shanghai region")
    return g.to_crs(EPSG).geometry.union_all()


def osm_ring(pattern, area_range):
    """Closed ring polygon (UTM) from OSM ways whose name matches; None if not found."""
    w, s, e, n = BBOX
    q = f'[out:json][timeout:90];way["highway"]["name"~"{pattern}"]({s},{w},{n},{e});out geom;'
    r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, timeout=120)
    r.raise_for_status()
    lines = []
    for el in r.json().get("elements", []):
        if len(el.get("geometry", [])) > 1:
            xy = [to_utm.transform(p["lon"], p["lat"]) for p in el["geometry"]]
            lines.append(LineString(xy))
    if not lines:
        return None
    net = unary_union(lines)
    anchor = Point(*to_utm.transform(*CENTER))
    for buf in (100, 200, 400, 800, 1500):  # close small gaps in the ring
        thick = net.buffer(buf)
        for poly in getattr(thick, "geoms", [thick]):
            for hole in poly.interiors:
                from shapely.geometry import Polygon
                hp = Polygon(hole)
                if hp.contains(anchor):
                    ring = hp.buffer(buf)  # undo the shrinkage from the buffer
                    if area_range[0] <= ring.area / 1e6 <= area_range[1]:
                        return ring
    return None


def get_rings(offline):
    cx, cy = to_utm.transform(*CENTER)
    rings, source = {}, {}
    for name, (pattern, rng, fallback_km2) in RINGS.items():
        ring = None
        if not offline:
            try:
                ring = osm_ring(pattern, rng)
            except Exception as e:
                print(f"  OSM lookup failed for {name} ring: {e}")
        if ring is None:
            r = math.sqrt(fallback_km2 * 1e6 / math.pi)
            ring, source[name] = Point(cx, cy).buffer(r, 64), "fallback circle"
        else:
            source[name] = "OSM"
        rings[name] = ring
    return rings, source


def make_grid(like):
    if like:
        with rasterio.open(like) as r:
            return r.transform, (r.height, r.width), r.crs
    minx, miny, maxx, maxy = gpd.GeoSeries([box(*BBOX)], crs=4326).to_crs(EPSG).total_bounds
    minx, miny = math.floor(minx / RES) * RES, math.floor(miny / RES) * RES
    maxx, maxy = math.ceil(maxx / RES) * RES, math.ceil(maxy / RES) * RES
    shape = (int((maxy - miny) / RES), int((maxx - minx) / RES))
    return from_origin(minx, maxy, RES, RES), shape, rasterio.crs.CRS.from_epsg(EPSG)


def burn(geom, transform, shape):
    return rasterize([(geom, 1)], out_shape=shape, transform=transform, fill=0,
                     dtype="uint8").astype(bool)


def disc(lon, lat, km, X, Y):
    x, y = to_utm.transform(lon, lat)
    return (X - x) ** 2 + (Y - y) ** 2 <= (km * 1000) ** 2


def save(path, arr, dtype, nodata, transform, crs, tags):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype=dtype, crs=crs, transform=transform, nodata=nodata,
                       compress="deflate") as dst:
        dst.write(arr.astype(dtype), 1)
        dst.update_tags(**tags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boundary", help="Shanghai boundary (GeoJSON/SHP); default: Overture")
    ap.add_argument("--offline", action="store_true", help="skip OSM, use fallback circles")
    ap.add_argument("--like", help="existing GeoTIFF whose grid to copy")
    args = ap.parse_args()

    transform, shape, crs = make_grid(args.like)
    cols, rows = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    X = transform.c + (cols + 0.5) * transform.a
    Y = transform.f + (rows + 0.5) * transform.e

    boundary = get_boundary(args.boundary)
    parts = sorted(getattr(boundary, "geoms", [boundary]), key=lambda p: p.area, reverse=True)
    inside = burn(boundary, transform, shape)
    islands = burn(MultiPolygon(parts[1:]), transform, shape) if len(parts) > 1 else np.zeros(shape, bool)

    rings, source = get_rings(args.offline)
    for k, ring in rings.items():
        print(f"{k} ring: {ring.area / 1e6:.0f} km2 ({source[k]})")
    m_in, m_mid, m_out = (burn(rings[k], transform, shape) for k in ("inner", "middle", "outer"))
    dist_out = ndi.distance_transform_edt(~m_out) * RES

    g = np.full(shape, FAR_GRADE, dtype=np.uint8)
    for km, val in BANDS:
        g[dist_out <= km * 1000] = val
    g[m_out] = 4
    g[m_mid] = 3
    g[m_in] = 2
    for lon, lat in CORE.values():
        g[disc(lon, lat, CORE_RADIUS_KM, X, Y)] = 1
    for lon, lat, km, floor in NEW_TOWNS.values():
        d = disc(lon, lat, km, X, Y)
        g[d] = np.minimum(g[d], floor)
    g[islands] = ISLAND_GRADE
    g[~inside] = 0

    for k in range(1, 12):
        print(f"grade {k:2d}: {(g == k).sum() * RES * RES / 1e6:7.0f} km2")

    os.makedirs(OUT, exist_ok=True)
    tags = {"source": "Shanghai benchmark land price 2026 (grade prices); zones ASSUMED",
            "units": "CNY per m2 of floor area (louMian jia)", "base_date": "2026-01-01",
            "accuracy": "COARSE/APPROXIMATE: grade zones inferred from ring roads and "
                        "anchors, not official boundaries",
            "rings": str(source)}
    for use, prices in PRICES.items():
        price = np.full(shape, NODATA, dtype="float32")
        for k, p in enumerate(prices, start=1):
            price[g == k] = p
        path = os.path.join(OUT, f"shanghai_landprice_{use}_100m_approx.tif")
        save(path, price, "float32", NODATA, transform, crs, dict(tags, land_use=use))
        print("saved", path)
    save(os.path.join(OUT, "shanghai_grade_100m_approx.tif"), g, "uint8", 0, transform, crs, tags)


if __name__ == "__main__":
    main()
