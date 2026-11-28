"""Beijing benchmark land price (grade level, 2021 baseline) -> 100 m GeoTIFFs.

The official PDF has no GIS layer, so this script digitizes the published
colour-coded grade maps (commercial = PDF p.104, residential = PDF p.106):
  1. render the map page and classify each pixel to grade 1-12 using the legend colours
  2. extract the municipality silhouette and fit an affine transform that
     best matches it to Beijing's real boundary (Overture division_area, or --boundary)
  3. resample to a 100 m UTM 50N grid and attach the grade prices

APPROXIMATE: positional error is typically ~1-2 km, so grade edges in the dense
core are blurred. Prices are floor-area land prices (楼面熟地价), CNY/m^2, base date
2021-01-01. Check the printed QA numbers and beijing_grades_debug.png.

Requires: pip install pymupdf numpy scipy rasterio geopandas shapely pyproj pillow overturemaps pandas
Usage:    python beijing_landcost.py beijing_benchmark_2026.pdf [--boundary beijing.geojson] [--like popdensity.tif]
"""
import argparse
import os

import geopandas as gpd
import numpy as np
import pymupdf
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from shapely.geometry import Point, box

EPSG = 32650
BBOX = (115.40, 39.40, 117.50, 41.10)   # same extent as the other layers
RES = 100
NODATA = -9999.0
OUT = "landcost"
TIANANMEN = (116.3975, 39.9087)

# PDF page of each grade map
PAGES = {"commercial": 104, "residential": 106}

# Starting colours (RGB) for grades 1..12. Grades 6-12 are the legend swatches; the
# warm grades 1-5 are drawn slightly lighter on the map than in the legend, so these
# are the colours measured on the map itself. classify() refines all of them.
LEGEND = np.array([
    (180, 40, 25), (240, 70, 36), (240, 138, 132), (246, 166, 36), (252, 204, 84),
    (198, 182, 224), (221, 204, 234), (175, 204, 236), (210, 239, 244),
    (196, 235, 231), (235, 246, 204), (223, 240, 174)], dtype=float)

# Grade prices, CNY/m^2 floor area (PDF table 北京市级别基准地价表)
PRICES = {
    "commercial":  [35380, 29960, 24480, 19370, 15050, 11550, 8630, 6620, 4900, 3380, 2230, 1390],
    "residential": [35030, 29690, 25590, 21280, 17300, 13850, 10740, 7830, 5540, 3630, 2180, 1340],
}


# ---------------------------------------------------------------- pixel stage
def render_page(pdf, page, dpi=200):
    doc = pymupdf.open(pdf)
    pix = doc[page - 1].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3).copy()


def crop_frame(img):
    dark = img.astype(int).sum(axis=2) < 450
    rows = np.where(dark.mean(axis=1) > 0.5)[0]
    cols = np.where(dark.mean(axis=0) > 0.5)[0]
    if len(rows) < 2 or len(cols) < 2:
        raise RuntimeError("Could not find the map frame; check the page number")
    r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
    return img[r0 + 6:r1 - 5, c0 + 6:c1 - 5]


def classify(img):
    """Returns (grade image 0..12, silhouette mask)."""
    nonwhite = img.min(axis=2) < 240
    nonwhite = ndi.binary_closing(nonwhite, iterations=2)
    lab, n = ndi.label(nonwhite)
    sizes = ndi.sum(nonwhite, lab, range(1, n + 1))
    sil = ndi.binary_fill_holes(lab == 1 + int(np.argmax(sizes)))

    flat = img.reshape(-1, 3).astype(float)
    palette = LEGEND.copy()
    for _ in range(3):  # refine palette to the colours actually used on the map
        dist, idx = cKDTree(palette).query(flat)
        for k in range(12):
            sel = (idx == k) & (dist < 22)
            if sel.sum() > 200:
                palette[k] = np.median(flat[sel], axis=0)
    dist, idx = cKDTree(palette).query(flat)
    grade = np.where(dist < 22, idx + 1, 0).reshape(img.shape[:2]).astype(np.uint8)
    grade[~sil] = 0
    # fill labels, lines and water/park overlays with the nearest classified grade
    near = ndi.distance_transform_edt(grade == 0, return_distances=False, return_indices=True)
    filled = grade[tuple(near)]
    filled[~sil] = 0
    return filled, sil


# ------------------------------------------------------------ georeferencing
def beijing_boundary(path):
    if path:
        g = gpd.read_file(path)
        if g.crs is None:
            g = g.set_crs(4326)
    else:
        import shapely
        from overturemaps import core
        tbl = core.record_batch_reader("division_area", (115.0, 39.0, 118.0, 41.5)).read_all()
        df = tbl.to_pandas()
        g = gpd.GeoDataFrame(df.drop(columns="geometry"),
                             geometry=shapely.from_wkb(df["geometry"].values), crs=4326)
        if "subtype" in g:
            g = g[g["subtype"] == "region"]
        if "class" in g:
            g = g[g["class"] == "land"]
        g = g[g.contains(Point(*TIANANMEN))]
        if g.empty:
            raise RuntimeError("Overture returned no Beijing region; pass --boundary")
    geom = g.to_crs(EPSG).geometry.union_all()
    return geom


def outline_points(geom, step=500.0):
    pts = []
    for poly in getattr(geom, "geoms", [geom]):
        ring = poly.exterior
        n = max(int(ring.length // step), 8)
        pts += [ring.interpolate(i / n, normalized=True).coords[0] for i in range(n)]
    return np.array(pts)


def apply(params, P, c):
    sx, sy, th, tx, ty = params
    u = (P[:, 0] - c[0]) * sx
    v = -(P[:, 1] - c[1]) * sy
    return np.column_stack([u * np.cos(th) - v * np.sin(th) + tx,
                            u * np.sin(th) + v * np.cos(th) + ty])


def fit(sil, geom):
    edge = sil & ~ndi.binary_erosion(sil)
    rr, cc = np.nonzero(edge)
    P = np.column_stack([cc, rr]).astype(float)[::7]
    c = np.array([np.nonzero(sil)[1].mean(), np.nonzero(sil)[0].mean()])
    B = outline_points(geom)
    tb = cKDTree(B)
    minx, miny, maxx, maxy = geom.bounds
    wpx = np.ptp(np.nonzero(sil)[1])
    hpx = np.ptp(np.nonzero(sil)[0])
    s0x, s0y = (maxx - minx) / wpx, (maxy - miny) / hpx
    x0 = np.array([s0x, s0y, 0.0, geom.centroid.x, geom.centroid.y])

    def loss(p):
        Q = apply(p, P, c)
        return tb.query(Q)[0].mean() + cKDTree(Q).query(B)[0].mean()

    best = x0
    for _ in range(3):  # repeat Powell to polish
        best = minimize(loss, best, method="Powell",
                        options={"xtol": 1e-3, "ftol": 1e-6, "maxiter": 4000}).x
    return best, c, loss(best) / 2


def fit_bbox(sil):
    """Fallback when no boundary is available: fit the silhouette to Beijing's known
    extent (lon 115.42-117.51, lat 39.44-41.06). Typically within ~2 km at the core."""
    to_utm = Transformer.from_crs(4326, EPSG, always_xy=True)
    ys, xs = np.nonzero(sil)
    c = np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2])
    x_w, _ = to_utm.transform(115.42, 40.25)
    x_e, _ = to_utm.transform(117.51, 40.25)
    _, y_s = to_utm.transform(116.465, 39.44)
    _, y_n = to_utm.transform(116.465, 41.06)
    tx, ty = to_utm.transform(116.465, 40.25)
    params = np.array([(x_e - x_w) / np.ptp(xs), (y_n - y_s) / np.ptp(ys), 0.0, tx, ty])
    return params, c, float("nan")


def to_grid(grade, params, c, transform, shape, crs):
    rows, cols = np.indices(shape)
    X, Y = rasterio.transform.xy(transform, rows.ravel(), cols.ravel(), offset="center")
    sx, sy, th, tx, ty = params
    dx, dy = np.array(X) - tx, np.array(Y) - ty
    u = dx * np.cos(th) + dy * np.sin(th)
    v = -dx * np.sin(th) + dy * np.cos(th)
    px = np.rint(u / sx + c[0]).astype(int)
    py = np.rint(-v / sy + c[1]).astype(int)
    ok = (px >= 0) & (px < grade.shape[1]) & (py >= 0) & (py < grade.shape[0])
    out = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    out[ok] = grade[py[ok], px[ok]]
    return out.reshape(shape)


def make_grid(like):
    if like:
        with rasterio.open(like) as r:
            return r.transform, (r.height, r.width), r.crs
    import math
    minx, miny, maxx, maxy = gpd.GeoSeries([box(*BBOX)], crs=4326).to_crs(EPSG).total_bounds
    minx, miny = math.floor(minx / RES) * RES, math.floor(miny / RES) * RES
    maxx, maxy = math.ceil(maxx / RES) * RES, math.ceil(maxy / RES) * RES
    shape = (int((maxy - miny) / RES), int((maxx - minx) / RES))
    return from_origin(minx, maxy, RES, RES), shape, rasterio.crs.CRS.from_epsg(EPSG)


def save(path, arr, dtype, nodata, transform, crs, tags):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype=dtype, crs=crs, transform=transform,
                       nodata=nodata, compress="deflate") as dst:
        dst.write(arr.astype(dtype), 1)
        dst.update_tags(**tags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--boundary", help="Beijing boundary file (GeoJSON/SHP); default: Overture")
    ap.add_argument("--like", help="existing GeoTIFF whose grid to copy")
    args = ap.parse_args()

    transform, shape, crs = make_grid(args.like)
    try:
        geom = beijing_boundary(args.boundary)
    except Exception as e:  # no network / unexpected Overture schema
        print(f"WARNING: no Beijing boundary ({e}); falling back to the bounding-box fit")
        geom = None
    os.makedirs(OUT, exist_ok=True)
    to_ll = Transformer.from_crs(EPSG, 4326, always_xy=True)

    for use, page in PAGES.items():
        print(f"--- {use} (PDF page {page})")
        img = crop_frame(render_page(args.pdf, page))
        grade, sil = classify(img)
        Image.fromarray((LEGEND[np.clip(grade, 1, 12) - 1] * (grade > 0)[..., None]).astype(np.uint8)
                        ).save(f"beijing_grades_debug_{use}.png")
        params, c, err = fit(sil, geom) if geom is not None else fit_bbox(sil)
        print(f"boundary fit error: {err:.0f} m mean outline distance "
              f"(sx={params[0]:.1f}, sy={params[1]:.1f} m/px, rot={np.degrees(params[2]):.2f} deg)")
        if geom is not None and err > 1500:
            print("WARNING: poor boundary fit; check beijing_grades_debug_*.png or pass --boundary")

        # QA: where does the grade-1 core land?
        ys, xs = np.nonzero(grade == 1)
        q = apply(params, np.array([[xs.mean(), ys.mean()]]), c)[0]
        lon, lat = to_ll.transform(*q)
        d = np.hypot(*(np.array(Transformer.from_crs(4326, EPSG, always_xy=True).transform(*TIANANMEN))
                       - q)) / 1000
        print(f"grade-1 centroid -> ({lon:.4f}, {lat:.4f}), {d:.1f} km from Tiananmen "
              "(expect < 4 km)")

        g = to_grid(grade, params, c, transform, shape, crs)
        price = np.full(g.shape, NODATA, dtype="float32")
        for k, p in enumerate(PRICES[use], start=1):
            price[g == k] = p
        tags = {"source": "Beijing benchmark land price update (2021 baseline), grade map digitized",
                "units": "CNY per m2 of floor area (louMian shudi jia)",
                "base_date": "2021-01-01", "land_use": use,
                "accuracy": "APPROXIMATE: grade level, ~1-2 km positional error"}
        save(os.path.join(OUT, f"beijing_landprice_{use}_100m.tif"), price, "float32", NODATA,
             transform, crs, tags)
        save(os.path.join(OUT, f"beijing_grade_{use}_100m.tif"), g, "uint8", 0, transform, crs, tags)
        print("saved", os.path.join(OUT, f"beijing_landprice_{use}_100m.tif"))


if __name__ == "__main__":
    main()
