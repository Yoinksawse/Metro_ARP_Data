"""Land price points -> 100 m GeoTIFF (IDW in log space).

Tokyo : downloads MLIT 地価公示 (Land Price Public Notice, JPY/m^2) automatically.
Others: pass your own points file with --points (CSV or GeoJSON/SHP).

Requires: pip install geopandas rasterio scipy numpy pandas requests

Examples:
  python landcost_points.py --city tokyo --like geotiffs_100m/tokyo_popdensity_100m_2020.tif
  python landcost_points.py --city shanghai --points sh_land.csv --lat-col lat --lng-col lng --price-col price
"""
import argparse
import io
import math
import os
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.transform import from_origin
from scipy.spatial import cKDTree
from shapely.geometry import box

RES = 100
NODATA = -9999.0
OUT = "landcost"

# city: (bbox west,south,east,north, UTM EPSG) -- same extents as the other layers
CITIES = {
    "tokyo":     ((139.30, 35.45, 140.05, 35.95), 32654),
    "hong_kong": ((113.83, 22.15, 114.45, 22.57), 32650),
    "shanghai":  ((120.85, 30.65, 122.05, 31.90), 32651),
    "beijing":   ((115.40, 39.40, 117.50, 41.10), 32650),
}


def download_tokyo(year):
    yy = str(year)[-2:]
    url = f"https://nlftp.mlit.go.jp/ksj/gml/data/L01/L01-{yy}/L01-{yy}_13_GML.zip"
    print(f"Downloading {url}")
    r = requests.get(url, timeout=300, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    folder = os.path.join("mlit_cache", f"L01-{yy}_13")
    zipfile.ZipFile(io.BytesIO(r.content)).extractall(folder)
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(".geojson"):
                return os.path.join(root, f)
        for f in files:
            if f.lower().endswith(".shp"):
                return os.path.join(root, f)
    raise RuntimeError("No GeoJSON/SHP found in the downloaded zip")


def pick_price_col(gdf, forced=None):
    if forced:
        return forced
    cands = []
    for c in gdf.columns:
        if c == "geometry":
            continue
        s = pd.to_numeric(gdf[c], errors="coerce")
        if s.notna().mean() > 0.95 and 5e4 < s.median() < 5e6:
            cands.append((s.median(), c))
    print("Candidate price columns (median):", [(c, int(m)) for m, c in sorted(cands)])
    if not cands:
        raise RuntimeError("Could not find a price column; pass --price-col")
    return max(cands)[1]


def make_grid(bbox, epsg, like):
    if like:
        with rasterio.open(like) as r:
            return r.transform, (r.height, r.width), r.crs
    minx, miny, maxx, maxy = gpd.GeoSeries([box(*bbox)], crs=4326).to_crs(epsg).total_bounds
    minx, miny = math.floor(minx / RES) * RES, math.floor(miny / RES) * RES
    maxx, maxy = math.ceil(maxx / RES) * RES, math.ceil(maxy / RES) * RES
    shape = (int((maxy - miny) / RES), int((maxx - minx) / RES))
    return from_origin(minx, maxy, RES, RES), shape, rasterio.crs.CRS.from_epsg(epsg)


def idw(xy, values, transform, shape, k, max_dist):
    rows, cols = np.indices(shape)
    cx, cy = rasterio.transform.xy(transform, rows.ravel(), cols.ravel(), offset="center")
    grid = np.column_stack([cx, cy])
    tree = cKDTree(xy)
    k = min(k, len(xy))
    d, i = tree.query(grid, k=k)
    d, i = d.reshape(-1, k), i.reshape(-1, k)
    w = 1.0 / np.maximum(d, 1.0) ** 2
    est = np.exp((w * np.log(values)[i]).sum(1) / w.sum(1))
    est[d[:, 0] > max_dist] = NODATA
    return est.reshape(shape).astype("float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=CITIES)
    ap.add_argument("--points", help="CSV / GeoJSON / SHP of land price points")
    ap.add_argument("--lat-col", default="lat")
    ap.add_argument("--lng-col", default="lng")
    ap.add_argument("--price-col")
    ap.add_argument("--year", type=int, default=2026, help="Tokyo 地価公示 year")
    ap.add_argument("--like", help="existing GeoTIFF whose grid to copy")
    ap.add_argument("--k", type=int, default=8, help="IDW neighbours")
    ap.add_argument("--max-dist", type=float, default=3000, help="mask cells farther than this (m)")
    args = ap.parse_args()

    bbox, epsg = CITIES[args.city]
    src = args.points
    if not src:
        if args.city != "tokyo":
            raise SystemExit("Only Tokyo downloads automatically; pass --points for this city")
        src = download_tokyo(args.year)

    if src.lower().endswith(".csv"):
        df = pd.read_csv(src)
        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[args.lng_col], df[args.lat_col]),
                               crs=4326)
    else:
        gdf = gpd.read_file(src)
        if gdf.crs is None:
            gdf = gdf.set_crs(4326)
        gdf = gdf.to_crs(4326)

    gdf = gdf.cx[bbox[0]:bbox[2], bbox[1]:bbox[3]]
    col = pick_price_col(gdf, args.price_col)
    gdf["price"] = pd.to_numeric(gdf[col], errors="coerce")
    gdf = gdf[gdf["price"] > 0].dropna(subset=["price"])
    print(f"Using column '{col}': {len(gdf)} points inside the extent")

    transform, shape, crs = make_grid(bbox, epsg, args.like)
    gdf = gdf.to_crs(crs)
    xy = np.column_stack([gdf.geometry.x, gdf.geometry.y])
    arr = idw(xy, gdf["price"].to_numpy(dtype=float), transform, shape, args.k, args.max_dist)

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{args.city}_landprice_100m.tif")
    with rasterio.open(path, "w", driver="GTiff", height=shape[0], width=shape[1], count=1,
                       dtype="float32", crs=crs, transform=transform, nodata=NODATA,
                       compress="deflate") as dst:
        dst.write(arr, 1)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
