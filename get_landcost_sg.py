"""Singapore statutory land value (SLA Land Betterment Charge rates) -> 100 m GeoTIFFs.

Joins the LBC rates table (PDF from SLA) to the 118 geographical sector polygons
(URA sector map on data.gov.sg) and rasterizes one GeoTIFF per use group.

Requires: pip install geopandas rasterio requests numpy   (pdfplumber only if using a PDF)

Usage:
  python sg_landcost.py [rates_URL_or_file] [--groups A B2] [--like popdensity.tif]
"""
import argparse
import html as ihtml
import math
import os
import re
import time

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import box

DATASET_ID = "d_9b76a25cbbec977b10830c2ee7cdbb4d"  # URA sector map (data.gov.sg)
RATES_URL = "https://www.sla.gov.sg/news/press-release/revision-of-land-betterment-charge-rates-from-1-september-2026/"
GROUPS = ["A", "B1", "B2", "C", "D", "E", "F", "G", "H"]
BBOX = (103.60, 1.15, 104.10, 1.48)  # same extent as the other layers
CRS = "EPSG:32648"                   # UTM 48N, same as the density rasters
RES = 100
NODATA = -9999.0
OUT = "landcost"


def fetch_sectors():
    api = f"https://api-open.data.gov.sg/v1/public/api/datasets/{DATASET_ID}/poll-download"
    for _ in range(10):
        data = requests.get(api, timeout=60).json().get("data", {})
        if data.get("url"):
            return gpd.read_file(data["url"])
        time.sleep(3)
    raise RuntimeError("data.gov.sg did not return a download URL")


ROW = re.compile(r"(?<![\d$,])(\d{1,3})((?:\s+(?:\$[\d,]+|-)){9})(?![\d,])")


def load_text(src):
    """Text of the rates table from a URL (HTML page or PDF) or a local file."""
    if src.startswith("http"):
        r = requests.get(src, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        raw = r.content
    else:
        with open(src, "rb") as f:
            raw = f.read()
    if raw.startswith(b"%PDF"):
        import io
        import pdfplumber
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages)
    html = raw.decode("utf-8", errors="ignore")
    return ihtml.unescape(re.sub(r"<[^>]+>", " ", html))


def parse_rates(src):
    rates = {}
    for m in ROW.finditer(load_text(src)):
        toks = m.group(2).split()
        vals = [None if t == "-" else float(t.replace("$", "").replace(",", ""))
                for t in toks]
        rates[int(m.group(1))] = dict(zip(GROUPS, vals))
    if len(rates) != 118:
        raise RuntimeError(f"Parsed {len(rates)} sectors, expected 118; check the source")
    return rates


def make_grid(like):
    if like:
        with rasterio.open(like) as r:
            return r.transform, (r.height, r.width), r.crs
    minx, miny, maxx, maxy = gpd.GeoSeries([box(*BBOX)], crs=4326).to_crs(CRS).total_bounds
    minx, miny = math.floor(minx / RES) * RES, math.floor(miny / RES) * RES
    maxx, maxy = math.ceil(maxx / RES) * RES, math.ceil(maxy / RES) * RES
    shape = (int((maxy - miny) / RES), int((maxx - minx) / RES))
    return from_origin(minx, maxy, RES, RES), shape, rasterio.crs.CRS.from_string(CRS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rates", nargs="?", default=RATES_URL,
                    help="LBC rates page/PDF (URL or file); default: SLA Sep 2026 release")
    ap.add_argument("--groups", nargs="+", default=["A", "B2"], choices=GROUPS)
    ap.add_argument("--like", help="existing GeoTIFF whose grid to copy")
    args = ap.parse_args()

    rates = parse_rates(args.rates)
    print(f"Parsed rates for {len(rates)} sectors (expected 118)")
    sectors = fetch_sectors()
    sectors["sector"] = sectors["DC_SECT_ID"].astype(int)
    print(f"Sector polygons: {sectors['sector'].nunique()} unique sectors")

    transform, shape, crs = make_grid(args.like)
    sectors = sectors.to_crs(crs)
    os.makedirs(OUT, exist_ok=True)

    for g in args.groups:
        shapes = [(geom, rates[s][g]) for geom, s in zip(sectors.geometry, sectors["sector"])
                  if s in rates and rates[s][g] is not None]
        arr = rasterize(shapes, out_shape=shape, transform=transform,
                        fill=NODATA, dtype="float32")
        path = os.path.join(OUT, f"singapore_LBC_{g}_100m.tif")
        with rasterio.open(path, "w", driver="GTiff", height=shape[0], width=shape[1],
                           count=1, dtype="float32", crs=crs, transform=transform,
                           nodata=NODATA, compress="deflate") as dst:
            dst.write(arr, 1)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
