"""WorldPop 2020 population (~100 m, 3 arcsec) -> people/km^2, reprojected to a
true 100 m x 100 m local-UTM grid, one GeoTIFF per city.
Requires: pip install rasterio numpy
"""
import os
import urllib.request
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.transform import array_bounds
from rasterio.warp import calculate_default_transform, reproject, Resampling

BASE = "https://data.worldpop.org/GIS/Population/Global_2000_2020/2020"
NODATA = -9999.0

# name: (ISO3, (west, south, east, north), UTM EPSG)
CITIES = {
    "hong_kong": ("HKG", (113.83, 22.15, 114.45, 22.57), 32650),
    "singapore": ("SGP", (103.60, 1.15, 104.10, 1.48), 32648),
    "tokyo":     ("JPN", (139.30, 35.45, 140.05, 35.95), 32654),
    "shanghai":  ("CHN", (120.85, 30.65, 122.05, 31.90), 32651),
    "beijing":   ("CHN", (115.40, 39.40, 117.50, 41.10), 32650),
}

OUT = "geotiffs_100m"
CACHE = "worldpop_cache"
os.makedirs(OUT, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)


def fetch(iso):
    """Download the national raster once (server has no range support)."""
    local = os.path.join(CACHE, f"{iso.lower()}_ppp_2020.tif")
    if not os.path.exists(local):
        print(f"Downloading {iso} (large file, one-time)...")
        urllib.request.urlretrieve(f"{BASE}/{iso}/{iso.lower()}_ppp_2020.tif", local + ".part")
        os.replace(local + ".part", local)
    return local


if True:
    for city, (iso, bbox, epsg) in CITIES.items():
        url = fetch(iso)
        with rasterio.open(url) as src:
            win = from_bounds(*bbox, transform=src.transform).round_offsets().round_lengths()
            count = src.read(1, window=win).astype("float64")
            tf = src.window_transform(win)
            crs = src.crs
            nod = src.nodata
        h, w = count.shape
        valid = (count != nod) & np.isfinite(count) & (count >= 0)

        # people per pixel -> people/km^2 using per-row pixel area
        lats = tf.f + (np.arange(h) + 0.5) * tf.e
        res = abs(tf.a)
        area = (res * 111.320 * np.cos(np.radians(lats))) * (abs(tf.e) * 110.574)
        dens = np.where(valid, count / area[:, None], NODATA).astype("float32")

        # reproject to 100 m UTM grid
        dst_crs = f"EPSG:{epsg}"
        dtf, dw, dh = calculate_default_transform(
            crs, dst_crs, w, h, *array_bounds(h, w, tf), resolution=100)
        out = np.full((dh, dw), NODATA, dtype="float32")
        reproject(dens, out, src_transform=tf, src_crs=crs, src_nodata=NODATA,
                  dst_transform=dtf, dst_crs=dst_crs, dst_nodata=NODATA,
                  resampling=Resampling.average)

        path = os.path.join(OUT, f"{city}_popdensity_100m_2020.tif")
        with rasterio.open(path, "w", driver="GTiff", height=dh, width=dw, count=1,
                           dtype="float32", crs=dst_crs, transform=dtf,
                           nodata=NODATA, compress="deflate") as dst:
            dst.write(out, 1)
        print(f"Saved {path} {out.shape}")
