"""Beijing and Shanghai 100 m population density (people/km^2) from the WorldPop
China constrained population-count raster (chn_ppp_2020_constrained.tif).

Counts per ~92 m (3 arcsec) pixel are converted to density and reprojected to a
true 100 m grid in local UTM, one GeoTIFF per city, same format as the other cities.

Constrained rasters only hold values on populated pixels; empty pixels are nodata.
Those are treated as zero population, so the 100 m averages are not inflated.

Requires: pip install rasterio numpy
Usage:    python extract_popdensity.py [path/to/chn_ppp_2020_constrained.tif]
"""
import os
import sys

import numpy as np
import rasterio
from rasterio.transform import array_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.windows import from_bounds

SRC = sys.argv[1] if len(sys.argv) > 1 else "chn_ppp_2020_constrained.tif"
OUT = "geotiffs_100m"
NODATA = -9999.0

# name: ((west, south, east, north), UTM EPSG) -- same extents as the other layers
CITIES = {
    "beijing":  ((115.40, 39.40, 117.50, 41.10), 32650),
    "shanghai": ((120.85, 30.65, 122.05, 31.90), 32651),
}

os.makedirs(OUT, exist_ok=True)

with rasterio.open(SRC) as src:
    for city, (bbox, epsg) in CITIES.items():
        win = from_bounds(*bbox, transform=src.transform).round_offsets().round_lengths()
        count = src.read(1, window=win, boundless=True, fill_value=src.nodata).astype("float64")
        tf = src.window_transform(win)
        h, w = count.shape

        # nodata / negative / NaN -> zero people
        bad = ~np.isfinite(count) | (count < 0)
        if src.nodata is not None:
            bad |= count == src.nodata
        count[bad] = 0.0

        # people per pixel -> people/km^2 using per-row pixel area
        lats = tf.f + (np.arange(h) + 0.5) * tf.e
        res = abs(tf.a)
        area = (res * 111.320 * np.cos(np.radians(lats))) * (abs(tf.e) * 110.574)
        dens = (count / area[:, None]).astype("float32")

        # reproject to a 100 m UTM grid
        dst_crs = f"EPSG:{epsg}"
        dtf, dw, dh = calculate_default_transform(
            src.crs, dst_crs, w, h, *array_bounds(h, w, tf), resolution=100)
        out = np.full((dh, dw), NODATA, dtype="float32")
        reproject(dens, out, src_transform=tf, src_crs=src.crs,
                  dst_transform=dtf, dst_crs=dst_crs, dst_nodata=NODATA,
                  resampling=Resampling.average)

        path = os.path.join(OUT, f"{city}_popdensity_100m_2020.tif")
        with rasterio.open(path, "w", driver="GTiff", height=dh, width=dw, count=1,
                           dtype="float32", crs=dst_crs, transform=dtf,
                           nodata=NODATA, compress="deflate") as dst:
            dst.write(out, 1)
        total = (np.where(out == NODATA, 0, out)).sum() * 0.01
        print(f"Saved {path} {out.shape}, ~{total / 1e6:.1f} million people")
