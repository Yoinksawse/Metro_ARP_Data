"""Clip WorldPop 1km population-density GeoTIFFs (people/km^2, 2020) for five cities.
Requires: pip install rasterio
"""
import os
import rasterio
from rasterio.windows import from_bounds

BASE = "https://data.worldpop.org/GIS/Population_Density/Global_2000_2020_1km/2020"

# name: (country ISO3, (west, south, east, north))
CITIES = {
    "hong_kong": ("HKG", (113.83, 22.15, 114.45, 22.57)),
    "singapore": ("SGP", (103.60, 1.15, 104.10, 1.48)),
    "tokyo":     ("JPN", (139.30, 35.45, 140.05, 35.95)),
    "shanghai":  ("CHN", (120.85, 30.65, 122.05, 31.90)),
    "beijing":   ("CHN", (115.40, 39.40, 117.50, 41.10)),
}

OUT = "geotiffs"
os.makedirs(OUT, exist_ok=True)

env = rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                   CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")
with env:
    for city, (iso, bbox) in CITIES.items():
        url = f"/vsicurl/{BASE}/{iso}/{iso.lower()}_pd_2020_1km.tif"
        with rasterio.open(url) as src:
            win = from_bounds(*bbox, transform=src.transform).round_offsets().round_lengths()
            data = src.read(1, window=win)
            profile = src.profile.copy()
            profile.update(height=data.shape[0], width=data.shape[1],
                           transform=src.window_transform(win),
                           compress="deflate", tiled=False)
        path = os.path.join(OUT, f"{city}_popdensity_2020.tif")
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(data, 1)
        print(f"Saved {path} {data.shape}")
