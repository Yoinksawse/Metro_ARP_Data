"""Overture Maps Places -> one CSV per city (id, name, lat, lng, confidence).
Requires: pip install overturemaps pandas shapely pyarrow
"""
import os
import pandas as pd
import shapely
from overturemaps import core

# name: (west, south, east, north) -- same extents as the population rasters
CITIES = {
    "hong_kong": (113.83, 22.15, 114.45, 22.57),
    "singapore": (103.60, 1.15, 104.10, 1.48),
    "tokyo":     (139.30, 35.45, 140.05, 35.95),
    "shanghai":  (120.85, 30.65, 122.05, 31.90),
    "beijing":   (115.40, 39.40, 117.50, 41.10),
}

OUT = "overture_pois"
os.makedirs(OUT, exist_ok=True)

for city, bbox in CITIES.items():
    print(f"Fetching {city}...")
    table = core.record_batch_reader("place", bbox).read_all()
    df = table.select(["id", "names", "confidence", "geometry"]).to_pandas()

    geom = shapely.from_wkb(df["geometry"].values)
    out = pd.DataFrame({
        "id": df["id"],
        "name": df["names"].map(lambda n: n.get("primary") if isinstance(n, dict) else None),
        "lat": shapely.get_y(geom),
        "lng": shapely.get_x(geom),
        "confidence": df["confidence"],
    })

    path = os.path.join(OUT, f"{city}_pois.csv")
    out.to_csv(path, index=False, encoding="utf-8")
    print(f"Saved {path} ({len(out)} POIs)")
