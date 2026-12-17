# dem.py: makes the terrain of clouds 2026 from Copernicus GLO-30: data/matterhorn.dem, 25 km
# around the Matterhorn at 25 m, under the simulation's box, and data/alps.dem, 150 km around
# it at 150 m, the land drawn beyond.
#
# Copernicus DEM GLO-30 (ESA, 1 arcsecond, heights above the EGM2008 geoid) is read from its
# public AWS bucket, the tiles a grid needs mosaicked, and resampled bilinearly on a square grid
# of an azimuthal equidistant projection centred on the summit: x points east, y north, both in
# metres. The fine grid is wide enough for the simulation's 15 km box to be turned to any wind
# direction about a centre near the summit.
#
# File layout, little-endian: b"DEM1", u32 n, f32 spacing (m), f32 lat0, f32 lon0 (degrees),
# then n*n u16 heights in decimetres, row-major with y (north) outer, x (east) inner,
# the first sample at (x, y) = (-(n-1)/2, -(n-1)/2) * spacing.
#
# Run: uv run --with numpy --with tifffile --with imagecodecs --with pyproj tools/dem.py
import math
import struct
import urllib.request
from pathlib import Path

import numpy as np
import pyproj
import tifffile

LAT0, LON0 = 45.976389, 7.658333  # the Matterhorn's summit, 4478 m
GRIDS = [("matterhorn", 1000, 25.0), ("alps", 1000, 150.0)]  # name, samples a side, spacing (m)
URL = "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{0}_DEM/Copernicus_DSM_COG_10_{0}_DEM.tif"

here = Path(__file__).resolve().parent
cache = here.parent / "target" / "dem"
cache.mkdir(parents=True, exist_ok=True)


def tile(lat, lon):
    name = f"N{lat:02d}_00_E{lon:03d}_00"
    path = cache / f"{name}.tif"
    if not path.exists():
        urllib.request.urlretrieve(URL.format(name), path)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        geokeys = page.tags["GeoKeyDirectoryTag"].value
        assert (1025, 0, 1, 2) == tuple(geokeys[8:12]), "expected RasterPixelIsPoint"
        sx, sy, _ = page.tags["ModelPixelScaleTag"].value
        _, _, _, lon0, lat0, _ = page.tags["ModelTiepointTag"].value
        return page.asarray().astype(np.float64), lon0, lat0, sx, sy


def mosaic(lats, lons):
    # Pixel-is-point tiles: row 0 lies on a tile's north edge, column 0 on its west edge, and
    # the south and east edges belong to the next tiles, so stacking them gives one grid.
    rows = []
    for lat in sorted(lats, reverse=True):
        parts = [tile(lat, lon) for lon in sorted(lons)]
        assert all(p[2] == parts[0][2] and p[3] == parts[0][3] and p[4] == parts[0][4] for p in parts)
        rows.append((np.hstack([p[0] for p in parts]), parts[0]))
    z = np.vstack([r[0] for r in rows])
    _, lon0, lat0, sx, sy = rows[0][1]
    return z, lon0, lat0, sx, sy


def sample(lat, lon):
    lats = range(math.floor(lat.min()), math.floor(lat.max()) + 1)
    lons = range(math.floor(lon.min()), math.floor(lon.max()) + 1)
    z, lon0, lat0, dlon, dlat = mosaic(lats, lons)
    c = (lon - lon0) / dlon
    r = (lat0 - lat) / dlat
    assert c.min() >= 0 and c.max() < z.shape[1] - 1 and r.min() >= 0 and r.max() < z.shape[0] - 1, "grid leaves the tiles"
    c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
    fc, fr = c - c0, r - r0
    return ((1 - fr) * ((1 - fc) * z[r0, c0] + fc * z[r0, c0 + 1])
            + fr * ((1 - fc) * z[r0 + 1, c0] + fc * z[r0 + 1, c0 + 1]))


aeqd = pyproj.Proj(proj="aeqd", lat_0=LAT0, lon_0=LON0, ellps="WGS84")
for name, n, spacing in GRIDS:
    axis = (np.arange(n) - (n - 1) / 2) * spacing
    x, y = np.meshgrid(axis, axis)
    lon, lat = aeqd(x, y, inverse=True)
    h = sample(lat, lon)
    print(f"{name}: heights {h.min():.0f} .. {h.max():.0f} m, centre sample {h[n // 2, n // 2]:.0f} m")
    dm = np.clip(np.round(h * 10), 0, 65535).astype("<u2")
    out = here.parent / "data" / f"{name}.dem"
    with open(out, "wb") as f:
        f.write(b"DEM1" + struct.pack("<Ifff", n, spacing, LAT0, LON0) + dm.tobytes())
    print(f"wrote {out}, {out.stat().st_size} bytes")
