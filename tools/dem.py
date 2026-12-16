# dem.py: makes data/matterhorn.dem, the terrain of clouds 2026, from Copernicus GLO-30.
#
# Copernicus DEM GLO-30 (ESA, 1 arcsecond, heights above the EGM2008 geoid) is read from its
# public AWS bucket, its two tiles around the Matterhorn mosaicked, and resampled bilinearly on
# a square grid of an azimuthal equidistant projection centred on the summit: x points east,
# y north, both in metres. The grid is wide enough for the simulation's 15 km box to be turned
# to any wind direction about a centre near the summit.
#
# File layout, little-endian: b"DEM1", u32 n, f32 spacing (m), f32 lat0, f32 lon0 (degrees),
# then n*n u16 heights in decimetres, row-major with y (north) outer, x (east) inner,
# the first sample at (x, y) = (-(n-1)/2, -(n-1)/2) * spacing.
#
# Run: uv run --with numpy --with tifffile --with imagecodecs --with pyproj tools/dem.py
import struct
import urllib.request
from pathlib import Path

import numpy as np
import pyproj
import tifffile

LAT0, LON0 = 45.976389, 7.658333  # the Matterhorn's summit, 4478 m
N, SPACING = 1000, 25.0  # 25 km square around it
TILES = ["N45_00_E007_00", "N46_00_E007_00"]
URL = "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{0}_DEM/Copernicus_DSM_COG_10_{0}_DEM.tif"

here = Path(__file__).resolve().parent
cache = here.parent / "target" / "dem"
cache.mkdir(parents=True, exist_ok=True)


def tile(name):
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


def mosaic():
    # Pixel-is-point tiles: row 0 lies on the tile's north edge and the south edge belongs
    # to the next tile, so stacking them north to south gives one regular grid.
    parts = sorted((tile(name) for name in TILES), key=lambda t: -t[2])
    z = np.vstack([p[0] for p in parts])
    _, lon0, lat0, sx, sy = parts[0]
    assert all(p[1] == lon0 and p[3] == sx and p[4] == sy for p in parts)
    return z, lon0, lat0, sx, sy


def sample(lat, lon):
    z, lon0, lat0, dlon, dlat = mosaic()
    c = (lon - lon0) / dlon
    r = (lat0 - lat) / dlat
    assert c.min() >= 0 and c.max() < z.shape[1] - 1 and r.min() >= 0 and r.max() < z.shape[0] - 1, "grid leaves the tiles"
    c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
    fc, fr = c - c0, r - r0
    return ((1 - fr) * ((1 - fc) * z[r0, c0] + fc * z[r0, c0 + 1])
            + fr * ((1 - fc) * z[r0 + 1, c0] + fc * z[r0 + 1, c0 + 1]))


aeqd = pyproj.Proj(proj="aeqd", lat_0=LAT0, lon_0=LON0, ellps="WGS84")
axis = (np.arange(N) - (N - 1) / 2) * SPACING
x, y = np.meshgrid(axis, axis)
lon, lat = aeqd(x, y, inverse=True)
h = sample(lat, lon)
print(f"heights {h.min():.0f} .. {h.max():.0f} m, summit sample {h[N // 2, N // 2]:.0f} m")
dm = np.clip(np.round(h * 10), 0, 65535).astype("<u2")
out = here.parent / "data" / "matterhorn.dem"
with open(out, "wb") as f:
    f.write(b"DEM1" + struct.pack("<Ifff", N, SPACING, LAT0, LON0) + dm.tobytes())
print(f"wrote {out}, {out.stat().st_size} bytes")
