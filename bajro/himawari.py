"""Read Himawari-9 infrared images (band 13, 10.4 microns) from NOAA's free bucket.

The value we keep is brightness temperature in kelvin. High storm clouds are very
cold, so a low number means a tall storm.
"""
import bz2
import struct
import urllib.request

import numpy as np

BUCKET = "https://noaa-himawari9.s3.amazonaws.com"
# Our map: Bangladesh north of 22.3 N and the area storms come from, in 0.05 degree steps (about 5 km)
LATS = np.arange(27.5, 22.3, -0.05)
LONS = np.arange(85.5, 93.5, 0.05)
SEGMENT = 3  # the full disk is cut in 10 strips; strip 3 holds our whole map


def url(t):
    return (f"{BUCKET}/AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/"
            f"HS_H09_{t:%Y%m%d_%H%M}_B13_FLDK_R20_S{SEGMENT:02d}10.DAT.bz2")


def pixel_of(lat, lon, sub_lon, cfac, lfac, coff, loff, rs, req, rpol):
    """Which image column and line sees this point on the ground (CGMS standard)."""
    lat, dlon = np.radians(lat), np.radians(lon - sub_lon)
    c_lat = np.arctan((rpol / req) ** 2 * np.tan(lat))
    r = rpol / np.sqrt(1 - (1 - (rpol / req) ** 2) * np.cos(c_lat) ** 2)
    x = rs - r * np.cos(c_lat) * np.cos(dlon)
    y = -r * np.cos(c_lat) * np.sin(dlon)
    z = r * np.sin(c_lat)
    ax = np.degrees(np.arctan(-y / x))
    ay = np.degrees(np.arcsin(-z / np.sqrt(x**2 + y**2 + z**2)))
    return coff + ax * cfac / 65536, loff + ay * lfac / 65536


def decode(raw):
    """Turn one Himawari Standard Data file into temperatures on our map."""
    pos, blocks = 0, {}
    for _ in range(11):
        number, length = struct.unpack_from("<BH", raw, pos)
        blocks[number] = pos + 3
        pos += length
    ncol, nline = struct.unpack_from("<HH", raw, blocks[2] + 2)
    proj = struct.unpack_from("<dIIffddd", raw, blocks[3])
    first_line = struct.unpack_from("<H", raw, blocks[7] + 2)[0]
    _, wavelength, _, bad, outside, gain, const, c0, c1, c2 = struct.unpack_from("<HdHHHddddd", raw, blocks[5])

    counts = np.frombuffer(raw, "<u2", ncol * nline, pos).reshape(nline, ncol)
    lon, lat = np.meshgrid(LONS, LATS)
    col, line = pixel_of(lat, lon, *proj)
    light, planck, boltz = 2.99792458e8, 6.62606957e-34, 1.3806488e-23
    c = counts[np.rint(line - first_line).astype(int), np.rint(col - 1).astype(int)]
    radiance = np.maximum(c * gain + const, 1e-3) * 1e6  # per metre of wavelength
    w = wavelength * 1e-6
    te = planck * light / (boltz * w * np.log(2 * planck * light**2 / (w**5 * radiance) + 1))
    temp = c0 + c1 * te + c2 * te**2
    temp[(c == bad) | (c == outside)] = np.nan
    return temp.astype(np.float32)


def fetch(t):
    with urllib.request.urlopen(url(t), timeout=60) as r:
        return decode(bz2.decompress(r.read()))
