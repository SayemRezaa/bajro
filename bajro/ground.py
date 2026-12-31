"""Ground truth that does not come from the satellite: thunder reported at airports."""
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .himawari import LATS, LONS

STATIONS = {"Dhaka": ("41922", 23.843, 90.398), "Agartala": ("42724", 23.887, 91.240),
            "Guwahati": ("42410", 26.106, 91.586), "Kolkata": ("42809", 22.655, 88.447)}
CLOUD_HEIGHT_KM = 13.0


def cell_over(lat, lon):
    """The satellite sees Bangladesh at a slant, so a tall cloud looks shifted to the
    west-north-west of the ground it covers. This returns the map square to read."""
    d = np.radians(lon - 140.7)
    la = np.radians(lat)
    cos_g = np.cos(la) * np.cos(d)
    g = np.arccos(cos_g)
    zenith = np.arctan2(np.sin(g), cos_g - 6378.0 / 42164.0)
    toward = np.arctan2(np.sin(-d), -np.sin(la) * np.cos(d))  # bearing to the satellite
    shift = CLOUD_HEIGHT_KM * np.tan(zenith)
    lat2 = lat - shift * np.cos(toward) / 111.0
    lon2 = lon - shift * np.sin(toward) / (111.0 * np.cos(la))
    return int(np.abs(LATS - lat2).argmin()), int(np.abs(LONS - lon2).argmin())


def thunder(station, year, folder="data/ground"):
    """Every airport report in April and May, and whether it says thunder."""
    code = STATIONS[station][0]
    path = Path(folder) / f"{year}_{code}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve("https://noaa-global-hourly-pds.s3.amazonaws.com/"
                                   f"{year}/{code}099999.csv", path)
    d = pd.read_csv(path, low_memory=False)
    d = d[d.REPORT_TYPE.isin(["FM-15", "FM-16"])]
    t = pd.to_datetime(d.DATE)
    ts = d.REM.astype(str).str.contains(r"(?:METAR|SPECI).*\s[-+]?(?:VC)?TS")
    out = pd.DataFrame({"time": t, "thunder": ts})
    return out[out.time.dt.month.isin([4, 5])].groupby("time").thunder.max()
