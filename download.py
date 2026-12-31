"""Download one storm season (April and May) of satellite images, one every 20 minutes.

    python download.py 2026
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta

import numpy as np

from bajro.himawari import LATS, LONS, fetch


def try_fetch(t):
    for _ in range(3):
        try:
            return fetch(t).astype(np.float16)
        except Exception:
            pass
    return np.full((len(LATS), len(LONS)), np.nan, np.float16)  # image missing


if __name__ == "__main__":
    year = int(sys.argv[1])
    start = datetime(year, 4, 1)
    times = [start + timedelta(minutes=20 * i) for i in range(61 * 72)]
    with ProcessPoolExecutor(6) as pool:
        frames = np.stack(list(pool.map(try_fetch, times, chunksize=8)))
    np.savez_compressed(f"data/{year}.npz", frames=frames, times=np.array(times, "datetime64[m]"))
    print(year, frames.shape, "missing:", int(np.isnan(frames[:, 0, 0]).sum()))
