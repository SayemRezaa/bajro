"""Live warning for a place, from the newest satellite images.

    python now.py 24.87 91.40
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import torch

from bajro.dataset import STORM_K, question
from bajro.ground import cell_over
from bajro.himawari import LATS, LONS, fetch
from bajro.model import StormNet


def newest():
    """Images appear about 15 minutes after they are taken, so step back until 4 exist."""
    t = datetime.now(timezone.utc).replace(tzinfo=None, second=0, microsecond=0)
    t -= timedelta(minutes=t.minute % 10)
    for back in range(1, 19):
        end = t - timedelta(minutes=10 * back)
        try:
            with ThreadPoolExecutor(4) as pool:
                return end, np.stack(list(pool.map(fetch, [end - timedelta(minutes=20 * k) for k in (3, 2, 1, 0)])))
        except Exception:
            continue
    raise SystemExit("No recent satellite images found.")


if __name__ == "__main__":
    lat, lon = float(sys.argv[1]), float(sys.argv[2])
    if not (LATS[-1] <= lat <= LATS[0] and LONS[0] + 0.5 <= lon <= LONS[-1]):
        raise SystemExit("This place is outside the map (22.35 to 27.5 N, 86 to 93.4 E).")
    end, frames = newest()
    net = StormNet()
    net.load_state_dict(torch.load("bajro/stormnet.pt"))
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(torch.from_numpy(question(frames, 3))[None]))[0].numpy()
    r, c = cell_over(lat, lon)
    print(f"Image taken {end + timedelta(hours=6):%d %b %H:%M} Bangladesh time")
    if frames[-1][r, c] < STORM_K:
        print("A storm cloud is overhead now. Stay indoors.")
    else:
        for k, m in enumerate((20, 40, 60)):
            print(f"Chance a storm cloud arrives within {m} minutes: {p[k, r, c]:.0%}")
