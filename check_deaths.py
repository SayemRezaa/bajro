"""Replay two days in April 2026 when lightning killed people. Would a warning have come?

Places and times are from Dhaka Tribune reports 408738 and 408999. Only deaths with a stated
time and a place on our map. Map positions are upazila centres, times are what the paper
printed, so both are approximate. Too few cases to measure accuracy: this is a sanity check.
"""
import json
from datetime import datetime, timedelta

import joblib
import numpy as np
import torch

from bajro.dataset import STORM_K, load, question
from bajro.ground import cell_over
from bajro.model import StormNet
from bajro.thunder import features

EVENTS = [("Atwari", 26.30, 88.46, "2026-04-26 08:00", 1), ("Gabtali", 24.88, 89.45, "2026-04-26 12:00", 1),
          ("Pirganj", 25.86, 88.36, "2026-04-26 14:00", 1), ("Tarash", 24.43, 89.37, "2026-04-26 15:30", 1),
          ("Sundarganj", 25.56, 89.51, "2026-04-26 16:30", 3), ("Raiganj", 24.50, 89.53, "2026-04-26 17:00", 1),
          ("Singra", 24.50, 89.14, "2026-04-26 17:00", 1), ("Rajbari", 23.76, 89.65, "2026-04-29 06:30", 1),
          ("Tarakanda", 24.87, 90.40, "2026-04-29 07:00", 1), ("Taraganj", 25.78, 89.02, "2026-04-29 11:00", 1)]

if __name__ == "__main__":
    frames, times = load(2026)
    net = StormNet()
    net.load_state_dict(torch.load("bajro/stormnet.pt"))
    net.eval()
    level = json.load(open("results.json"))["levels"]["stormnet"]
    t = joblib.load("bajro/thunder.joblib")
    t["model"].n_jobs = 1
    out = []
    for name, lat, lon, when, killed in EVENTS:
        utc = np.datetime64(datetime.fromisoformat(when) - timedelta(hours=6), "m")
        end = int(np.searchsorted(times, utc, "right")) - 1
        r, c = cell_over(lat, lon)
        track = []
        for i in range(end - 12, end + 1):  # four hours before
            if np.isnan(frames[i - 3:i + 1]).any():
                track.append("?")
                continue
            with torch.no_grad():
                ch = torch.sigmoid(net(torch.from_numpy(question(frames, i))[None]))[0].numpy()
            hour = times[i].astype(object).hour + times[i].astype(object).minute / 60
            th = t["model"].predict_proba(features(frames[i - 3:i + 1], ch, hour)[:, r, c][None])[0, 1]
            mark = "O" if frames[i][r, c] < STORM_K else "A" if ch[2, r, c] >= level else "."
            track.append(mark + ("t" if th >= t["level"] else "-"))
        out.append(dict(place=name, time=when, killed=killed, track=" ".join(track)))
        print(f"{name:11s}{when}  {' '.join(track)}")
    print("O storm overhead, A arrival warning, . nothing; t thunder warning. One mark per 20 minutes.")
    json.dump(out, open("results_deaths.json", "w"), indent=1)
