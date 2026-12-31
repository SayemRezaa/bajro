"""Test on seasons the model never saw. Alarm levels are fixed on 2024 first."""
import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve

from bajro.baselines import distance_score, motion_score
from bajro.dataset import answer, clear_now, load, question, usable
from bajro.ground import STATIONS, cell_over, thunder
from bajro.model import StormNet

torch.set_num_threads(4)
net = StormNet()
net.load_state_dict(torch.load("bajro/stormnet.pt"))
net.eval()
METHODS = ["distance", "motion", "stormnet"]


def forecast(frames, idx):
    out = {m: [] for m in METHODS}
    with torch.no_grad():
        for k in range(0, len(idx), 32):
            q = torch.from_numpy(np.stack([question(frames, i) for i in idx[k:k + 32]]))
            out["stormnet"].append(torch.sigmoid(net(q)[:, 2]).numpy())
    for i in idx:
        out["distance"].append(distance_score(frames[i])[None])
        out["motion"].append(motion_score(frames[i - 1], frames[i])[None])
    return {m: np.concatenate(v) for m, v in out.items()}


def best_level(y, s):
    p, r, t = precision_recall_curve(y, s)
    csi = 1 / (1 / np.maximum(p, 1e-9) + 1 / np.maximum(r, 1e-9) - 1)
    return float(t[csi[:-1].argmax()])


def grade(y, s, level):
    on = s >= level
    hit, false, miss = (on & y).sum(), (on & ~y).sum(), (~on & y).sum()
    return dict(caught=round(hit / (hit + miss), 3), false_alarms=round(false / max(hit + false, 1), 3),
                csi=round(hit / (hit + false + miss), 3), ranking=round(average_precision_score(y, s), 3),
                events=int(y.sum()), cases=int(len(y)))


def airport_cases(year, times, idx, maps):
    """At each airport with no thunder in the past hour: is thunder reported in the next hour?"""
    y, s = [], {m: [] for m in METHODS}
    hour = np.timedelta64(60, "m")
    for name, (_, lat, lon) in STATIONS.items():
        rep = thunder(name, year)
        rt, rv = rep.index.values.astype("datetime64[m]"), rep.values.astype(bool)
        r, c = cell_over(lat, lon)
        for k, i in enumerate(idx):
            now = times[i]
            past, nxt = (rt > now - hour) & (rt <= now), (rt > now) & (rt <= now + hour)
            if not past.any() or not nxt.any() or rv[past].any():
                continue
            y.append(rv[nxt].any())
            for m in METHODS:
                s[m].append(maps[m][k, r, c])
    return np.array(y), {m: np.array(v) for m, v in s.items()}


if __name__ == "__main__":
    levels, ground_levels, results = {}, {}, {}
    for year in (2024, 2025, 2026):
        frames, times = load(year)
        idx = usable(frames)[::2]
        maps = forecast(frames, idx)
        keep = np.stack([clear_now(frames, i) for i in idx])
        truth = np.stack([answer(frames, i)[2] for i in idx])
        keep[:, np.arange(keep.shape[1]) % 3 > 0] = False  # every third row is plenty
        y = truth[keep]
        res = {"cloud": {}, "airport_thunder": {}}
        for m in METHODS:
            s = maps[m][keep]
            if year == 2024:
                levels[m] = best_level(y, s)
            res["cloud"][m] = grade(y, s, levels[m])
        if year < 2026:  # public airport file has no 2026 data yet
            y, s = airport_cases(year, times, idx, maps)
            for m in METHODS:
                if year == 2024:
                    ground_levels[m] = best_level(y, s[m])
                res["airport_thunder"][m] = grade(y, s[m], ground_levels[m])
        results[year] = res
        print(year, json.dumps(res, indent=1), flush=True)
    results["levels"], results["ground_levels"] = levels, ground_levels
    json.dump(results, open("results.json", "w"), indent=1)
