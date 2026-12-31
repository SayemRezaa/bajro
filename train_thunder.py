"""Learn thunder from airport reports in 2023 and 2024, then test once on 2025."""
import json

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from bajro.dataset import load, question, usable
from bajro.ground import STATIONS, cell_over, thunder
from bajro.model import StormNet
from bajro.thunder import NAMES, features

HOUR = np.timedelta64(60, "m")


def cases(year):
    """One row per airport and image, only when there was no thunder in the past hour."""
    net = StormNet()
    net.load_state_dict(torch.load("bajro/stormnet.pt"))
    net.eval()
    frames, times = load(year)
    airports = [(cell_over(lat, lon), thunder(name, year)) for name, (_, lat, lon) in STATIONS.items()]
    airports = [(cell, r.index.values.astype("datetime64[m]"), r.values.astype(bool)) for cell, r in airports]
    x, y = [], []
    for i in usable(frames):
        now, facts = times[i], None
        for (r, c), when, heard in airports:
            past, after = (when > now - HOUR) & (when <= now), (when > now) & (when <= now + HOUR)
            if not past.any() or not after.any() or heard[past].any():
                continue
            if facts is None:
                with torch.no_grad():
                    chance = torch.sigmoid(net(torch.from_numpy(question(frames, i))[None]))[0].numpy()
                facts = features(frames[i - 3:i + 1], chance, now.astype(object).hour + now.astype(object).minute / 60)
            x.append(facts[:, r, c])
            y.append(heard[after].any())
    return np.array(x), np.array(y)


def forest():
    return RandomForestClassifier(200, min_samples_leaf=20, max_features=0.3, n_jobs=4, random_state=0)


if __name__ == "__main__":
    (x1, y1), (x2, y2), (x3, y3) = cases(2023), cases(2024), cases(2025)
    # Alarm level: each year is scored by a forest that never saw it. Alarm on 10% of the time.
    unseen = np.r_[forest().fit(x2, y2).predict_proba(x1)[:, 1], forest().fit(x1, y1).predict_proba(x2)[:, 1]]
    level = float(np.quantile(unseen, 0.9))
    model = forest().fit(np.r_[x1, x2], np.r_[y1, y2])
    joblib.dump({"model": model, "level": level}, "bajro/thunder.joblib", compress=3)
    p = model.predict_proba(x3)[:, 1]
    on, move = p >= level, NAMES.index("storm_distance_moved")
    result = dict(year=2025, cases=len(y3), thunder_hours=int(y3.sum()), level=round(level, 4),
                  caught=round(float((on & y3).sum() / y3.sum()), 3),
                  false_alarms=round(float((on & ~y3).sum() / on.sum()), 3),
                  alarm_on_share=round(float(on.mean()), 3),
                  ranking=round(float(average_precision_score(y3, p)), 3),
                  ranking_motion_rule=round(float(average_precision_score(y3, x3[:, move])), 3),
                  ranking_by_luck=round(float(y3.mean()), 3))
    json.dump(result, open("results_thunder.json", "w"), indent=1)
    print(json.dumps(result, indent=1))
