"""Turn seasons of satellite images into questions and answers for the model.

Question: the last hour of images (4 frames, 20 minutes apart).
Answer: for every 5 km square, does a storm cloud arrive within 20, 40 or 60 minutes?
"""
import numpy as np

STORM_K = 221.0  # cloud top colder than -52 C: a common cut-off for deep storm clouds
HISTORY = 4
LEADS = 3


def load(year, folder="data"):
    d = np.load(f"{folder}/{year}.npz")
    return d["frames"].astype(np.float32), d["times"]


def usable(frames):
    """Start indexes where all 4 past and 3 future images exist."""
    ok = ~np.isnan(frames).any(axis=(1, 2))
    return np.array([i for i in range(HISTORY - 1, len(frames) - LEADS)
                     if ok[i - HISTORY + 1:i + LEADS + 1].all()])


def question(frames, i):
    return (frames[i - HISTORY + 1:i + 1] - 260.0) / 30.0


def answer(frames, i):
    storm = frames[i + 1:i + LEADS + 1] < STORM_K
    return np.maximum.accumulate(storm, axis=0)  # arrived by 20, 40, 60 minutes


def clear_now(frames, i):
    """Only judge places with no storm overhead yet. Those are the useful warnings."""
    return frames[i] >= STORM_K
