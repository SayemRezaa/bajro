"""Second step: from storm clouds to thunder on the ground.

A cold cloud is not always a thunderstorm, so this step learns from real thunder reports
at four airports. It reads simple facts around a place and gives the chance of thunder
in the next hour.
"""
import cv2
import numpy as np

from .baselines import distance_score, motion_score

NAMES = ["temp_now", "coldest_35km", "coldest_75km", "coldest_150km", "average_75km",
         "cooling_20min_35km", "cooling_60min_35km", "cooling_60min_75km", "roughness_35km",
         "arrive_20", "arrive_40", "arrive_60", "arrive_60_near", "storm_distance",
         "storm_distance_moved", "hour_sin", "hour_cos"]


def _coldest(f, size):
    return cv2.erode(f, np.ones((size, size), np.uint8))


def features(past, chance, hour_utc):
    """past: the 4 images in kelvin. chance: StormNet's 3 maps. Returns facts x rows x columns."""
    now = past[3]
    mean = cv2.blur(now, (7, 7))
    c35 = [_coldest(f, 7) for f in past]
    c75 = [_coldest(f, 15) for f in past]
    angle = 2 * np.pi * hour_utc / 24
    return np.stack([
        now, c35[3], c75[3], _coldest(now, 29), cv2.blur(now, (15, 15)),
        c35[3] - c35[2], c35[3] - c35[0], c75[3] - c75[0],
        np.sqrt(np.maximum(cv2.blur(now * now, (7, 7)) - mean * mean, 0)),
        chance[0], chance[1], chance[2], cv2.dilate(chance[2], np.ones((7, 7), np.uint8)),
        distance_score(now), motion_score(past[2], now),
        np.full(now.shape, np.sin(angle)), np.full(now.shape, np.cos(angle)),
    ]).astype(np.float32)
