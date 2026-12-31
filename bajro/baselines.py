"""Two simple forecasts with no learning. The model must beat these to be worth using."""
import cv2
import numpy as np

from .dataset import STORM_K


def distance_score(now):
    """'A storm is close.' Score is higher when the nearest storm cloud is nearer (km)."""
    far = (now >= STORM_K).astype(np.uint8)
    if far.all():
        return np.full(now.shape, -999.0, np.float32)
    return -cv2.distanceTransform(far, cv2.DIST_L2, 5) * 5.3


def motion_score(before, now, steps=3):
    """Slide the clouds along their recent movement for an hour, then measure distance."""
    a, b = (np.clip((300 - f) * 2.2, 0, 255).astype(np.uint8) for f in (before, now))
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 5, 7, 1.5, 0)
    y, x = np.mgrid[:now.shape[0], :now.shape[1]].astype(np.float32)
    best = distance_score(now)
    for k in range(1, steps + 1):
        moved = cv2.remap(now, x - k * flow[..., 0], y - k * flow[..., 1],
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        best = np.maximum(best, distance_score(moved))
    return best
