import numpy as np
import torch

from bajro.baselines import distance_score, motion_score
from bajro.dataset import STORM_K, answer, clear_now, question, usable
from bajro.ground import cell_over
from bajro.himawari import LATS, LONS, pixel_of
from bajro.model import StormNet


def sky(n=10, size=(104, 160)):
    return np.full((n, *size), 290.0, np.float32)


def test_answer_only_looks_forward_and_accumulates():
    f = sky()
    f[5, 10, 10] = 200  # storm at step 5 only
    assert answer(f, 4)[:, 10, 10].tolist() == [True, True, True]
    assert answer(f, 3)[:, 10, 10].tolist() == [False, True, True]
    assert not answer(f, 5)[:, 10, 10].any()


def test_question_never_contains_the_future():
    f = sky()
    f[5:] = 200
    assert (question(f, 4) == question(sky(), 4)).all()


def test_missing_images_are_skipped():
    f = sky(12)
    f[6] = np.nan
    assert usable(f).tolist() == []
    assert usable(sky(12)).tolist() == list(range(3, 9))


def test_moving_storm_is_seen_coming():
    before, now = sky(1)[0], sky(1)[0]
    y, x = np.mgrid[:104, :160]
    before[(y - 50) ** 2 + (x - 40) ** 2 < 200] = 200
    now[(y - 50) ** 2 + (x - 46) ** 2 < 200] = 200
    ahead, behind = (50, 78), (50, 14)
    assert abs(distance_score(now)[ahead] - distance_score(now)[behind]) < 6
    assert motion_score(before, now)[ahead] > motion_score(before, now)[behind] + 20


def test_satellite_geometry():
    # The point straight below the satellite is the middle of the full image
    col, line = pixel_of(0.0, 140.7, 140.7, 20466275, 20466275, 2750.5, 2750.5, 42164.0, 6378.137, 6356.7523)
    assert abs(col - 2750.5) < 1e-6 and abs(line - 2750.5) < 1e-6


def test_tall_clouds_look_shifted_away_from_the_satellite():
    r, c = cell_over(24.0, 90.0)
    assert LONS[c] < 90.0 and LATS[r] > 24.0


def test_model_output_shape():
    assert StormNet()(torch.zeros(2, 4, 104, 160)).shape == (2, 3, 104, 160)


def test_clear_now():
    f = sky()
    f[4, 0, 0] = STORM_K - 1
    assert not clear_now(f, 4)[0, 0] and clear_now(f, 4)[0, 1]
