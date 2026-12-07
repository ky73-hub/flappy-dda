"""Statistics helpers used by scripts/phase4_report.py."""

import math
import importlib.util

import numpy as np
import pandas as pd
import pytest

from flappy_dda.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location("phase4_report", REPO_ROOT / "scripts" / "phase4_report.py")
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)


def test_permutation_p_exact_values():
    assert report.permutation_p([1, 2, 3], [1, 2, 3]) == 1.0
    # Perfectly separated 5 vs 5: only the two extreme relabelings are as extreme -> 2 / C(10, 5).
    assert report.permutation_p([10, 11, 12, 13, 14], [0, 1, 2, 3, 4]) == pytest.approx(2 / math.comb(10, 5))


def test_permutation_p_is_symmetric():
    a, b = [3.0, 5.0, 4.0, 9.0], [1.0, 2.0, 6.0]
    assert report.permutation_p(a, b) == pytest.approx(report.permutation_p(b, a))


def test_ci95_matches_t_interval():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    mean, sd, half = report.ci95(x)
    assert mean == 3.0 and sd == pytest.approx(x.std(ddof=1))
    assert half == pytest.approx(2.776 * sd / math.sqrt(5))


def test_frames_to_reach_uses_rolling_mean():
    ev = pd.DataFrame({"step": [0, 25, 50, 75, 100], "medium_mean_pipes": [0, 20, 0, 20, 20]})
    # Rolling means (smooth=2) are nan, 10, 10, 10, 20.
    assert report.frames_to_reach(ev, "medium_mean_pipes", 10, smooth=2) == 25
    assert report.frames_to_reach(ev, "medium_mean_pipes", 20, smooth=2) == 100
    assert math.isnan(report.frames_to_reach(ev, "medium_mean_pipes", 30, smooth=2))
