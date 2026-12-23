import numpy as np
import pytest

from src.monitoring.drift import psi


def test_psi_identical():
    assert psi([1, 1, 2], [1, 1, 2]) == pytest.approx(0)


def test_psi_shift_and_tails():
    assert psi(np.arange(100), np.arange(100) + 500) > 0
    assert psi([0] * 20, [1] * 10) > 0
    assert np.isfinite(psi([0] * 20, [1] * 10))


@pytest.mark.parametrize("bad", [[], [float("nan")], [np.inf]])
def test_psi_bad_values(bad):
    with pytest.raises(ValueError):
        psi([1, 2], bad)
