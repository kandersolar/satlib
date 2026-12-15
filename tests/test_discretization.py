import pytest
import satlib
import numpy as np
import pandas as pd


@pytest.fixture
def psbt():
    psza = np.linspace(-90, 90, 1000)
    bt = satlib.backtracking.backtrack_psbt(psza, gcr=0.5, allowed_shade_fractions=[0, 0.5], max_angle=60)
    theta = np.where(np.isnan(bt), psza, bt)
    return pd.Series(theta, psza)


@pytest.mark.parametrize("how,tol",
                         [("lead", 2), ("lag", 2), ("center", 1), ("shallower", 2)])
def test_discretize_angle(psbt, how, tol):
    disc = satlib.discretization.discretize_angle(psbt, interval=2, how=how)
    assert np.all(np.abs(disc - psbt) <= tol)

    # steps are all (near-) integer multiples of the interval
    diff = np.diff(disc)
    assert np.all(np.abs(diff % 2) < 1e-10)

    # check relationship to input
    is_steeper = np.abs(disc) > np.abs(psbt)
    # lead/lag/center should be roughly 50-50 whether disc is steeper or shallower
    frac = np.mean(is_steeper)
    is_decreasing = psbt.diff() < 0
    is_decreasing.iloc[0] = True  # override first NaN
    is_increasing = psbt.diff() > 0
    is_increasing.iloc[0] = False  # override first NaN
    if how == "lead":
        # less when decreasing, greater when increasing
        assert (disc <= psbt)[is_decreasing].mean() > 0.95
        assert (disc >= psbt)[is_increasing].mean() > 0.95
        assert (0.3 < frac) and (frac < 0.7)
    elif how == "lag":
        # greater when decreasing, less when increasing
        assert (disc >= psbt)[is_decreasing].mean() > 0.95
        assert (disc <= psbt)[is_increasing].mean() > 0.95
        assert (0.3 < frac) and (frac < 0.7)
    elif how == "center":
        # mix of greater/less
        assert 0.48 < (disc >= psbt)[is_decreasing].mean() < 0.52
        assert 0.48 < (disc <= psbt)[is_increasing].mean() < 0.52
        assert (0.3 < frac) and (frac < 0.7)
    elif how == "shallower":
        # always closer to zero
        assert np.all(np.abs(disc) <= np.abs(psbt))


@pytest.mark.parametrize('how', ['lead', 'lag', 'center', 'shallower'])
def test_discretize_angle_types(psbt, how):
    # Series
    out = satlib.discretization.discretize_angle(psbt, interval=2, how=how)
    assert isinstance(out, pd.Series)
    pd.testing.assert_index_equal(psbt.index, out.index)

    # array
    out = satlib.discretization.discretize_angle(psbt.values, interval=2, how=how)
    assert isinstance(out, np.ndarray)

    # float (not supported)
    #out = satlib.discretization.discretize_angle(50.1, interval=2)
    #assert isinstance(out, float)
    #assert out == 50.0
