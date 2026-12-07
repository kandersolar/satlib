import numpy as np
import pandas as pd
import pytest

from satlib.diffusetracking.antonanzas import (
    BRL_COEFFICIENTS,
    _BRL_model_2010,
    _apparentsolartime,
    _decomposition_from_DHIfrac,
)


def test_BRL_model_2010_value():
    # check that BRL model output matches manually-calculated result
    # NOTE: this would need to be adjusted if coefficients are changed!
    times = pd.date_range("2020-06-01 11:00", periods=3, freq="1h", tz="Etc/GMT+5")
    ghi = pd.Series(500.0, index=times)
    ghi_extra = pd.Series(1000.0, index=times)
    ast = pd.Series(12.0, index=times)
    solar_zenith = pd.Series(30.0, index=times)

    out = _BRL_model_2010(times, ghi, ghi_extra, ast, solar_zenith)
    # if:
    # kt = 0.5 
    # ast = 12.0
    # elevation = 60
    # daily_kt = kt = 0.5
    # phi = kt = 0.5

    # plug into equation:
    # z = -5.38 +
    # 6.63 * 0.5 = 3.315
    # 0.006 * 12 = 0.072
    # -0.007 * 60 = -0.42
    # 1.75 * 0.5 = 0.875
    # 1.31 * 0.5 = 0.655
    # = -0.883

    # plug into fraction:
    # d = 1.0 / (1.0 + np.exp(z)) = 1.0 / (1.0 + np.exp(-0.883)) = 1.0 / (1.0 + 0.413) = 0.707
    expected = pd.Series(0.707, index=times)
    pd.testing.assert_series_equal(out, expected, atol=1e-3, rtol=0)

def test_BRL_model_2010_range():
    #ensure that BRL model output is always between 0 and 1
    times = pd.date_range("2020-06-01 05:00", periods=5, freq="1h", tz="Etc/GMT+5")
    # list of cases:
    # night, low sun, midday, GHI > ETR, night
    ghi = pd.Series([0.0, 50.0, 500.0, 1100.0, 0.0], index=times)
    ghi_extra = pd.Series([0.0, 100.0, 800.0, 1000.0, 0.0], index=times)
    ast = pd.Series([5.0, 6.0, 7.0, 8.0, 9.0], index=times)
    solar_zenith = pd.Series([100.0, 85.0, 40.0, 30.0, 100.0], index=times)

    out = _BRL_model_2010(times, ghi, ghi_extra, ast, solar_zenith)

    assert out.between(0, 1).all()