import numpy as np
import pandas as pd
import pytest
import pvlib

from satlib.diffusetracking.antonanzas import (
    BRL_COEFFICIENTS,
    _BRL_model_2010,
    _apparentsolartime,
    _decomposition_from_DHIfrac,
    _effective_ghi,
    _muneer_overcast_diffuse,
    Antonanzas2018_POAcalc,
    _Antonanzas2018_model1_calculation,
    Antonanzas2018_model1,
    Antonanzas2018_model2
)


def test_BRL_model_2010_value():
    # check that BRL model output matches expected value
    # NOTE: this would need to be adjusted if default BRL coefficients are changed
    times = pd.date_range("2020-06-01 11:00", periods=3, freq="1h", tz="Etc/GMT+5")
    ghi = pd.Series(500.0, index=times)
    ghi_extra = pd.Series(1000.0, index=times)
    ast = pd.Series(12.0, index=times)
    solar_zenith = pd.Series(30.0, index=times)

    out = _BRL_model_2010(times, ghi, ghi_extra, ast, solar_zenith)
    # if: kt = 0.5, ast = 12.0, elevation = 60, daily_kt = kt = 0.5, phi = kt = 0.5
    # (eq.10, exponent):
    # z = -5.38 +
    # 6.63 * 0.5 = 3.315
    # 0.006 * 12 = 0.072
    # -0.007 * 60 = -0.42
    # 1.75 * 0.5 = 0.875
    # 1.31 * 0.5 = 0.655
    # = -0.883

    # (eq.10):
    # d = 1.0 / (1.0 + np.exp(z)) = 1.0 / (1.0 + np.exp(-0.883)) = 1.0 / (1.0 + 0.413) = 0.707
    expected = pd.Series(0.707, index=times)
    pd.testing.assert_series_equal(out, expected, atol=1e-3, rtol=0)

def test_BRL_model_2010_range():
    #check that BRL model output is always between 0 and 1
    times = pd.date_range("2020-06-01 05:00", periods=5, freq="1h", tz="Etc/GMT+5")
    # test the following: night, low sun, midday, GHI > ETR, night
    ghi = pd.Series([0.0, 50.0, 500.0, 1100.0, 0.0], index=times)
    ghi_extra = pd.Series([0.0, 100.0, 800.0, 1000.0, 0.0], index=times)
    ast = pd.Series([5.0, 6.0, 7.0, 8.0, 9.0], index=times)
    solar_zenith = pd.Series([100.0, 85.0, 40.0, 30.0, 100.0], index=times)

    out = _BRL_model_2010(times, ghi, ghi_extra, ast, solar_zenith)

    assert out.between(0, 1).all()


def test_apparentsolartime_value():
    #check the AST result against an expected value
    times = pd.DatetimeIndex(["2020-06-01 12:00"], tz="Etc/GMT+5")
    out = _apparentsolartime(times, lon=-80, eqn_of_time=8) #5 degrees west, -20 min
    # 12:00 - 20 min + 8 min = 11:48 = 11.8 h
    expected = pd.Series([11.8], index=times)
    pd.testing.assert_series_equal(out, expected)

def test_apparentsolartime_midnight():
    #check that the case where apparent solar time crosses midnight is handled
    times = pd.DatetimeIndex(["2020-06-01 00:00"], tz="Etc/GMT+5")

    out = _apparentsolartime(times, lon=-80, eqn_of_time=0)
    # 00:00 - 20 min = 23:40
    expected = pd.Series([24 - 1/3], index=times)
    pd.testing.assert_series_equal(out, expected)


def test_decomposition_from_DHIfrac_value():
    # check decomposition against an expected value
    d = pd.Series([0.4])
    solar_zenith = pd.Series([60.0])
    ghi = pd.Series([500.0])

    dhi, dni = _decomposition_from_DHIfrac(d, solar_zenith, ghi)

    # dhi = 0.4 * 500 = 200
    # dni = (500 - 200) / cos(60) = 300 / 0.5 = 600
    pd.testing.assert_series_equal(dhi, pd.Series([200.0]))
    pd.testing.assert_series_equal(dni, pd.Series([600.0]))

def test_decomposition_from_DHIfrac_high_zenith():
    #check decomposition at high zenith angle where DNI should = 0
    d = pd.Series([0.5])
    solar_zenith = pd.Series([89.0])
    ghi = pd.Series([20.0])

    dhi, dni = _decomposition_from_DHIfrac(d, solar_zenith, ghi)

    pd.testing.assert_series_equal(dhi, pd.Series([10.0]))
    pd.testing.assert_series_equal(dni, pd.Series([0.0]))

def test_effective_ghi_value():
    #check effective ghi value: sunny, overcast
    ghi = pd.Series([500.0,100.0])
    dhi = pd.Series([200.0,100.0])
    dni = pd.Series([600.0,0.0])
    solar_zenith = pd.Series([60.0,60.0])
    dni_extra = pd.Series([1364.0,1364.0])

    out = _effective_ghi(ghi, dhi, dni, solar_zenith, dni_extra)

    #test sunny case (kt >0.3) uses direct iam, cloudy case (kt<0.3 uses diffuse iam)
    pd.testing.assert_series_equal(out, pd.Series([474.9224,94.6065]))

def test_muneer_overcast_diffuse_value():
    #check diffuse-only muneer calculation returns expected values
    surface_tilt = np.array([0.0,45.0, 90.0])

    out = _muneer_overcast_diffuse(surface_tilt, dhi=100.0)

    # 0:  T = 1
    # 45: T = 0.853553 + 0.25227*(0.707107 - 0.555360 - 0.460076) = 0.775771
    # 90: T = 0.5 + 0.25227*(1 - pi/2) = 0.356005
    expected = np.array([100.0, 77.57712, 35.60052])
    np.testing.assert_allclose(out, expected, rtol=1e-6)

def test_compare_AntonanzasPOA_0tilt_effective_ghi():
    # Antonanzas effective POA and effective GHI should be equal when module tilt = 0
    surface_tilt = np.array([0.0, 0.0])
    surface_azimuth = np.array([180.0, 180.0])
    solar_zenith = np.array([60.0, 60.0])
    solar_azimuth = np.array([180.0, 180.0])
    ghi = np.array([500.0, 100.0])
    dhi = np.array([200.0, 100.0])
    dni = np.array([600.0, 0.0])
    dni_extra = np.array([1364.0, 1364.0])
    gcr = 0.5

    poa = Antonanzas2018_POAcalc(surface_tilt, surface_azimuth, solar_zenith, solar_azimuth,
        ghi, dhi, dni, dni_extra, gcr)
    ghi_eff = _effective_ghi(ghi, dhi, dni, solar_zenith, dni_extra)

    np.testing.assert_allclose(poa, ghi_eff)


def test_AntonanzasPOA_tilted_value():
    #check Antonanzas POA method returns expected values
    surface_tilt = np.array([45.0,45.0])
    surface_azimuth = np.array([180.0,180.0])
    solar_zenith = np.array([60.0,60.0])
    solar_azimuth = np.array([180.0,180.0])
    ghi = np.array([100.0,400.0])
    dhi = np.array([100.0,100.0])
    dni = np.array([0.0,600.0])
    dni_extra = np.array([1364.0,1364.0])

    poa = Antonanzas2018_POAcalc(
        surface_tilt, surface_azimuth, solar_zenith, solar_azimuth,
        ghi, dhi, dni, dni_extra, 0.5,albedo=0.24,a_r =0.17)
    # overcast
        # diffuse: [77.57712 (see previous) - 2.30021 (shaded) ] * 0.952198 (diffuse IAM) = 71.6786
        # ground: 100*0.24*(1 - cos(45))/2 * 0.870906 (IAM) = 3.0610
    # sunny
        # direct: 600*cos(15) * 0.999379 (IAM) = 579.1959
        # diffuse: (Muneer 2004 function) * 0.999379 (direct IAM)= 140.3642
        # ground: 400*0.24*(1 - cos(45))/2 * 0.870906 (IAM) = 12.2440
    np.testing.assert_allclose(poa, np.array([74.73954, 731.80406]), rtol=1e-5)

def test_Antonanzas_model1_calculation_persistence():
    # 4 min of GHI > POA, less than 5 min persistence
    times = pd.date_range("2020-06-01 12:00", periods=12, freq="1min", tz="Etc/GMT+5")
    tracker_theta_ref = pd.Series(30.0, index=times)
    poa_eff = pd.Series(500.0, index=times)
    # 2 "sunny" mins, 4 "cloudy" mins, 6 "sunny" mins
    ghi_eff = pd.Series([400.0]*2 + [600.0]*4 + [400.0]*6, index=times)

    out = _Antonanzas2018_model1_calculation(tracker_theta_ref, poa_eff, ghi_eff, times)
    #check that the module didn't stow flat
    pd.testing.assert_series_equal(out, tracker_theta_ref)


def test_Antonanzas_model1_calculation_transitions():
    # check that antonanzas model 1 goes to 0 tilt after 5 mins of GHI >POA
    # check that antonanzas model 1 goes back to reference tilt after 5 mins of POA >GHI
    times = pd.date_range("2020-06-01 12:00", periods=18, freq="1min", tz="Etc/GMT+5")
    tracker_theta_ref = pd.Series(30.0, index=times)
    poa_eff = pd.Series(500.0, index=times)
    # 2 "sunny" mins, 7 "cloudy" mins, 9 "sunny" mins
    ghi_eff = pd.Series([400.0]*2 + [600.0]*7 + [400.0]*9, index=times)

    out = _Antonanzas2018_model1_calculation(tracker_theta_ref, poa_eff, ghi_eff, times,tracker_speed = 18.3,persistence_min = 5)

    # t = 0-6, beta = reference
        # t = 7 mins (6th "cloudy min"), tracker moves towards 0
        # t = 7 min, 18.3 degree/min, beta = 30-18.3=11.7
    # t = 8-13, beta = 0 
        # t = 14 mins (6th "sunny min"), tracker moves towards reference
        # t = 14 min, 18.3 degree/min, beta = 0+18.3=18.3
    # t = 15-17 min, beta = reference
    expected = pd.Series([30.0]*7 + [11.7] + [0.0]*6 + [18.3] + [30.0]*3, index=times)
    pd.testing.assert_series_equal(out, expected)


def test_Antonanzas_model1_cloudy():
    #check that Antonanzas model 1 goes to 0 tilt when cloudy
    times = pd.date_range("2020-06-01 16:00", periods=10, freq="1min", tz="Etc/GMT+5")
    tracker_theta_ref = pd.Series(45.0, index=times)
    surface_tilt = pd.Series(45.0, index=times)
    surface_azimuth = pd.Series(180.0, index=times)
    solar_zenith = pd.Series(60.0, index=times)
    solar_azimuth = pd.Series(180.0, index=times)
    ghi = pd.Series(100.0, index=times)
    dhi = pd.Series(100.0, index=times)
    dni = pd.Series(0.0, index=times)
    dni_extra = pd.Series(1364.0, index=times)

    out = Antonanzas2018_model1(
        times, tracker_theta_ref, surface_tilt, surface_azimuth,
        solar_zenith, solar_azimuth, ghi, dhi, dni, dni_extra, gcr=0.5,tracker_speed = 18.3,persistence_min = 5)

    # after 5 minutes of GHI > POA, stow tracker for the rest of the period
    expected = pd.Series([45.0]*5 + [26.7, 8.4] + [0.0]*3, index=times)
    pd.testing.assert_series_equal(out, expected)


def test_Antonanzas_model1_sunny():
    # check that Antonanzas model 1 remains tracking when sunny
    times = pd.date_range("2020-06-01 16:00", periods=10, freq="1min", tz="Etc/GMT+5")
    tracker_theta_ref = pd.Series(45.0, index=times)
    surface_tilt = pd.Series(45.0, index=times)
    surface_azimuth = pd.Series(180.0, index=times)
    solar_zenith = pd.Series(60.0, index=times)
    solar_azimuth = pd.Series(180.0, index=times)
    ghi = pd.Series(400.0, index=times)
    dhi = pd.Series(100.0, index=times)
    dni = pd.Series(600.0, index=times)
    dni_extra = pd.Series(1364.0, index=times)

    out = Antonanzas2018_model1(
        times, tracker_theta_ref, surface_tilt, surface_azimuth,
        solar_zenith, solar_azimuth, ghi, dhi, dni, dni_extra, gcr=0.5,tracker_speed = 18.3,persistence_min = 5)

    # tracker angle should match reference tracker angle
    pd.testing.assert_series_equal(out, tracker_theta_ref)


def test_Antonanzas_model2_clear_day():
    # sunny day forecast, trackers should not stow
    lat, lon = 45.0, -75.0
    times = pd.date_range("2020-06-21 00:00", periods=144, freq="10min", tz="Etc/GMT+5")
    solpos = pvlib.solarposition.get_solarposition(times, lat, lon)
    tracker_theta_ref = pvlib.tracking.singleaxis(solpos["apparent_zenith"], solpos["azimuth"],
        axis_azimuth=180, backtrack=True, gcr=0.4)["tracker_theta"]

    hours = pd.date_range("2020-06-21 00:00", periods=24, freq="1h", tz="Etc/GMT+5")
    zenith = pvlib.solarposition.get_solarposition(hours + pd.Timedelta("30min"), lat, lon)["zenith"]
    ghi = pvlib.clearsky.haurwitz(zenith)["ghi"].set_axis(hours)

    out = Antonanzas2018_model2(tracker_theta_ref, ghi, lat, lon, gcr=0.4,tracker_speed = 18.3, min_ghi=10)

    pd.testing.assert_series_equal(out, tracker_theta_ref.fillna(0), check_names=False)


def test_Antonanzas_model2_one_cloudy_hour():
    # forecast with one cloudy hour, trackers should stow for that hour
    lat, lon = 45.0, -75.0
    times = pd.date_range("2020-06-21 00:00", periods=144, freq="10min", tz="Etc/GMT+5")
    solpos = pvlib.solarposition.get_solarposition(times, lat, lon)
    tracker_theta_ref = pvlib.tracking.singleaxis(solpos["apparent_zenith"], solpos["azimuth"],
        axis_azimuth=180, backtrack=True, gcr=0.4)["tracker_theta"]

    hours = pd.date_range("2020-06-21 00:00", periods=24, freq="1h", tz="Etc/GMT+5")
    zenith = pvlib.solarposition.get_solarposition(hours + pd.Timedelta("30min"), lat, lon)["zenith"]
    ghi = pvlib.clearsky.haurwitz(zenith)["ghi"].set_axis(hours)
    # make 15:00-16:00 forecast overcast
    ghi.loc["2020-06-21 15:00"] = 100.0

    out = Antonanzas2018_model2(tracker_theta_ref, ghi, lat, lon, gcr=0.4,tracker_speed = 18.3, min_ghi=10)

    expected = tracker_theta_ref.fillna(0)
    expected.loc["2020-06-21 15:00":"2020-06-21 15:50"] = 0.0
    pd.testing.assert_series_equal(out, expected, check_names=False)