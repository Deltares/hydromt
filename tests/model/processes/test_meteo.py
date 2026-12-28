"""Test hydromt.model.processes.meteo submodule."""

import logging

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hydromt._compat import HAS_PYET
from hydromt.gis.raster_utils import full_from_transform
from hydromt.model.processes.meteo import (
    PET_METHODS,
    pet,
    pet_debruin,
    pet_makkink,
    pm_fao56,
    precip,
    press,
    press_correction,
    resample_time,
    temp,
    temp_correction,
    wind,
)


@pytest.fixture
def era5_data(data_catalog):
    era5 = data_catalog.get_rasterdataset("era5_daily_zarr")
    era5 = era5.rename({"v10": "wind10_v", "u10": "wind10_u"})
    return era5


@pytest.fixture
def era5_dem(data_catalog):
    return data_catalog.get_rasterdataset("era5_orography").squeeze("time", drop=True)


def test_precip(data_catalog):
    p_precip = data_catalog.get_rasterdataset("era5", variables="precip")  # era hourly

    # We create a more refined grid
    p_transform = p_precip.raster.transform
    p_shape = (21, 18)
    grid = full_from_transform(transform=p_transform, shape=p_shape, crs=4326)

    # Testing with default values
    pout = precip(p_precip, grid)

    assert pout.raster.shape == grid.raster.shape  # shape
    xr.testing.assert_equal(pout.x, grid.x)

    # Testing with clim argument
    p_clim = data_catalog.get_rasterdataset("worldclim")
    # give it a nodata value in the datacatalog >> issue to
    # create for the data artifacts
    p_clim.raster.set_nodata(-999.0)

    pout_clim = precip(p_precip, grid, clim=p_clim)
    # the values have changed. Could check if the value itself is correct
    assert not pout_clim.equals(p_clim)

    # Testing with freq argument
    pout_freq = precip(p_precip, grid, freq="h")
    assert pout_freq.sizes["time"] == 313


def test_resample_time_rejects_output_sized_gap(caplog: pytest.LogCaptureFixture):
    time = pd.to_datetime(
        [
            "2000-01-01",
            "2000-01-02",
            "2000-01-03",
            "2000-01-11",
            "2000-01-12",
            "2000-01-13",
        ]
    )
    da = xr.DataArray(
        np.ones(time.size, dtype=np.float32),
        dims=["time"],
        coords={"time": time},
        name="precip",
    )

    caplog.set_level(logging.DEBUG, logger="hydromt")
    with pytest.raises(
        ValueError, match="Time dimension should have uniform spacing for resampling"
    ):
        resample_time(da, freq="7D", downsampling="sum")
    assert (
        "Unique time differences: 1 days occurs 4 times, 8 days occurs 1 time."
        in caplog.text
    )


def test_temp(era5_data, era5_dem):
    t = era5_data["temp"]
    with pytest.raises(ValueError, match='First temp dim should be "time", not hours'):
        temp(t.rename({"time": "hours"}), era5_dem)

    t_resampled = temp(t, era5_dem)
    assert isinstance(t_resampled, xr.DataArray)
    assert t_resampled.name == "temp"
    assert t_resampled.attrs.get("unit") == "degree C."


def test_press(era5_data, era5_dem):
    p = era5_data["press_msl"]
    with pytest.raises(ValueError, match='First press dim should be "time", not hours'):
        press(p.rename({"time": "hours"}), era5_dem)

    p_resampled = press(p, era5_dem)
    assert isinstance(p_resampled, xr.DataArray)
    assert p_resampled.name == "press"
    assert p_resampled.attrs.get("unit") == "hPa"


def test_wind(era5_data, era5_dem):
    with pytest.raises(
        ValueError, match="Either wind or wind_u and wind_v variables must be supplied."
    ):
        wind(era5_dem)
    with pytest.raises(ValueError, match='First wind dim should be "time", not test'):
        wind(era5_dem, era5_data["wind10_u"].rename({"time": "test"}))

    wind_out = wind(
        era5_dem,
        wind_u=era5_data["wind10_u"],
        wind_v=era5_data["wind10_v"],
        freq="1h",
    )
    assert wind_out.name == "wind"
    assert wind_out.attrs.get("unit") == "m s-1"
    assert wind_out.sizes["time"] == 313


def test_pet_makkink_debruin_methods(era5_data, era5_dem):
    peto = pet(era5_data, era5_data["temp"], era5_dem, method="makkink")
    assert isinstance(peto, xr.DataArray)
    assert peto.raster.shape == era5_dem.raster.shape
    assert peto.name == "pet"
    np.testing.assert_almost_equal(peto.mean(), 0.71128, decimal=4)

    peto = pet(era5_data, era5_data["temp"], era5_dem, method="debruin")
    assert peto.raster.shape == era5_dem.raster.shape
    np.testing.assert_almost_equal(peto.mean(), 0.8539, decimal=4)

    with pytest.raises(
        ValueError,
        match=f"Unknown pet method 'makking', select from {','.join(PET_METHODS)}",
    ):
        pet(era5_data, era5_data["temp"], era5_dem, method="makking")


@pytest.mark.skip(
    reason="era5 in v1 artifact_data is missing variables needed for this test"
)
def test_pet_penman_monteith_method(era5_data, era5_dem):
    peto = pet(era5_data, era5_data, era5_dem, method="penman-monteith_tdew")

    assert peto.raster.shape == era5_dem.raster.shape
    np.testing.assert_almost_equal(peto.mean(), 0.57746, decimal=4)


def test_press_correction(era5_dem):
    press_cor = press_correction(era5_dem)
    assert isinstance(press_cor, xr.DataArray)
    np.testing.assert_almost_equal(press_cor.mean(), 0.9219, decimal=4)


def test_temp_correction(era5_dem):
    temp_cor = temp_correction(era5_dem)
    assert isinstance(temp_cor, xr.DataArray)
    np.testing.assert_almost_equal(temp_cor.mean(), -4.5743, decimal=4)


def test_pet_debruin(era5_data):
    pet = pet_debruin(
        era5_data["temp"], era5_data["press_msl"], era5_data["kin"], era5_data["kout"]
    )
    assert isinstance(pet, xr.DataArray)
    np.testing.assert_almost_equal(pet.mean(), 0.8540, decimal=4)


def test_pet_makkink(era5_data):
    pet = pet_makkink(era5_data["temp"], era5_data["press_msl"], era5_data["kin"])
    assert isinstance(pet, xr.DataArray)
    np.testing.assert_almost_equal(pet.mean(), 0.7113, decimal=4)


@pytest.mark.skipif(not HAS_PYET, reason="pyet is not installed")
def test_pm_fao56(era5_data, era5_dem):
    fake_dew = era5_data["temp"] - 2
    wind_out = wind(
        era5_dem, wind_u=era5_data["wind10_u"], wind_v=era5_data["wind10_v"]
    )
    pet = pm_fao56(
        era5_data["temp"],
        era5_data["temp_max"],
        era5_data["temp_min"],
        era5_data["press_msl"],
        era5_data["kin"],
        wind_out,
        fake_dew,
        era5_dem,
    )
    assert isinstance(pet, xr.DataArray)
    np.testing.assert_almost_equal(pet.mean(), 0.5016, decimal=4)


@pytest.mark.skipif(not HAS_PYET, reason="pyet is not installed")
@pytest.mark.parametrize(("var", "humidity"), [("temp_dew", 12.07), ("rh", 70.55)])
def test_pm_fao56_example_18(var, humidity):
    # Allen et al. (1998), example 18: Uccle, 6 July, ETo = 3.88 mm/day.
    # The humidity values correspond to the actual vapor pressure of 1.409 kPa.
    coords = {
        "time": pd.date_range("2015-07-06", periods=1),
        "y": [50.9, 50.8],
        "x": [4.3, 4.4],
    }

    def _full(value):
        return xr.DataArray(np.full((1, 2, 2), value), coords=coords, dims=list(coords))

    pet = pm_fao56(
        temp=_full(16.9),
        temp_max=_full(21.5),
        temp_min=_full(12.3),
        press=_full(1001.0),
        kin=_full(22.07e6 / 86400),
        wind=_full(2.078),
        temp_dew=_full(humidity),
        dem=_full(100.0).isel(time=0, drop=True),
        var=var,
    )
    np.testing.assert_allclose(pet.sel(y=50.8), 3.88, atol=0.01)
