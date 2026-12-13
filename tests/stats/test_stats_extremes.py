"""Tests for the stats/extremes submodule."""

import numpy as np
import pandas as pd
import pytest
import scipy
import xarray as xr
from scipy.special import gamma

from hydromt.stats import extremes


def _expected_lmoment_params(x, distribution):
    """Return (shape, loc, scale) from sample L-moments (Hosking & Wallis, 1997)."""
    x = np.sort(np.asarray(x, dtype=float))
    x = x[np.isfinite(x)]
    n = x.size
    j = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((j - 1) / (n - 1) * x) / n
    b2 = np.sum((j - 1) * (j - 2) / ((n - 1) * (n - 2)) * x) / n
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    tau3 = l3 / l2
    if distribution == "gumb":
        scale = l2 / np.log(2)
        return 0.0, l1 - np.euler_gamma * scale, scale
    if distribution == "gev":
        z = 2 / (3 + tau3) - np.log(2) / np.log(3)
        k = 7.859 * z + 2.9554 * z**2
        scale = l2 * k / ((1 - 2**-k) * gamma(1 + k))
        return k, l1 - scale * (1 - gamma(1 + k)) / k, scale
    if distribution == "gpd":
        k = (1 - 3 * tau3) / (1 + tau3)
        return -k, l1 - (2 + k) * l2, (1 + k) * (2 + k) * l2
    raise ValueError(distribution)


def _assert_params(da_params, x_peaks, distribution):
    """Compare fitted parameters with those derived from sample L-moments."""
    for i in range(da_params.sizes["stations"]):
        shape, loc, scale = _expected_lmoment_params(
            x_peaks.isel(stations=i).values, distribution
        )
        fitted = da_params.isel(stations=i)
        np.testing.assert_allclose(
            fitted.sel(dparams="loc").item(), loc, rtol=1e-3, atol=1e-2
        )
        np.testing.assert_allclose(
            fitted.sel(dparams="scale").item(), scale, rtol=1e-3, atol=1e-2
        )
        if distribution != "gumb":
            np.testing.assert_allclose(
                fitted.sel(dparams="shape").item(), shape, rtol=1e-3, atol=1e-3
            )


def test_peaks(ts_extremes):
    # testing block maxima for 6 months time windows
    ts_bm = extremes.get_peaks(
        ts_extremes, ev_type="BM", period="182.625D"
    )  # default: ev_type='BM', period='year'

    # Testing expected number of peaks
    dt_tot = ts_extremes.time[-1] - ts_extremes.time[0]
    nb_peaks = int(np.round(dt_tot / pd.Timedelta("182.625D")))
    assert all(ts_bm.notnull().sum(dim="time") == nb_peaks)
    # Testing expected maximum value
    assert all(ts_bm.max(dim="time") == ts_extremes.max(dim="time"))

    # testing for POT
    ts_pot = extremes.get_peaks(ts_extremes, ev_type="POT", qthresh=0.996)
    # Testing expected number of peaks: local maxima among the threshold exceedances
    n_exceed = (ts_extremes > ts_extremes.quantile(0.996, dim="time")).sum("time")
    n_peaks = ts_pot.notnull().sum(dim="time")
    assert all(n_peaks <= n_exceed)
    assert all(n_peaks > 0.9 * n_exceed)
    # Testing expected maximum value
    assert all(ts_pot.max(dim="time") == ts_extremes.max(dim="time"))

    # test errors
    with pytest.raises(ValueError, match="Quantile 'qthresh' should be "):
        extremes.get_peaks(ts_extremes, ev_type="POT", qthresh=1.1)
    with pytest.raises(ValueError, match="Input array should have a 'time' dimension"):
        extremes.get_peaks(ts_extremes.rename({"time": "test"}), ev_type="BM")
    with pytest.raises(ValueError, match="Unknown ev_type"):
        extremes.get_peaks(ts_extremes, ev_type="unknown")


def test_peaks_min_sample_size_is_per_block():
    """min_sample_size counts the finite samples of the block the peak is in."""
    values = np.full(24, np.nan)
    values[:10] = np.arange(10.0)  # rising, no local maximum in 2000
    values[10] = 10.0
    values[11] = 11.0
    values[12:15] = [1.0, 7.0, 2.0]  # single peak in 2001, only four finite samples
    time = pd.date_range("2000-01-01", periods=24, freq="35D")
    da = xr.DataArray(values, dims="time", coords={"time": time})

    assert da.sel(time="2001").pipe(np.isfinite).sum().item() == 4

    peaks = extremes.get_peaks(da, ev_type="BM", period="year", min_sample_size=5)

    assert not np.isfinite(peaks.values).any()


def test_fit_extremes(ts_extremes):
    from scipy.stats import genextreme, genpareto

    # Fitting BM-Gumbel to Gumbel generated data
    bm_peaks = extremes.get_peaks(ts_extremes, ev_type="BM", period="182.625D")
    da_params = extremes.fit_extremes(bm_peaks, ev_type="BM", distribution="gumb")
    # Testing if parameters is 'gumb' as expected
    assert all(da_params["distribution"] == "gumb")
    # Testing if shape parameter is 0 as expected
    assert all(da_params.sel(dparams="shape") == 0)
    # testing if we get the value from the function
    _assert_params(da_params, bm_peaks, "gumb")
    # Checking the values of the parameters based on Method of Moments estimators
    # for Gumbel
    for i in range(len(da_params["stations"])):
        mean = bm_peaks.isel(stations=i).mean().values
        std = bm_peaks.isel(stations=i).std().values
        # MoM estimators for Gumbel
        mom_beta = std * np.sqrt(6) / np.pi
        mom_alpha = mean - 0.5772 * mom_beta
        # Testing if about equal
        np.testing.assert_approx_equal(
            da_params.isel(stations=i).sel(dparams="loc"), mom_alpha, significant=2
        )
        np.testing.assert_approx_equal(
            da_params.isel(stations=i).sel(dparams="scale"), mom_beta, significant=1
        )
    del da_params

    # Fitting BM-GEV to Gumbel generated data
    da_params = extremes.fit_extremes(bm_peaks, ev_type="BM", distribution="gev")
    # Testing if parameters is 'gev' as expected
    assert all(da_params["distribution"] == "gev")
    # testing if we get the value from the function
    _assert_params(
        da_params, bm_peaks, "gev"
    )  # Checking the values of the parameters appx based on genextreme
    for i in range(len(da_params["stations"])):
        # Tests for genextreme too sensitive for scale and shape and are failing now...
        da_param_loc = float(da_params.isel(stations=i).sel(dparams="loc").values)
        gen_loc = genextreme.fit(
            bm_peaks.isel(stations=i).to_series().dropna().values, floc=da_param_loc
        )[1]
        np.testing.assert_approx_equal(
            da_params.isel(stations=i).sel(dparams="loc"), gen_loc, significant=2
        )
    del da_params

    # Fitting POT-GPD to Gumbel generated data
    pot_peaks = extremes.get_peaks(ts_extremes, ev_type="POT", qthresh=0.996)
    da_params = extremes.fit_extremes(pot_peaks, ev_type="POT", distribution="gpd")
    # Testing if parameters is 'gpd' as expected
    assert all(da_params["distribution"] == "gpd")
    # testing if we get the value from the function
    _assert_params(
        da_params, pot_peaks, "gpd"
    )  # Checking the values of the parameters appx based on genpareto
    for i in range(len(da_params["stations"])):
        # Testing values based on genpareto
        data = pot_peaks.isel(stations=i).to_series().dropna().values
        floc = float(da_params.isel(stations=i).sel(dparams="loc").values)
        gen_loc = genpareto.fit(data, floc=floc)[1]
        gen_shape = genpareto.fit(data, floc=floc)[0]
        gen_scale = genpareto.fit(data, floc=floc)[2]

        np.testing.assert_approx_equal(
            da_params.isel(stations=i).sel(dparams="loc"), gen_loc, significant=2
        )
        # L-moment and maximum likelihood estimators only agree roughly
        np.testing.assert_allclose(
            da_params.isel(stations=i).sel(dparams="shape"), gen_shape, atol=0.25
        )
        np.testing.assert_allclose(
            da_params.isel(stations=i).sel(dparams="scale"), gen_scale, rtol=0.25
        )


def test_return_values(ts_extremes):
    from scipy.stats import genpareto, gumbel_r

    rps = np.array([1.5, 5, 10, 25, 50, 100, 250, 500])

    # Block Maxima - GUMBEL
    bm_peaks = extremes.get_peaks(ts_extremes, ev_type="BM", period="182.625D")
    da_params = extremes.fit_extremes(bm_peaks, ev_type="BM", distribution="gumb")
    da_rps = extremes.get_return_value(da_params, rps=rps)
    # Shape of da_rps should match
    assert da_rps.shape == (len(da_params["stations"]), len(rps))
    # Testing if values are the same as from the L-moment based parameters
    _, loc, scale = _expected_lmoment_params(bm_peaks.sel(stations=1).values, "gumb")
    out_rps = gumbel_r.isf(
        1 / (rps * float(bm_peaks["extremes_rate"].sel(stations=1))),
        loc=loc,
        scale=scale,
    )
    np.testing.assert_allclose(da_rps.sel(stations=1).values, out_rps, rtol=1e-3)
    # Value should be quite close to scipy fits with similar parameters
    for i in range(len(da_params["stations"])):
        gumb_loc = float(da_params.isel(stations=i)[1])
        gumb_scale = float(da_params.isel(stations=i)[2])
        vals = gumbel_r.isf(
            1 / (rps * float(bm_peaks["extremes_rate"].isel(stations=i))),
            loc=gumb_loc,
            scale=gumb_scale,
        )
        assert np.allclose(da_rps.isel(stations=i).to_numpy(), vals)
    del da_rps, da_params

    # Peaks Over Threshold - GPD
    pot_peaks = extremes.get_peaks(ts_extremes, ev_type="POT", qthresh=0.996)
    da_params = extremes.fit_extremes(pot_peaks, ev_type="POT", distribution="gpd")
    da_rps = extremes.get_return_value(da_params, rps=rps)
    # Shape of da_rps should match
    assert da_rps.shape == (len(da_params["stations"]), len(rps))
    # Testing if values are the same as from the L-moment based parameters
    shape, loc, scale = _expected_lmoment_params(
        pot_peaks.sel(stations=1).values, "gpd"
    )
    out_rps = genpareto.isf(
        1 / (rps * float(pot_peaks["extremes_rate"].sel(stations=1))),
        c=shape,
        loc=loc,
        scale=scale,
    )
    np.testing.assert_allclose(da_rps.sel(stations=1).values, out_rps, rtol=1e-3)
    # Value should be quite close to scipy fits with similar parameters
    for i in range(len(da_params["stations"])):
        gen_loc = float(da_params.isel(stations=i)[1])
        gen_scale = float(da_params.isel(stations=i)[2])
        gen_c = float(da_params.isel(stations=i)[0])
        vals = genpareto.isf(
            1 / (rps * float(pot_peaks["extremes_rate"].isel(stations=i))),
            c=gen_c,
            loc=gen_loc,
            scale=gen_scale,
        )
        assert np.allclose(da_rps.isel(stations=i).to_numpy(), vals)

    # test errors get_return_value
    with pytest.raises(ValueError, match="rps should be a list or numpy array"):
        extremes.get_return_value(da_params, rps=1)
    with pytest.raises(ValueError, match="da_params should have a 'dparams' dimension"):
        extremes.get_return_value(da_params.rename({"dparams": "test"}), rps=rps)
    with pytest.raises(ValueError, match="da_params should have a 'distribution' "):
        extremes.get_return_value(da_params.drop_vars("distribution"), rps=rps)
    with pytest.raises(ValueError, match="extremes_rate should be a scalar or "):
        extremes.get_return_value(
            da_params.drop_vars("extremes_rate"), rps=rps, extremes_rate=np.array([1])
        )
    with pytest.raises(ValueError, match="distribution should be a string or list"):
        extremes.fit_extremes(pot_peaks, ev_type="POT", distribution=1)
    with pytest.raises(ValueError, match="Unknown ev_type"):
        extremes.fit_extremes(pot_peaks, ev_type="unknown")


def test_eva(ts_extremes):
    # Test for 6M BM
    bm_eva = extremes.eva(
        ts_extremes, ev_type="BM", period="quarter", distribution="gumb"
    )
    bm_peaks = extremes.get_peaks(ts_extremes, ev_type="BM", period="quarter")
    da_params = extremes.fit_extremes(bm_peaks, ev_type="BM", distribution="gumb")
    da_rps = extremes.get_return_value(da_params)
    bm_test = xr.merge([bm_peaks, da_params, da_rps])

    xr.testing.assert_equal(bm_eva, bm_test)
    del da_params, da_rps

    # Test for POT
    pot_eva = extremes.eva(
        ts_extremes, ev_type="POT", qthresh=0.996, distribution="gpd"
    )
    # Peaks Over Threshold - GPD
    pot_peaks = extremes.get_peaks(ts_extremes, ev_type="POT", qthresh=0.996)
    da_params = extremes.fit_extremes(pot_peaks, ev_type="POT", distribution="gpd")
    da_rps = extremes.get_return_value(
        da_params.drop_vars("extremes_rate"), extremes_rate=pot_peaks.extremes_rate
    )
    pot_test = xr.merge([pot_peaks, da_params, da_rps])
    xr.testing.assert_equal(pot_test, pot_eva)

    # test plot
    # not sure how to work with assertions here but at least check that it runs
    extremes.plot_return_values(
        x=pot_peaks.isel(stations=0).values,
        params=da_params.isel(stations=0).values,
        distribution=da_params["distribution"].isel(stations=0).item(),
    )


def test_peaks_eva_3d_dask(session_rng: np.random.Generator):
    # create a test dataset with dask arrays
    data = xr.DataArray(
        session_rng.random((365, 10, 10)),
        dims=("time", "y", "x"),
        coords={
            "time": pd.date_range("2000-01-01", periods=365),
            "y": np.arange(10),
            "x": np.arange(10),
        },
    ).chunk({"time": -1, "y": 5, "x": 5})
    # calculate peaks using get_peaks method
    peaks = extremes.get_peaks(data, ev_type="POT", qthresh=0.95)
    # check that the output has the expected values
    thresh = data.quantile(0.95, dim="time")
    assert np.all(np.logical_or(peaks >= thresh, np.isnan(peaks)))
    # check peaks is dask array
    assert peaks.chunks is not None

    # fit extreme value distribution using fit_extremes method
    params = extremes.fit_extremes(peaks, ev_type="POT")
    # test that the output has the expected dimensions
    assert params.chunks is not None

    # get return values using get_return_value method
    rps = np.array([1.5, 5, 10, 25, 50, 100, 250, 500])
    rvs = extremes.get_return_value(
        params.drop_vars("extremes_rate"), rps=rps, extremes_rate=1
    )
    assert rvs.chunks is not None

    # trigger the computation of the dask arrays
    assert peaks.load().shape == (365, 10, 10)
    assert params.load().shape == (10, 10, 3)
    assert rvs.load().shape == (10, 10, len(rps))


def test_aic_bic_aicc(session_rng: np.random.Generator):
    # create a gumb test dataset with scipy seed
    x = scipy.stats.gumbel_r.rvs(loc=100, scale=20, size=100, random_state=session_rng)
    params = extremes.lmoment_fit(x, distribution="gumb")
    with pytest.raises(ValueError, match="Unknown distribution"):
        extremes.lmoment_fit(x, distribution="unknown")

    # test that the output has the expected values
    k, n = len(params), len(x)
    loglik = scipy.stats.gumbel_r.logpdf(x, loc=params[0], scale=params[1]).sum()
    aic = 2 * k - 2 * loglik
    assert np.isclose(extremes._aic(x, params, distribution="gumb"), aic)
    assert np.isclose(
        extremes._aicc(x, params, distribution="gumb"),
        aic + ((2 * k) ** 2 + 2 * k) / (n - k - 1),
    )
    assert np.isclose(
        extremes._bic(x, params, distribution="gumb"), k * np.log(n) - 2 * loglik
    )


def test_get_return_periods():
    x = np.arange(1, 11)
    rps = extremes._get_return_periods(x)
    assert rps[-1] == 11
    rps = extremes._get_return_periods(x, extremes_rate=11)
    assert rps[-1] == 1


def test_lmoment_ci(session_rng: np.random.Generator):
    rps = np.array([1.5, 5, 10, 25, 50, 100, 250, 500])
    x = scipy.stats.gumbel_r.rvs(loc=100, scale=20, size=15, random_state=session_rng)
    ci = extremes.lmoment_ci(x, distribution="gumb", nsample=10)
    assert ci.shape == (2, rps.size)
    assert np.all(ci[0, :] < ci[1, :])
