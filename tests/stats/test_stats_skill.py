# -*- coding: utf-8 -*-
"""Tests for the vector submodule."""

import numpy as np
import pytest
import xarray as xr

from hydromt.stats import skills


def test_skills(obsda):
    # expected values are derived from the observations with plain numpy
    obs = obsda.values
    simda = obsda + 5.0
    sim = obs + 5.0
    n = obs.size
    beta = sim.sum() / obs.sum()
    pbias = 100 * 5.0 * n / obs.sum()
    nse = 1 - 25.0 * n / np.sum((obs - obs.mean()) ** 2)
    log_obs, log_sim = np.log(obs + 1e-6), np.log(sim + 1e-6)
    lognse = 1 - np.sum((log_sim - log_obs) ** 2) / np.sum(
        (log_obs - log_obs.mean()) ** 2
    )
    # same std; only the bias differs
    kge = 1 - abs(beta - 1)
    alpha_2012 = sim.std() * obs.sum() / (obs.std() * sim.sum())
    kge_2012 = 1 - np.sqrt((alpha_2012 - 1) ** 2 + (beta - 1) ** 2)
    fdc_sim = np.sort(sim) / (sim.mean() * n)
    fdc_obs = np.sort(obs) / (obs.mean() * n)
    alpha_np = 1 - 0.5 * np.abs(fdc_sim - fdc_obs).sum()
    kge_np = 1 - np.sqrt((alpha_np - 1) ** 2 + (beta - 1) ** 2)
    rsr = 5.0 / obs.std()

    assert np.isclose(skills.bias(simda, obsda).values, 5.0)
    assert np.isclose(skills.percentual_bias(simda, obsda).values, pbias)
    assert np.isclose(skills.volumetric_error(simda, obsda).values, 1 - pbias / 100)
    assert np.isclose(skills.nashsutcliffe(simda, obsda).values, nse)
    assert np.isclose(skills.lognashsutcliffe(simda, obsda).values, lognse)
    assert np.isclose(skills.pearson_correlation(simda, obsda).values, 1.0)
    assert np.isclose(skills.spearman_rank_correlation(simda, obsda).values, 1.0)
    assert np.isclose(skills.kge(simda, obsda)["kge"].values, kge)
    assert np.isclose(skills.kge_2012(simda, obsda)["kge_2012"].values, kge_2012)
    assert np.isclose(skills.kge_non_parametric(simda, obsda)["kge_np"].values, kge_np)
    assert np.isclose(
        skills.kge_non_parametric_flood(simda, obsda)["kge_np_flood"].values, kge_np
    )
    assert np.isclose(skills.rsquared(simda, obsda).values, 1.0)
    assert np.isclose(skills.mse(simda, obsda).values, 25.0)
    assert np.isclose(skills.rmse(simda, obsda).values, 5.0)
    assert np.isclose(skills.rsr(simda, obsda).values, rsr)


@pytest.mark.parametrize(
    "score",
    [
        skills.bias,
        skills.percentual_bias,
        skills.volumetric_error,
        skills.mse,
        skills.rmse,
        skills.rsr,
        skills.nashsutcliffe,
        skills.lognashsutcliffe,
        skills.pearson_correlation,
        skills.spearman_rank_correlation,
        skills.rsquared,
    ],
)
def test_skills_use_paired_values(score):
    sim = xr.DataArray([2.0, 4.0, 3.0, np.nan, 8.0], dims="time")
    obs = xr.DataArray([1.0, np.nan, 5.0, 100.0, 6.0], dims="time")
    paired = [0, 2, 4]
    xr.testing.assert_allclose(score(sim, obs), score(sim[paired], obs[paired]))

    missing = xr.full_like(sim, np.nan)
    assert score(missing, obs).isnull().item()
    assert score(sim, obs.where(sim.isnull())).isnull().item()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constant_observations_have_undefined_skill(dtype):
    obs = xr.DataArray(np.full(3, 0.1, dtype=dtype), dims="time")
    for score in (skills.pearson_correlation, skills.nashsutcliffe, skills.rsr):
        assert score(obs, obs).isnull().item()


@pytest.mark.parametrize("score", [skills.kge, skills.kge_2012])
def test_kge_components_use_the_same_pairs(score):
    sim = xr.DataArray([2.0, 4.0, np.nan, 8.0], dims="time")
    obs = xr.DataArray([1.0, np.nan, 5.0, 6.0], dims="time")
    xr.testing.assert_allclose(score(sim, obs), score(sim[[0, 3]], obs[[0, 3]]))
    stations = xr.concat([sim, xr.full_like(sim, np.nan)], dim="station")
    result = score(stations.chunk({"station": 1}), obs).compute()
    assert result.isel(station=1).to_dataarray().isnull().all()


def test_skills_pair_each_station_lazily():
    sim = xr.DataArray(
        [[2.0, 1.0, 0.0], [5.0, 2.0, 1.0], [np.nan, 10.0, 2.0]],
        dims=("date", "station"),
    ).chunk({"station": 2})
    obs = xr.DataArray(
        [[1.0, 1.0, 0.0], [2.0, 2.0, np.nan], [10.0, 10.0, 2.0]],
        dims=("date", "station"),
    )
    nse = skills.nashsutcliffe(sim, obs, dim="date")
    assert nse.chunks is not None
    np.testing.assert_allclose(nse.compute(), [-19.0, 1.0, 1.0])
    np.testing.assert_allclose(skills.mse(sim, obs, dim="date").compute(), [5, 0, 0])
    np.testing.assert_allclose(
        skills.rsr(sim, obs, dim="date").compute(), [np.sqrt(20), 0, 0]
    )
    np.testing.assert_allclose(
        skills.pearson_correlation(sim, obs, dim="date").compute(), [1, 1, 1]
    )
