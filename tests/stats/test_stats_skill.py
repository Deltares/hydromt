# -*- coding: utf-8 -*-
"""Tests for the vector submodule."""

import numpy as np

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
