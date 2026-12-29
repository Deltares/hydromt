"""Statistical methods for comparing simulated and observed time series.

Error and correlation scores use the time steps where both series have finite
values. A station with no valid pairs gets a missing score.
"""

import bottleneck
import numpy as np
import xarray as xr


# PERFORMANCE METRICS
def bias(sim, obs, dim="time"):
    r"""Return the bias between two time series.

        .. math::
         Bias=\\frac{1}{N}\\sum_{i=1}^{N}(obs_{i}-sim_{i})

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataArray
        bias
    """
    # wrap numpy function
    kwargs = dict(
        input_core_dims=[[dim], [dim]], dask="parallelized", output_dtypes=[float]
    )
    bias = xr.apply_ufunc(_bias, sim, obs, **kwargs)
    bias.name = "bias"
    return bias


def percentual_bias(sim, obs, dim="time"):
    r"""Return the percentual bias between two time series.

        .. math::
         PBias= 100 * \\frac{\\sum_{i=1}^{N}(sim_{i}-obs_{i})}{\\sum_{i=1}^{N}(obs_{i})}

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataArray
        percentual bias
    """
    # wrap numpy function
    kwargs = dict(
        input_core_dims=[[dim], [dim]], dask="parallelized", output_dtypes=[float]
    )
    pbias = xr.apply_ufunc(_pbias, sim, obs, **kwargs)
    pbias.name = "pbias"
    return pbias


def volumetric_error(sim, obs, dim="time"):
    r"""Return the volumetric error between two time series.

        .. math::
         VE= 1 - \\frac{\\sum_{i=1}^{N}(|sim_{i}-obs_{i}|)}{\\sum_{i=1}^{N}(obs_{i})}

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataArray
        volumetric error
    """
    # wrap numpy function
    kwargs = dict(
        input_core_dims=[[dim], [dim]], dask="parallelized", output_dtypes=[float]
    )
    ve = xr.apply_ufunc(_ve, sim, obs, **kwargs)
    ve.name = "ve"
    return ve


def nashsutcliffe(sim, obs, dim="time"):
    r"""Return the Nash-Sutcliffe model efficiency.

    Efficiency is based on a simulated and observed time series.

        .. math::
         NSE = 1-\\frac{\\sum_{i=1}^{N}(sim_{i}-obs_{i})^2}
         {\\sum_{i=1}^{N}(obs_{i}-\\bar{obs})^2}

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataArray
        the Nash-Sutcliffe model efficiency
    """
    # wrap numpy function
    kwargs = dict(
        input_core_dims=[[dim], [dim]], dask="parallelized", output_dtypes=[float]
    )
    nse = xr.apply_ufunc(_nse, sim, obs, **kwargs)
    nse.name = "nse"
    return nse


def lognashsutcliffe(sim, obs, epsilon=1e-6, dim="time"):
    r"""Return the log Nash-Sutcliffe model efficiency.

    Efficiency calculation is based on simulated and observed time series.

        .. math::
         NSE = 1-\\frac{\\sum_{i=1}^{N}(log(sim_{i})-log(obs_{i}))^2}
         {\\sum_{i=1}^{N}(log(sim_{i})-log(\\bar{obs})^2}-1)*-1

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    epsilon : float, optional
        small value to avoid taking the log of zero (the default is 1e-6)
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataArray
        the log of the Nash-Sutcliffe model efficiency
    """
    obs = np.log(obs + epsilon)
    sim = np.log(sim + epsilon)
    # wrap numpy function
    kwargs = dict(
        input_core_dims=[[dim], [dim]], dask="parallelized", output_dtypes=[float]
    )
    log_nse = xr.apply_ufunc(_nse, sim, obs, **kwargs)
    log_nse.name = "log_nse"
    return log_nse


def pearson_correlation(sim, obs, dim="time"):
    """Return the Pearson correlation coefficient of two time series.

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataArray
        the pearson correlation coefficient
    """
    # wrap numpy function
    kwargs = dict(
        input_core_dims=[[dim], [dim]], dask="parallelized", output_dtypes=[float]
    )
    pearsonr = xr.apply_ufunc(_pearson_correlation, sim, obs, **kwargs)
    pearsonr.name = "pearson_coef"
    return pearsonr


def spearman_rank_correlation(sim, obs, dim="time"):
    """Return the spearman rank correlation coefficient of two time series.

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataArray
        the spearman rank correlation
    """
    # wrap numpy function
    kwargs = dict(
        input_core_dims=[[dim], [dim]], dask="parallelized", output_dtypes=[float]
    )
    spearmanr = xr.apply_ufunc(_spearman_correlation, sim, obs, **kwargs)
    spearmanr.name = "spearmanr_coef"
    return spearmanr


def kge_non_parametric(sim, obs, dim="time"):
    """Return the Non Parametric Kling-Gupta Efficiency (KGE, 2018).

    Calculation is based on the two time series with decomposed scores.

    .. ref:

        Pool, Vis, and Seibert, 2018 Evaluating model performance: towards
        a non-parametric variant of the Kling-Gupta efficiency,
        Hydrological Sciences Journal.

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataSet
        Non Parametric Kling-Gupta Efficiency (2018) and with decomposed score
    """
    cc = spearman_rank_correlation(sim, obs, dim=dim)
    cc.name = "kge_np_spearman_rank_correlation_coef"
    kwargs = dict(
        input_core_dims=[[dim], [dim]], dask="parallelized", output_dtypes=[float]
    )
    alpha = xr.apply_ufunc(_fdc_alpha, sim, obs, **kwargs)
    alpha.name = "kge_np_rel_var"
    beta = sim.sum(dim=dim) / obs.sum(dim=dim)
    beta.name = "kge_np_bias"
    kge = 1 - np.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    kge.name = "kge_np"
    ds_out = xr.merge([kge, cc, alpha, beta])
    return ds_out


def kge_non_parametric_flood(sim, obs, dim="time"):
    """Return the Non Parametric Kling-Gupta Efficiency (KGE, 2018) of two time series.

    this KGE is optimized for flood peaks using Pearson (see Pool et al., 2018).

    .. ref:

        Pool, Vis, and Seibert, 2018 Evaluating model performance: towards
        a non-parametric variant of the Kling-Gupta efficiency,
        Hydrological Sciences Journal.

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataSet
        Non Parametric Kling-Gupta Efficiency (2018) optimize for flood peaks
        using pearson (see Pool et al., 2018) and with decomposed score
    """
    cc = pearson_correlation(sim, obs, dim=dim)
    cc.name = "kge_np_flood_pearson_coef"
    kwargs = dict(
        input_core_dims=[[dim], [dim]], dask="parallelized", output_dtypes=[float]
    )
    alpha = xr.apply_ufunc(_fdc_alpha, sim, obs, **kwargs)
    alpha.name = "kge_np_flood_rel_var"
    beta = sim.sum(dim=dim) / obs.sum(dim=dim)
    beta.name = "kge_np_flood_bias"
    kge = 1 - np.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    kge.name = "kge_np_flood"
    ds_out = xr.merge([kge, cc, alpha, beta])
    return ds_out


def rsquared(sim, obs, dim="time"):
    r"""Return the coefficient of determination of two time series.

        .. math::
         r^2=(\\frac{\\sum ^n _{i=1}(e_i - \\bar{e})(s_i - \\bar{s})}
         {\\sqrt{\\sum ^n _{i=1}(e_i - \\bar{e})^2}
         \\sqrt{\\sum ^n _{i=1}(s_i - \\bar{s})^2}})^2

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataArray
        the coefficient of determination
    """
    # R2 equals the square of the Pearson correlation coefficient between obs and sim
    rsquared = pearson_correlation(sim, obs, dim=dim) ** 2
    rsquared.name = "rsquared"
    return rsquared


def mse(sim, obs, dim="time"):
    r"""Return the mean squared error (MSE) between two time series.

        .. math::
         MSE=\\frac{1}{N}\\sum_{i=1}^{N}(e_{i}-s_{i})^2

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataArray
        the mean squared error
    """
    # wrap numpy function
    kwargs = dict(
        input_core_dims=[[dim], [dim]], dask="parallelized", output_dtypes=[float]
    )
    mse = xr.apply_ufunc(_mse, sim, obs, **kwargs)
    mse.name = "mse"
    return mse


def rmse(sim, obs, dim="time"):
    r"""Return the root mean squared error between two time series.

        .. math::
         RMSE=\\sqrt{\\frac{1}{N}\\sum_{i=1}^{N}(e_{i}-s_{i})^2}

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataArray
        the root mean squared error
    """
    rmse = np.sqrt(mse(sim, obs, dim=dim))
    rmse.name = "rmse"
    return rmse


def rsr(sim, obs, dim="time"):
    r"""Return the RMSE-observations standard deviation (RSR) between two time series.

        .. math::
         RSR=\\frac{RMSE}{STDEVobs}

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series

    Returns
    -------
    xarray DataArray
        the root squared error
    """
    # wrap numpy function
    kwargs = dict(
        input_core_dims=[[dim], [dim]], dask="parallelized", output_dtypes=[float]
    )
    rsr = xr.apply_ufunc(_rsr, sim, obs, **kwargs)
    rsr.name = "rsr"
    return rsr


def kge(sim, obs, dim="time"):
    r"""Return the Kling-Gupta Efficiency (KGE) of two time series.

    .. ref:

        Gupta, Kling, Yilmaz, Martinez, 2009, Decomposition of the mean
        squared error and NSE performance criteria: Implications for improving
        hydrological modelling.

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataSet
        Kling-Gupta Efficiency and with decomposed scores
    """
    cc, alpha, beta = _kge_components(sim, obs, dim)
    cc.name = "kge_pearson_coef"
    alpha.name = "kge_rel_var"
    beta.name = "kge_bias"
    kge = 1 - np.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    kge.name = "kge"
    ds_out = xr.merge([kge, cc, alpha, beta])
    return ds_out


def kge_2012(sim, obs, dim="time"):
    r"""Return the Kling-Gupta Efficiency (KGE, 2012) of two time series.

    .. ref:

        Kling, H., Fuchs, M., & Paulin, M. (2012). Runoff conditions in the
        upper Danube basin under an ensemble of climate change scenarios.
        Journal of Hydrology, 424, 264-277, doi:10.1016/j.jhydrol.2012.01.011.

    Parameters
    ----------
    sim : xarray DataArray
        simulations time series
    obs : xarray DataArray
        observations time series
    dim : str, optional
        name of time dimension in sim and obs (the default is 'time')

    Returns
    -------
    xarray DataSet
        Kling-Gupta Efficiency (2012) and with decomposed scores
    """
    cc, alpha, beta = _kge_components(sim, obs, dim, use_cv=True)
    cc.name = "kge_2012_pearson_coef"
    beta.name = "kge_2012_bias"
    alpha.name = "kge_2012_rel_var"
    kge_2012 = 1 - np.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    kge_2012.name = "kge_2012"
    ds_out = xr.merge([kge_2012, cc, alpha, beta])
    return ds_out


def _kge_components(sim, obs, dim, use_cv=False):
    """Use the same time steps for all components of the parametric KGE."""

    def components(x, y):
        x, y = _paired(x, y)
        beta = _divide(np.nansum(x, axis=-1), np.nansum(y, axis=-1))
        cc, sx, sy = _correlation_terms(x, y)
        # The common sample count cancels in the ratio of standard deviations.
        alpha = _divide(sx, sy)
        if use_cv:
            alpha = _divide(alpha, beta)
        return cc, alpha, beta

    return xr.apply_ufunc(
        components,
        sim,
        obs,
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[], [], []],
        dask="parallelized",
        output_dtypes=[float] * 3,
    )


def _paired(x, y):
    """Mask both series at every unpaired time step."""
    valid = np.isfinite(x) & np.isfinite(y)
    return np.where(valid, x, np.nan), np.where(valid, y, np.nan)


def _divide(numerator, denominator):
    """Return NaN for undefined scores, including empty sums."""
    return numerator / np.where(denominator == 0, np.nan, denominator)


def _centered(x, axis=-1):
    """Subtract the mean along the time axis, allowing all-missing stations."""
    # Shift first so that a constant series has exactly zero variance.
    x = x - np.nanmin(x, axis=axis, keepdims=True, initial=np.inf)
    total = np.nansum(x, axis=axis, keepdims=True, dtype=float)
    count = np.sum(np.isfinite(x), axis=axis, keepdims=True)
    return x - _divide(total, count)


def _pearson_correlation(x, y):
    x, y = _paired(x, y)
    return _correlation_terms(x, y)[0]


def _correlation_terms(x, y):
    """Return correlation and the norms of the two centered series."""
    x, y = _centered(x), _centered(y)
    sx = np.sqrt(np.nansum(x**2, axis=-1))
    sy = np.sqrt(np.nansum(y**2, axis=-1))
    return _divide(np.nansum(x * y, axis=-1), sx * sy), sx, sy


def _spearman_correlation(x, y):
    x, y = _paired(x, y)
    x_ranks = bottleneck.nanrankdata(x, axis=-1)
    y_ranks = bottleneck.nanrankdata(y, axis=-1)
    return _correlation_terms(x_ranks, y_ranks)[0]


# numpy functions
def _fdc_alpha(sim, obs, axis=-1):
    fdc_s = np.sort(sim, axis=axis) / (np.nanmean(sim, axis=axis) * len(sim))
    fdc_o = np.sort(obs, axis=axis) / (np.nanmean(obs, axis=axis) * len(obs))
    return 1 - 0.5 * np.nansum(np.abs(fdc_s - fdc_o), axis=axis)


def _bias(sim, obs, axis=-1):
    """Bias."""
    sim, obs = _paired(sim, obs)
    return _divide(np.nansum(sim - obs, axis=axis), np.sum(np.isfinite(obs), axis=axis))


def _pbias(sim, obs, axis=-1):
    """Percentual bias."""
    sim, obs = _paired(sim, obs)
    return _divide(100 * np.nansum(sim - obs, axis=axis), np.nansum(obs, axis=axis))


def _ve(sim, obs, axis=-1):
    """Volumetric Error."""
    sim, obs = _paired(sim, obs)
    return 1 - _divide(
        np.nansum(np.abs(sim - obs), axis=axis), np.nansum(obs, axis=axis)
    )


def _mse(sim, obs, axis=-1):
    """Mean squared error."""
    sim, obs = _paired(sim, obs)
    return _divide(
        np.nansum((obs - sim) ** 2, axis=axis), np.sum(np.isfinite(obs), axis=axis)
    )


def _squared_error_ratio(sim, obs, axis):
    """Ratio of squared error to observed variation for NSE and RSR."""
    sim, obs = _paired(sim, obs)
    error = np.nansum((sim - obs) ** 2, axis=axis)
    variation = np.nansum(_centered(obs, axis=axis) ** 2, axis=axis)
    return _divide(error, variation)


def _rsr(sim, obs, axis=-1):
    """RMSE-observations standard deviation."""
    return np.sqrt(_squared_error_ratio(sim, obs, axis))


def _nse(sim, obs, axis=-1):
    """Nash-Sutcliffe efficiency."""
    return 1 - _squared_error_ratio(sim, obs, axis)
