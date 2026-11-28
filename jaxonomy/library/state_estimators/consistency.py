# SPDX-License-Identifier: MIT

"""Consistency tests of a Kalman filter from the innovations it reports."""

from typing import NamedTuple

import numpy as np

__all__ = ["InnovationConsistency", "innovation_consistency"]


class InnovationConsistency(NamedTuple):
    """The result of :func:`innovation_consistency`.

    Attributes:
        nis: the normalised innovation squared ``nu' S^-1 nu`` of each sample,
            over the channels present in it, shape ``(N,)``.
        dof: the number of channels present in each sample, shape ``(N,)``.
        nis_mean: the mean of ``nis`` over the samples with a channel present.
        nis_bounds: ``(lower, upper)``, the two-sided chi-square interval at
            ``confidence`` that ``nis_mean`` lies in when the filter is
            consistent.
        autocorrelation: the sample autocorrelation of each channel's
            normalised innovation ``nu / sqrt(S_ii)`` at lags ``1..lags``,
            shape ``(lags, ny)``.
        autocorrelation_band: per channel, the half width ``z / sqrt(n)`` of
            the ``confidence`` band the autocorrelation of a white sequence of
            ``n`` samples stays in, shape ``(ny,)``.
        ljung_box_p: per channel, the p-value of the Ljung-Box test that its
            normalised innovation is white over lags ``1..lags``, shape
            ``(ny,)``.
        consistent: ``nis_mean`` lies within ``nis_bounds``.
        white: no channel's ``ljung_box_p`` is below ``(1 - confidence) / ny``
            (a Bonferroni correction over the channels).
    """

    nis: np.ndarray
    dof: np.ndarray
    nis_mean: float
    nis_bounds: tuple
    autocorrelation: np.ndarray
    autocorrelation_band: np.ndarray
    ljung_box_p: np.ndarray
    consistent: bool
    white: bool


def innovation_consistency(
    innovation, innovation_covariance, lags=20, confidence=0.95
) -> InnovationConsistency:
    """Test a Kalman filter's consistency from its innovations.

    Takes the ``innovation`` and ``innovation_covariance`` outputs of a filter
    (``enable_output_innovation=True``), recorded once per sample. A filter
    whose model matches the system has innovations that are zero-mean, white
    and of covariance ``S``; this function tests the last two.

    * Normalised innovation squared (NIS): ``nis[n] = nu[n]' S[n]^-1 nu[n]``
      is chi-square with ``ny`` degrees of freedom, so ``N * nis_mean`` is
      chi-square with ``N * ny``; ``nis_bounds`` is its two-sided interval at
      ``confidence`` (Bar-Shalom, Li and Kirubarajan, *Estimation with
      Applications to Tracking and Navigation*, 2001, sec. 5.4). A mean above
      the interval says the filter is overconfident (``Q`` or ``R`` too
      small), below it underconfident.
    * Whiteness: each channel's normalised innovation ``nu_i / sqrt(S_ii)``
      is tested with the Ljung-Box statistic over lags ``1..lags`` (Ljung and
      Box, Biometrika 65(2), 1978), which is chi-square with ``lags`` degrees
      of freedom for a white sequence.

    A NaN innovation marks a channel left out of that sample's update (a
    filter with a validity input reports one so): the sample's NIS is taken
    over the channels present and its degrees of freedom are their number,
    and each channel's whiteness is tested on the sequence of its own samples.

    Args:
        innovation: the innovations, shape ``(N, ny)``, or ``(N,)`` for one
            channel.
        innovation_covariance: their covariances, shape ``(N, ny, ny)``, or
            ``(N,)`` for one channel.
        lags: the number of lags of the whiteness test. Each channel needs
            more samples than this.
        confidence: the confidence level of the NIS interval, of the
            autocorrelation band and of the whiteness verdict.

    Returns:
        An :class:`InnovationConsistency`.
    """
    from scipy import stats  # here, not at import: scipy.stats loads most of SciPy

    nu = np.asarray(innovation, dtype=float)
    if nu.ndim == 1:
        nu = nu[:, None]
    n_samples, ny = nu.shape
    S = np.asarray(innovation_covariance, dtype=float).reshape(n_samples, ny, ny)
    alpha = 1.0 - confidence

    present = ~np.isnan(nu)
    pairs = present[:, :, None] & present[:, None, :]
    nu0 = np.where(present, nu, 0.0)
    S0 = np.where(pairs, S, 0.0) + np.eye(ny) * (~present)[:, :, None]
    nis = np.einsum("ni,ni->n", nu0, np.linalg.solve(S0, nu0[..., None])[..., 0])
    dof = present.sum(axis=1)
    rows = int(np.count_nonzero(dof))
    if rows == 0:
        raise ValueError("no sample has an innovation: every entry is NaN")
    nis_mean = float(nis.sum() / rows)
    total = int(dof.sum())
    nis_bounds = (
        float(stats.chi2.ppf(alpha / 2, total) / rows),
        float(stats.chi2.ppf(1 - alpha / 2, total) / rows),
    )

    z = stats.norm.ppf(1 - alpha / 2)
    lag = np.arange(1, lags + 1)
    autocorrelation = np.zeros((lags, ny))
    band = np.zeros(ny)
    p_values = np.zeros(ny)
    for i in range(ny):
        e = nu[present[:, i], i] / np.sqrt(S[present[:, i], i, i])
        n = e.size
        if n <= lags:
            raise ValueError(
                f"channel {i} has {n} innovations; the whiteness test over "
                f"{lags} lags needs more: record a longer run or pass fewer lags"
            )
        e = e - e.mean()
        rho = np.array([e[:-k] @ e[k:] for k in lag]) / (e @ e)
        q = n * (n + 2) * np.sum(rho**2 / (n - lag))
        autocorrelation[:, i] = rho
        band[i] = z / np.sqrt(n)
        p_values[i] = stats.chi2.sf(q, lags)

    lower, upper = nis_bounds
    return InnovationConsistency(
        nis=nis,
        dof=dof,
        nis_mean=nis_mean,
        nis_bounds=nis_bounds,
        autocorrelation=autocorrelation,
        autocorrelation_band=band,
        ljung_box_p=p_values,
        consistent=bool(lower <= nis_mean <= upper),
        white=bool(np.all(p_values >= alpha / ny)),
    )
