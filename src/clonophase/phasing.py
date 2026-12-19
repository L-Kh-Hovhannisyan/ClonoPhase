"""Haplotype-switch EM inside one block. SPEC.md §3.2.

Historical Algorithm 1 prints a stopping rule on ``Q(Θ|Θ)`` at two different
parameter values. The reference stop is the relative increase of the
observed-data log-likelihood. ``phasing_em_clipped`` keeps the historical
logit clip at 100. ``phasing_em`` does not clip.

``theta = p = 1/2`` is stationary on every count matrix. That start remains
available as ``init="symmetric"``. The reference start orients windows by
their covariance with an anchor window and is not that stationary point.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from clonophase.constants import (
    DECREASE_BUG_TOLERANCE,
    PHASING_CLIP_C,
    PHASING_RANDOM_HIGH,
    PHASING_RANDOM_LOW,
    PHASING_SYMMETRY_GUARD,
    RELATIVE_TOLERANCE,
)
from clonophase.mathutil import as_f64, logsumexp, relative_change
from clonophase.provenance import provenance


@dataclass
class PhasingResult:
    theta: np.ndarray
    switch_probability: np.ndarray
    log_likelihood_trace: list
    q_increase_trace: list
    n_iterations: int
    clipped: bool
    provenance: dict
    initial_theta: np.ndarray
    initial_switch: np.ndarray
    formulation: str = field(default="corrected")


def _responsibilities(allele_a, allele_b, theta, switch_probability):
    """``γ_{i,1}`` by log-sum-exp. Windows by cells."""
    log_theta = np.log(theta)
    log_one = np.log1p(-theta)
    log_l1 = allele_a @ log_theta + allele_b @ log_one
    log_l0 = allele_b @ log_theta + allele_a @ log_one
    log_p = np.log(switch_probability)
    log_one_p = np.log1p(-switch_probability)
    stacked = np.column_stack((log_p + log_l1, log_one_p + log_l0))
    normalizer = logsumexp(stacked, axis=1)
    gamma1 = np.exp(stacked[:, 0] - normalizer)
    return gamma1, log_l1, log_l0, normalizer


def observed_log_likelihood(allele_a, allele_b, theta, switch_probability) -> float:
    """Closed-form observed-data log-likelihood ``ℓ(Θ)`` in SPEC §3.2."""
    _, _, _, normalizer = _responsibilities(
        as_f64(allele_a), as_f64(allele_b), as_f64(theta), as_f64(switch_probability)
    )
    return float(np.sum(normalizer))


def _q_function(allele_a, allele_b, gamma1, theta, switch_probability) -> float:
    """Expected complete log-likelihood at ``(theta, p)`` with ``γ`` held fixed.

    Both arguments of a comparison must use the same ``γ``. This function is a
    diagnostic. It is not the stopping rule.
    """
    gamma0 = 1.0 - gamma1
    log_theta = np.log(theta)
    log_one = np.log1p(-theta)
    log_l1 = allele_a @ log_theta + allele_b @ log_one
    log_l0 = allele_b @ log_theta + allele_a @ log_one
    switch = np.sum(
        gamma1 * np.log(switch_probability) + gamma0 * np.log1p(-switch_probability)
    )
    return float(switch + np.sum(gamma1 * log_l1 + gamma0 * log_l0))


def _update_probabilities(allele_a, allele_b, theta, switch_probability, clip):
    """Printed Bernoulli update. ``clip`` is ``None`` or the historical bound."""
    logit_theta = np.log(theta) - np.log1p(-theta)
    signed = (allele_b - allele_a) @ logit_theta
    inside = np.log1p(-switch_probability) - np.log(switch_probability) + signed
    if clip is not None:
        inside = np.clip(inside, -clip, clip)
    updated = 1.0 / (1.0 + np.exp(inside))
    return np.clip(updated, 1e-12, 1.0 - 1e-12)


def correlation_initialization(allele_a, allele_b):
    """Reference start. Orient windows against the strongest allele imbalance.

    ``theta = p = 1/2`` is stationary: every logit is zero, so the printed
    switch update does not move, and the haplotype update then returns 1/2.
    The anchor window maximizes the sum of absolute allele differences, and
    the smallest index wins a tie. Another window is flipped when its
    covariance with the anchor is negative. The shared switch weight is

    ``1/2 + (1/2) * (sum |a - b|) / (sum depth)``,

    which is strictly above 1/2 whenever any window has an allele difference.
    Haplotype proportions are the M-step at those switch probabilities.
    A global flip of every haplotype label leaves the likelihood unchanged.
    The anchor selects one of the two representatives.
    """
    allele_a = as_f64(allele_a)
    allele_b = as_f64(allele_b)
    if allele_a.shape != allele_b.shape:
        raise ValueError("allele counts must share a shape")
    n_windows, n_cells = allele_a.shape
    if n_windows == 0 or n_cells == 0:
        raise ValueError("phasing requires at least one window and one cell")
    delta = allele_a - allele_b
    depth = allele_a + allele_b
    total_depth = float(np.sum(depth))
    imbalance = float(np.sum(np.abs(delta)))
    weight = 0.5 if total_depth <= 0.0 else 0.5 + 0.5 * (imbalance / total_depth)
    anchor = int(np.argmax(np.sum(np.abs(delta), axis=1)))
    covariance = delta @ delta[anchor]
    aligned = covariance >= 0.0
    aligned[anchor] = True
    switch_probability = np.where(aligned, weight, 1.0 - weight).astype(np.float64)
    switch_probability = np.clip(switch_probability, 1e-12, 1.0 - 1e-12)
    maternal = switch_probability @ allele_a + (1.0 - switch_probability) @ allele_b
    weighted_depth = np.sum(depth, axis=0)
    theta = np.full(n_cells, 0.5, dtype=np.float64)
    positive = weighted_depth > 0.0
    theta[positive] = maternal[positive] / weighted_depth[positive]
    theta = np.clip(theta, 1e-12, 1.0 - 1e-12)
    return theta, switch_probability


def _random_initialization(n_windows, n_cells, seed: int):
    """Diploma Algorithm 1 draws the start at random. The bounds are an extension.

    A draw that lands on the stationary point is moved off it. That guard is
    recorded by the caller only through the resulting values.
    """
    rng = np.random.default_rng(int(seed))
    theta = rng.uniform(PHASING_RANDOM_LOW, PHASING_RANDOM_HIGH, size=n_cells)
    switch_probability = rng.uniform(PHASING_RANDOM_LOW, PHASING_RANDOM_HIGH, size=n_windows)
    if (
        np.max(np.abs(theta - 0.5)) <= PHASING_SYMMETRY_GUARD
        and np.max(np.abs(switch_probability - 0.5)) <= PHASING_SYMMETRY_GUARD
    ):
        switch_probability = switch_probability.copy()
        switch_probability[0] = 0.9
    return (
        np.clip(theta, 1e-12, 1.0 - 1e-12),
        np.clip(switch_probability, 1e-12, 1.0 - 1e-12),
    )


def fit_phasing(
    allele_a,
    allele_b,
    *,
    seed: int = 0,
    clipped: bool = False,
    tolerance: float = RELATIVE_TOLERANCE,
    max_iterations: int = 200,
    init: str = "correlation",
    initial_theta=None,
    initial_switch=None,
) -> PhasingResult:
    """Run haplotype-switch EM.

    ``allele_a`` and ``allele_b`` have shape ``(n_windows, n_cells)``.
    ``clipped=False`` is ``phasing_em``. ``clipped=True`` is the historical
    option ``phasing_em_clipped``.

    ``init="correlation"`` is the reference start. ``init="symmetric"`` is the
    stationary point ``theta = p = 1/2`` kept from package 0.1.2.
    ``init="random"`` is the diploma's random start. Passing ``initial_theta``
    or ``initial_switch`` overrides ``init`` and is recorded as ``supplied``.
    """
    allele_a = as_f64(allele_a)
    allele_b = as_f64(allele_b)
    if allele_a.shape != allele_b.shape:
        raise ValueError("allele counts must share a shape")
    n_windows, n_cells = allele_a.shape
    if n_windows == 0 or n_cells == 0:
        raise ValueError("phasing requires at least one window and one cell")
    depth = allele_a + allele_b
    if initial_theta is not None or initial_switch is not None:
        init = "supplied"
    if init == "symmetric":
        theta = np.full(n_cells, 0.5, dtype=np.float64)
        switch_probability = np.full(n_windows, 0.5, dtype=np.float64)
    elif init == "correlation":
        theta, switch_probability = correlation_initialization(allele_a, allele_b)
    elif init == "random":
        theta, switch_probability = _random_initialization(n_windows, n_cells, seed)
    elif init == "supplied":
        theta = (
            np.full(n_cells, 0.5, dtype=np.float64)
            if initial_theta is None
            else np.clip(as_f64(initial_theta), 1e-12, 1.0 - 1e-12).copy()
        )
        switch_probability = (
            np.full(n_windows, 0.5, dtype=np.float64)
            if initial_switch is None
            else np.clip(as_f64(initial_switch), 1e-12, 1.0 - 1e-12).copy()
        )
        if theta.shape != (n_cells,):
            raise ValueError("initial_theta must have one value per cell")
        if switch_probability.shape != (n_windows,):
            raise ValueError("initial_switch must have one value per window")
    else:
        raise ValueError("init must be correlation, symmetric, random, or supplied")
    theta_start = init
    initial_theta_kept = theta.copy()
    initial_switch_kept = switch_probability.copy()
    clip = PHASING_CLIP_C if clipped else None
    trace = [observed_log_likelihood(allele_a, allele_b, theta, switch_probability)]
    q_trace: list[float] = []
    n_iterations = 0
    for _ in range(max_iterations):
        gamma1, _, _, _ = _responsibilities(
            allele_a, allele_b, theta, switch_probability
        )
        weighted_depth = np.sum(depth, axis=0)
        maternal = gamma1 @ allele_a + (1.0 - gamma1) @ allele_b
        theta_new = np.where(
            weighted_depth > 0.0,
            maternal / np.maximum(weighted_depth, 1.0),
            theta,
        )
        theta_new = np.clip(theta_new, 1e-12, 1.0 - 1e-12)
        # The printed p update conditions on Θ^{(t)}, not on Θ^{(t+1)}.
        switch_new = _update_probabilities(
            allele_a, allele_b, theta, switch_probability, clip
        )
        q_old = _q_function(allele_a, allele_b, gamma1, theta, switch_probability)
        q_new = _q_function(allele_a, allele_b, gamma1, theta_new, switch_new)
        increase = q_new - q_old
        q_trace.append(float(increase))
        ell_new = observed_log_likelihood(allele_a, allele_b, theta_new, switch_new)
        # The reference M-step ascends Q and ell. The historical logit clip is
        # not that M-step, so a decrease is recorded and is not raised there.
        if not clipped and increase < -DECREASE_BUG_TOLERANCE:
            raise RuntimeError("phasing M-step decreased Q at fixed responsibilities")
        if not clipped and trace[-1] - ell_new > DECREASE_BUG_TOLERANCE:
            raise RuntimeError("phasing EM decreased the observed-data log-likelihood")
        theta = theta_new
        switch_probability = switch_new
        trace.append(ell_new)
        n_iterations += 1
        if relative_change(ell_new, trace[-2]) < tolerance:
            break
    name = "phasing_em_clipped" if clipped else "phasing_em"
    return PhasingResult(
        theta=theta,
        switch_probability=switch_probability,
        log_likelihood_trace=trace,
        q_increase_trace=q_trace,
        n_iterations=n_iterations,
        clipped=clipped,
        provenance=provenance(
            seed, name, tolerance=tolerance, max_iterations=max_iterations, init=theta_start,
        ),
        initial_theta=initial_theta_kept,
        initial_switch=initial_switch_kept,
        formulation="historical-option" if clipped else "corrected",
    )


def phasing_em(allele_a, allele_b, **kwargs) -> PhasingResult:
    """Reference EM. No logit clip."""
    return fit_phasing(allele_a, allele_b, clipped=False, **kwargs)


def phasing_em_clipped(allele_a, allele_b, **kwargs) -> PhasingResult:
    """Historical option. Logit clip at ``C = 100``."""
    return fit_phasing(allele_a, allele_b, clipped=True, **kwargs)
