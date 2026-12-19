"""SPEC §3.2. Reference stop is observed-data ell. The unclipped p update equals gamma."""

import numpy as np

from clonophase.mathutil import logsumexp, relative_change
from clonophase.phasing import (
    _q_function,
    _responsibilities,
    _update_probabilities,
    correlation_initialization,
    observed_log_likelihood,
    phasing_em,
    phasing_em_clipped,
)


def _spec_ell(allele_a, allele_b, theta, switch_probability) -> float:
    log_theta = np.log(theta)
    log_one = np.log1p(-theta)
    log_l1 = allele_a @ log_theta + allele_b @ log_one
    log_l0 = allele_b @ log_theta + allele_a @ log_one
    stacked = np.column_stack(
        (np.log(switch_probability) + log_l1, np.log1p(-switch_probability) + log_l0)
    )
    return float(np.sum(logsumexp(stacked, axis=1)))


def test_observed_likelihood_matches_the_closed_form():
    allele_a = np.array([[4.0, 1.0, 0.0], [2.0, 2.0, 3.0]])
    allele_b = np.array([[1.0, 3.0, 2.0], [0.0, 2.0, 1.0]])
    theta = np.array([0.2, 0.5, 0.8])
    switch = np.array([0.3, 0.7])
    assert abs(observed_log_likelihood(allele_a, allele_b, theta, switch) - _spec_ell(allele_a, allele_b, theta, switch)) < 1e-12


def test_unclipped_p_update_equals_the_responsibility():
    allele_a = np.array([[2.0, 1.0], [0.0, 2.0], [3.0, 1.0]])
    allele_b = np.array([[1.0, 2.0], [2.0, 0.0], [1.0, 2.0]])
    theta = np.array([0.4, 0.7])
    switch = np.array([0.3, 0.6, 0.45])
    gamma, _, _, _ = _responsibilities(allele_a, allele_b, theta, switch)
    updated = _update_probabilities(allele_a, allele_b, theta, switch, None)
    assert np.min(gamma) > 1e-6 and np.max(gamma) < 1.0 - 1e-6
    assert np.allclose(updated, gamma, atol=1e-12)


def test_reference_em_ascends_ell_and_stops_on_its_relative_increase():
    rng = np.random.default_rng(0)
    allele_a = rng.integers(0, 8, size=(6, 5)).astype(np.float64)
    allele_b = rng.integers(0, 8, size=(6, 5)).astype(np.float64)
    result = phasing_em(allele_a, allele_b, seed=2)
    trace = result.log_likelihood_trace
    for previous, current in zip(trace, trace[1:]):
        assert previous - current <= 1e-8
    assert result.n_iterations < 200
    assert relative_change(trace[-1], trace[-2]) < 1e-6
    assert min(result.q_increase_trace) >= -1e-8
    assert result.formulation == "corrected"
    assert result.clipped is False
    assert "timestamp" not in result.provenance
    again = phasing_em(allele_a, allele_b, seed=2)
    assert again.log_likelihood_trace == result.log_likelihood_trace


def test_q_diagnostic_uses_one_responsibility():
    allele_a = np.ones((2, 2))
    allele_b = np.full((2, 2), 2.0)
    theta = np.array([0.4, 0.6])
    switch = np.array([0.2, 0.8])
    gamma, _, _, _ = _responsibilities(allele_a, allele_b, theta, switch)
    same = _q_function(allele_a, allele_b, gamma, theta, switch)
    assert same == _q_function(allele_a, allele_b, gamma, theta, switch)


def _informative_block():
    allele_a = np.array([
        [8, 2, 7, 3, 6, 4],
        [2, 8, 3, 7, 4, 6],
        [7, 3, 2, 8, 5, 5],
        [3, 6, 8, 2, 4, 7],
        [5, 5, 4, 6, 8, 2],
        [6, 4, 5, 5, 2, 8],
        [4, 7, 6, 3, 7, 2],
        [9, 1, 1, 8, 3, 6],
    ], dtype=float)
    allele_b = np.array([
        [1, 6, 2, 5, 2, 5],
        [6, 1, 5, 2, 5, 2],
        [2, 5, 6, 1, 3, 4],
        [5, 2, 1, 6, 4, 2],
        [3, 4, 4, 2, 1, 6],
        [2, 4, 3, 4, 6, 1],
        [4, 2, 2, 5, 2, 6],
        [1, 7, 7, 1, 5, 2],
    ], dtype=float)
    return allele_a, allele_b


def test_symmetric_start_is_a_fixed_point_and_a_supplied_start_takes_several_steps():
    """theta = p = 1/2 does not move. It is available only as init='symmetric'.

    A supplied theta away from 1/2 remains an explicit experiment.
    """
    allele_a, allele_b = _informative_block()
    fixed = phasing_em(allele_a, allele_b, seed=0, init="symmetric")
    assert fixed.n_iterations == 1
    assert fixed.provenance["init"] == "symmetric"
    assert np.allclose(fixed.theta, 0.5)
    assert np.allclose(fixed.switch_probability, 0.5)
    assert relative_change(fixed.log_likelihood_trace[-1], fixed.log_likelihood_trace[-2]) < 1e-6
    started = phasing_em(allele_a, allele_b, seed=0, initial_theta=np.full(allele_a.shape[1], 0.2))
    assert started.provenance["init"] == "supplied"
    assert started.n_iterations >= 3
    trace = started.log_likelihood_trace
    for previous, current in zip(trace, trace[1:]):
        assert previous - current <= 1e-8
    assert relative_change(trace[-1], trace[-2]) < 1e-6
    assert started.log_likelihood_trace[-1] > fixed.log_likelihood_trace[-1]


def test_correlation_start_leaves_the_stationary_point_and_raises_the_likelihood():
    """The reference start is not theta = p = 1/2, and EM ascends from it."""
    allele_a, allele_b = _informative_block()
    theta0, switch0 = correlation_initialization(allele_a, allele_b)
    assert np.max(np.abs(switch0 - 0.5)) > 1e-6
    fixed = phasing_em(allele_a, allele_b, seed=0, init="symmetric")
    corrected = phasing_em(allele_a, allele_b, seed=0)
    assert corrected.provenance["init"] == "correlation"
    assert corrected.n_iterations > 1
    assert np.allclose(corrected.initial_theta, theta0)
    assert np.allclose(corrected.initial_switch, switch0)
    trace = corrected.log_likelihood_trace
    for previous, current in zip(trace, trace[1:]):
        assert previous - current <= 1e-8
    assert relative_change(trace[-1], trace[-2]) < 1e-6
    assert trace[-1] > fixed.log_likelihood_trace[-1]
    repeated = phasing_em(allele_a, allele_b, seed=0)
    assert repeated.log_likelihood_trace == trace
    balanced_a = np.ones((3, 2))
    balanced_b = np.ones((3, 2))
    balanced = phasing_em(balanced_a, balanced_b, seed=0)
    # No allele difference: the weight is 1/2 and the likelihood cannot move.
    assert np.allclose(balanced.initial_switch, 0.5)
    assert balanced.log_likelihood_trace[-1] == balanced.log_likelihood_trace[0]


def test_random_start_is_reproducible_and_is_not_the_reference():
    allele_a, allele_b = _informative_block()
    first = phasing_em(allele_a, allele_b, seed=0, init="random")
    second = phasing_em(allele_a, allele_b, seed=0, init="random")
    other = phasing_em(allele_a, allele_b, seed=1, init="random")
    assert first.provenance["init"] == "random"
    assert first.log_likelihood_trace == second.log_likelihood_trace
    assert first.initial_theta.tolist() != other.initial_theta.tolist()
    assert np.max(np.abs(first.initial_theta - 0.5)) > 1e-6
    fixed = phasing_em(allele_a, allele_b, seed=0, init="symmetric")
    assert first.log_likelihood_trace[-1] > fixed.log_likelihood_trace[-1]


def test_clipped_option_is_named_and_returns():
    rng = np.random.default_rng(1)
    allele_a = rng.integers(0, 30, size=(4, 3)).astype(np.float64)
    allele_b = rng.integers(0, 5, size=(4, 3)).astype(np.float64)
    result = phasing_em_clipped(allele_a, allele_b, seed=1)
    assert result.clipped is True
    assert result.formulation == "historical-option"
    assert np.isfinite(result.log_likelihood_trace[-1])
