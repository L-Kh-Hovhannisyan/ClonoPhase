"""SPEC §11.1. Statement 4.2, conjugacy, Gibbs versus hill climb, enumeration."""

import numpy as np
from scipy.special import gammaln

from clonophase.matching import brute_force_assignment_cost, hungarian_assign
from clonophase.v1 import (
    _ess,
    beta_prior,
    conditional_beta_parameters,
    enumerate_label_posterior,
    label_probabilities,
    prior_mean,
    prior_parameters,
    sufficient_statistics,
    v1_gibbs,
    v1_hillclimb,
)


def _binom_pmf(allele, depth, theta) -> float:
    return float(
        np.exp(
            gammaln(depth + 1.0)
            - gammaln(allele + 1.0)
            - gammaln(depth - allele + 1.0)
            + allele * np.log(theta)
            + (depth - allele) * np.log1p(-theta)
        )
    )


def test_statement_4_2_matches_a_direct_evaluation():
    theta = np.array([[0.5, 0.25]])
    assignments = np.array([[0, 1]])
    frequencies = np.array([0.5, 0.5])
    allele = np.array([[2.0]])
    depth = np.array([[2.0]])
    probabilities = label_probabilities(allele, depth, theta, assignments, frequencies)
    weight_0 = frequencies[0] * _binom_pmf(2, 2, 0.5)
    weight_1 = frequencies[1] * _binom_pmf(2, 2, 0.25)
    expected = np.array([weight_0, weight_1]) / (weight_0 + weight_1)
    assert np.max(np.abs(probabilities[0] - expected)) < 1e-10
    assert np.allclose(expected, [0.8, 0.2])


def test_statement_4_3_adds_integer_counts_to_the_prior():
    states = np.array([[1, 1], [2, 0]])
    assignments = np.array([[0, 1]])
    dna_labels = np.array([0, 0])
    rna_labels = np.array([0])
    dna_allele = np.array([[5.0, 6.0]])
    dna_depth = np.array([[10.0, 10.0]])
    rna_allele = np.array([[4.0]])
    rna_depth = np.array([[10.0]])
    alpha, beta = prior_parameters(states)
    maternal, paternal = sufficient_statistics(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, rna_labels, assignments, 2
    )
    posterior_alpha, posterior_beta = conditional_beta_parameters(alpha, beta, maternal, paternal)
    assert maternal[0, 0] == 15.0
    assert paternal[0, 0] == 15.0
    assert maternal[0, 1] == 0.0 and paternal[0, 1] == 0.0
    assert posterior_alpha[0, 0] == alpha[0] + 15.0
    assert posterior_beta[0, 0] == beta[0] + 15.0
    assert posterior_alpha[0, 1] == alpha[1]
    assert posterior_beta[0, 1] == beta[1]


def test_initial_theta_is_the_prior_mean_and_the_mode_is_at_the_boundary():
    alpha, beta = beta_prior((2, 0))
    assert (alpha, beta) == (2.0, 1.0)
    assert prior_mean((2, 0)) == 2.0 / 3.0
    assert abs(prior_mean((2, 0)) - 1.0) > 0.2
    alpha_zero, beta_zero = beta_prior((0, 2))
    assert alpha_zero == 1.0 and beta_zero == 1.01
    assert 0.0 < prior_mean((0, 2)) < 1.0
    try:
        beta_prior((0, 0))
    except ValueError:
        pass
    else:
        raise AssertionError("(0, 0) was accepted into the V1 catalogue")


def test_hillclimb_can_reject_and_gibbs_has_no_rejection():
    states = np.array([[1, 1], [2, 0]])
    assignments = np.array([[0, 1]])
    dna_labels = np.array([0, 1], dtype=np.int64)
    original = dna_labels.copy()
    zeros = np.zeros((1, 2))
    hill = v1_hillclimb(
        zeros, zeros, dna_labels, zeros, zeros, assignments, states, seed=0, max_proposals=5
    )
    gibbs = v1_gibbs(
        zeros, zeros, dna_labels, zeros, zeros, assignments, states, seed=0, n_sweeps=30
    )
    assert hill.model_name == "v1_hillclimb"
    assert hill.formulation == "historical"
    assert hill.n_rejected >= 1
    assert hill.accepts_all is False
    assert gibbs.model_name == "v1_gibbs"
    assert gibbs.formulation == "corrected"
    assert gibbs.accepts_all is True
    assert gibbs.n_rejected == 0
    assert gibbs.label_samples.shape == (30, 2)
    assert v1_gibbs is not v1_hillclimb
    assert np.array_equal(dna_labels, original)
    assert np.allclose(gibbs.initial_theta[0], [prior_mean(state) for state in states])


def test_unused_catalogue_pair_is_drawn_from_the_prior():
    states = np.array([[1, 1], [2, 0], [0, 2]])
    assignments = np.array([[0, 1]])
    rng = np.random.default_rng(0)
    dna_labels = np.array([0, 0, 1, 1])
    rna_depth = np.full((1, 4), 20.0)
    dna_depth = np.full((1, 4), 20.0)
    # Counts on the two used states. State 2 stays at (u, v) = (0, 0).
    dna_allele = np.array([[10.0, 10.0, 19.0, 18.0]])
    rna_allele = np.array([[9.0, 11.0, 20.0, 17.0]])
    finals = []
    unused_draws = []
    for seed in range(8):
        result = v1_gibbs(
            dna_allele, dna_depth, dna_labels, rna_allele, rna_depth,
            assignments, states, seed=seed, n_sweeps=4,
        )
        finals.append(result.theta[0, 2])
        unused_draws.append(result.n_unused_draws)
        assert np.allclose(result.initial_theta[0], [prior_mean(state) for state in states])
    assert min(unused_draws) > 0
    assert float(np.var(finals)) > 0.0
    assert not np.allclose(finals, prior_mean((0, 2)))
    del rng


def _v1c_counts():
    states = np.array([[1, 1], [2, 0], [0, 2]])
    assignments = np.array([[0, 1]])
    dna_labels = np.array([0, 0, 1, 1])
    dna_depth = np.full((1, 4), 30.0)
    rna_depth = np.full((1, 4), 30.0)
    dna_allele = np.array([[14.0, 16.0, 28.0, 27.0]])
    rna_allele = np.array([[15.0, 13.0, 29.0, 26.0]])
    return states, assignments, dna_labels, dna_allele, dna_depth, rna_allele, rna_depth


def test_gibbs_label_frequencies_agree_with_enumeration_up_to_monte_carlo_error():
    states, assignments, dna_labels, dna_allele, dna_depth, rna_allele, rna_depth = _v1c_counts()
    frequencies = np.array([0.5, 0.5])
    exact = enumerate_label_posterior(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth,
        assignments, states, frequencies,
    )
    assert abs(float(np.sum(exact["posterior"])) - 1.0) < 1e-10
    assert exact["assignments"].shape[0] == 16
    result = v1_gibbs(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth,
        assignments, states, frequencies, seed=7, n_sweeps=2000,
    )
    assert result.burnin == 400
    kept = result.label_samples[result.burnin :]
    assert kept.shape[0] == 1600
    n_samples = kept.shape[0]
    worst = 0.0
    for index, assignment in enumerate(exact["assignments"]):
        count = int(np.sum(np.all(kept == assignment, axis=1)))
        posterior = float(exact["posterior"][index])
        estimate = count / n_samples
        if posterior < 1.0 / n_samples:
            assert count <= 5
            continue
        standard_error = float(np.sqrt(posterior * (1.0 - posterior) / n_samples))
        gap = abs(estimate - posterior)
        worst = max(worst, gap)
        assert gap <= 4.0 * standard_error + 1.0 / n_samples
    # This chain stays on one labeling. Autocorrelation is undefined.
    # A finite ESS equal to n_kept would describe that stuck chain as mixed.
    assert result.ess_status == "constant_chain"
    assert not np.isfinite(result.effective_sample_size)
    assert result.n_rejected == 0
    # The interval above is the acceptance rule. ``worst`` is retained so a
    # failure message can be read off the traceback if the bound is edited.
    assert worst >= 0.0


def test_hillclimb_is_not_required_to_match_the_enumerated_posterior():
    states, assignments, dna_labels, dna_allele, dna_depth, rna_allele, rna_depth = _v1c_counts()
    hill = v1_hillclimb(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth,
        assignments, states, seed=1, max_proposals=30,
    )
    assert hill.formulation == "historical"
    assert hill.model_name != "v1_gibbs"


def test_gibbs_is_reproducible_for_a_fixed_seed():
    states, assignments, dna_labels, dna_allele, dna_depth, rna_allele, rna_depth = _v1c_counts()
    first = v1_gibbs(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth,
        assignments, states, seed=3, n_sweeps=25,
    )
    second = v1_gibbs(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth,
        assignments, states, seed=3, n_sweeps=25,
    )
    assert np.array_equal(first.label_samples, second.label_samples)
    assert np.allclose(first.theta, second.theta)


def test_hungarian_matches_brute_force_and_is_not_posterior_calibration():
    reference = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    permutation = np.array([2, 0, 1])
    predicted = reference[:, permutation]
    # predicted column k should match reference column permutation[k]
    # Rebuild predicted so column k equals reference column permutation[k].
    predicted = reference[:, permutation]
    assigned = hungarian_assign(predicted, reference)
    assert assigned["complexity"] == "O(K^3)"
    assert "not posterior calibration" in assigned["metric_role"]
    assert abs(assigned["l1_cost"] - brute_force_assignment_cost(predicted, reference)) < 1e-12
    assert assigned["l1_cost"] == 0.0
    rng = np.random.default_rng(0)
    left = rng.random((8, 4))
    right = rng.random((8, 4))
    left /= left.sum(axis=1, keepdims=True)
    right /= right.sum(axis=1, keepdims=True)
    match = hungarian_assign(left, right)
    assert abs(match["l1_cost"] - brute_force_assignment_cost(left, right)) < 1e-9


def test_constant_chain_ess_is_not_reported_as_the_sample_size():
    value, status = _ess(np.ones(80))
    assert status == "constant_chain"
    assert not np.isfinite(value)
    short, short_status = _ess(np.array([0.0, 1.0, 0.0]))
    assert short_status == "too_short"
    assert not np.isfinite(short)
    stuck = np.concatenate([np.ones(40), np.zeros(40)])
    mixed, mixed_status = _ess(stuck)
    assert mixed_status == "computed"
    assert 0.0 < mixed < 80.0
