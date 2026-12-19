"""SPEC §11.2. Plugin gradient, hard ELBO, equal and unequal catalogues."""

from fractions import Fraction

import numpy as np
import pytest

from clonophase.enumerate import (
    configuration_elbo,
    enumerate_simulation,
    enumerate_v2,
)
from clonophase.matching import hungarian_assign
from clonophase.mathutil import (
    amplification,
    block_fractions,
    fixed_theta,
    multinomial_probabilities,
    relative_change,
    softmax,
    softmax_jacobian_gradient,
)
from clonophase.metrics import (
    co_clustering,
    column_gap,
    mean_absolute_pair_deviation,
    minimum_configuration_tv,
    q_configuration_probabilities,
    total_variation,
)
from clonophase.simulate import gen_v2_fixed_theta, symmetry_dataset
from clonophase.v2 import (
    V2_PRINTED_STATUS,
    fit_v2_hard_elbo,
    fit_v2_plugin,
    hard_logit_gradient,
    hard_objective,
    initialize_logits,
    plugin_euclidean_gradient,
    plugin_logit_gradient,
    plugin_objective,
    practical_parameters,
)

EQUAL = ((1, 1), (2, 0))
UNEQUAL = ((2, 0), (2, 1))


def _simulate(states, n_clones, seed=0):
    return gen_v2_fixed_theta(
        seed,
        n_blocks=2,
        n_cells=6,
        n_clones=n_clones,
        states=states,
        allele_depth=20,
        total_depth=40,
        block_lengths=np.ones(2),
    )


def _pack(simulation):
    theta, rho, fractions = practical_parameters(simulation.states, simulation.block_lengths)
    return (
        simulation.allele_count,
        simulation.allele_depth,
        simulation.read_depth,
        theta,
        rho,
        fractions,
    )


def _q(result, exact):
    return q_configuration_probabilities(
        result.pi, result.u, exact.clone_assignments, exact.state_assignments
    )


def _product_marginal_tv(exact) -> float:
    """TV between the joint of Y and the product of its block marginals. K=1."""
    assigned = exact.state_assignments
    n_blocks = assigned.shape[1]
    n_states = int(assigned.max()) + 1
    marginals = []
    for block in range(n_blocks):
        marginal = np.zeros(n_states)
        for state in range(n_states):
            marginal[state] = float(np.sum(exact.posterior[assigned[:, block, 0] == state]))
        marginals.append(marginal)
    product = np.empty(exact.posterior.shape[0])
    for index, states in enumerate(assigned):
        value = 1.0
        for block in range(n_blocks):
            value *= marginals[block][int(states[block, 0])]
        product[index] = value
    return total_variation(product, exact.posterior)


def test_fixed_theta_fractions_and_block_weights():
    theta = fixed_theta(np.asarray(UNEQUAL))
    assert abs(theta[0] - float(Fraction(201, 202))) < 1e-12
    assert abs(theta[1] - float(Fraction(201, 302))) < 1e-12
    rho = amplification(np.asarray(UNEQUAL), 1e-3)
    assert np.allclose(rho, [1.001, 1.501])
    fractions = block_fractions(np.ones(2))
    assert np.allclose(fractions, [0.5, 0.5])


def test_multiplicative_and_biological_scale_identities():
    eps = Fraction(1, 1000)
    rho = (Fraction(1) + eps, Fraction(3, 2) + eps)
    doubled = (2 * rho[0], 2 * rho[1])
    biological = (Fraction(2) + eps, Fraction(3) + eps)

    def fraction_f1(pair):
        return pair[0] / (pair[0] + pair[1])

    assert fraction_f1(rho) == Fraction(1001, 2502)
    assert fraction_f1(doubled) == Fraction(1001, 2502)
    assert fraction_f1(biological) == Fraction(2001, 5002)
    gap = abs(fraction_f1(rho) - fraction_f1(biological))
    assert gap == Fraction(125, 3128751)
    float_rho = np.array([1.001, 1.501])
    float_gap = abs(
        multinomial_probabilities([0, 1], float_rho, [0.5, 0.5])[0]
        - multinomial_probabilities([0, 1], np.array([2.001, 3.001]), [0.5, 0.5])[0]
    )
    assert abs(
        multinomial_probabilities([0, 1], float_rho, [0.5, 0.5])[0]
        - multinomial_probabilities([0, 1], 2.0 * float_rho, [0.5, 0.5])[0]
    ) < 1e-12
    assert float_gap > 1e-5
    assert abs(float_gap - float(gap)) < 1e-12
    zero_floor = np.array([1.0, 1.5])
    assert abs(
        multinomial_probabilities([0, 1], zero_floor, [1.0, 1.0])[0]
        - multinomial_probabilities([0, 1], np.array([2.0, 3.0]), [1.0, 1.0])[0]
    ) < 1e-12
    equal_rho = amplification(np.asarray(EQUAL), 1e-3)
    biological_equal = amplification(np.asarray([(2, 2), (4, 0)]), 1e-3)
    base = multinomial_probabilities([0, 1], equal_rho, [1.0, 1.0])
    doubled_states = multinomial_probabilities([0, 1], biological_equal, [1.0, 1.0])
    assert np.allclose(base, [0.5, 0.5])
    assert np.allclose(base, doubled_states)


def test_reference_logits_are_drawn_once_per_clone_in_a_fixed_order():
    rng = np.random.default_rng(0)
    expected_pi = rng.normal(size=(6, 2))
    expected_u = rng.normal(size=(2, 2, 2))
    pi_logits, u_logits = initialize_logits(6, 2, 2, 2, 0, "reference")
    assert np.allclose(pi_logits, expected_pi)
    assert np.allclose(u_logits, expected_u)
    again_pi, again_u = initialize_logits(6, 2, 2, 2, 0, "reference")
    assert np.allclose(again_pi, pi_logits)
    zeros_pi, zeros_u = initialize_logits(6, 2, 2, 2, 0, "symmetric")
    assert np.all(zeros_pi == 0.0) and np.all(zeros_u == 0.0)


def test_enumerated_posterior_is_normalized_and_exchangeable():
    for states in (EQUAL, UNEQUAL):
        for n_clones in (1, 2):
            exact = enumerate_simulation(_simulate(states, n_clones))
            assert np.isfinite(exact.log_evidence)
            assert abs(float(np.sum(exact.posterior)) - 1.0) < 1e-10
            if n_clones == 2:
                assert exact.posterior.shape == (1024,)
                for cell in range(6):
                    margin = float(np.sum(exact.posterior[exact.clone_assignments[:, cell] == 0]))
                    assert abs(margin - 0.5) < 1e-8
            else:
                assert exact.posterior.shape == (4,)
                assert np.allclose(exact.co_clustering, 1.0)


def test_equal_total_joint_factors_and_unequal_total_joint_does_not():
    equal = enumerate_simulation(_simulate(EQUAL, 1, seed=1))
    assert _product_marginal_tv(equal) < 1e-8
    # A peaked draw can be a point mass, and a point mass factors. The coupling
    # check uses depth 0 so only the multinomial normalizer is informative.
    states = np.asarray(UNEQUAL)
    exact = enumerate_v2(
        np.zeros((2, 1)),
        np.zeros((2, 1)),
        np.array([[10.0], [10.0]]),
        fixed_theta(states),
        amplification(states, 1e-3),
        np.ones(2),
        n_clones=1,
    )
    assert _product_marginal_tv(exact) > 1e-2


def test_hard_elbo_matches_enumeration_and_one_sweep_does_not_decrease_it():
    simulation = _simulate(EQUAL, 1, seed=2)
    exact = enumerate_simulation(simulation)
    allele, depth, reads, theta, rho, fractions = _pack(simulation)
    initial = fit_v2_hard_elbo(
        allele, depth, reads, simulation.states, simulation.block_lengths,
        n_clones=1, seed=2, max_iterations=0,
    )
    one = fit_v2_hard_elbo(
        allele, depth, reads, simulation.states, simulation.block_lengths,
        n_clones=1, seed=2, max_iterations=1, tolerance=0.0,
    )
    q_initial = _q(initial, exact)
    q_one = _q(one, exact)
    elbo_initial = configuration_elbo(q_initial, exact.log_joints)
    elbo_one = configuration_elbo(q_one, exact.log_joints)
    assert relative_change(elbo_one, elbo_initial) >= -1e-8
    assert abs(elbo_one - one.objective_trace[-1]) < 1e-6
    assert elbo_one <= exact.log_evidence + 1e-6
    assert one.model_name == "v2_hard_elbo"
    assert one.formulation == "corrected"
    assert one.objective == "hard"


def test_k1_total_variation_is_exact_only_on_the_equal_catalogue():
    for states, require_exact in ((EQUAL, True), (UNEQUAL, False)):
        simulation = _simulate(states, 1, seed=4)
        exact = enumerate_simulation(simulation)
        fit = fit_v2_hard_elbo(
            simulation.allele_count, simulation.allele_depth, simulation.read_depth,
            simulation.states, simulation.block_lengths, n_clones=1, seed=4,
        )
        distance = minimum_configuration_tv(
            _q(fit, exact), exact.posterior, exact.clone_assignments, exact.state_assignments
        )
        assert distance["n_permutations"] == 1
        assert 0.0 <= distance["total_variation"] <= 1.0
        trace = fit.objective_trace
        for previous, current in zip(trace, trace[1:]):
            assert relative_change(current, previous) >= -1e-8
        if require_exact:
            assert distance["total_variation"] < 1e-6
        # V2-unequal at K=1 is recorded and is not gated at 1e-6.
        fit.objective_trace  # noqa: B018 — the unequal distance is asserted only as a probability.


def test_k2_distance_is_the_permutation_minimum_and_is_not_required_to_vanish():
    for states in (EQUAL, UNEQUAL):
        simulation = _simulate(states, 2, seed=5)
        exact = enumerate_simulation(simulation)
        fit = fit_v2_hard_elbo(
            simulation.allele_count, simulation.allele_depth, simulation.read_depth,
            simulation.states, simulation.block_lengths, n_clones=2, seed=5, max_iterations=30,
        )
        plugin = fit_v2_plugin(
            simulation.allele_count, simulation.allele_depth, simulation.read_depth,
            simulation.states, simulation.block_lengths, n_clones=2, seed=5, max_iterations=30,
        )
        distance = minimum_configuration_tv(
            _q(fit, exact), exact.posterior, exact.clone_assignments, exact.state_assignments
        )
        assert distance["n_permutations"] == 2
        assert 0.0 <= distance["total_variation"] <= 1.0
        mae = mean_absolute_pair_deviation(co_clustering(fit.pi), exact.co_clustering)
        swapped = fit.pi[:, ::-1]
        assert np.allclose(co_clustering(fit.pi), co_clustering(swapped))
        assert abs(mae - mean_absolute_pair_deviation(co_clustering(swapped), exact.co_clustering)) < 1e-12
        assert plugin.model_name == "v2_plugin"
        assert plugin.formulation == "historical"
        assert plugin.objective == "plugin"
        assert plugin.objective != fit.objective


def test_plugin_finite_difference_includes_the_kl_term():
    simulation = _simulate(UNEQUAL, 2, seed=6)
    allele, depth, reads, theta, rho, fractions = _pack(simulation)
    rng = np.random.default_rng(1)
    pi = softmax(rng.normal(size=(6, 2)))
    u_logits = rng.normal(size=(2, 2, 2))
    u_probabilities = softmax(u_logits)
    analytic = plugin_logit_gradient(pi, u_probabilities, allele, depth, reads, theta, rho, fractions)
    step = 1e-5
    finite = np.empty_like(u_logits)
    for index in np.ndindex(u_logits.shape):
        plus = u_logits.copy()
        minus = u_logits.copy()
        plus[index] += step
        minus[index] -= step
        finite[index] = (
            plugin_objective(pi, softmax(plus), allele, depth, reads, theta, rho, fractions)
            - plugin_objective(pi, softmax(minus), allele, depth, reads, theta, rho, fractions)
        ) / (2.0 * step)
    full_error = float(np.max(np.abs(analytic - finite)))
    euclidean = plugin_euclidean_gradient(pi, u_probabilities, allele, depth, reads, theta, rho, fractions)
    likelihood_only = euclidean + np.log(u_probabilities / 0.5) + 1.0
    dropped = softmax_jacobian_gradient(u_probabilities, likelihood_only)
    dropped_error = float(np.max(np.abs(dropped - finite)))
    assert full_error < 1e-4
    assert dropped_error > 1e-3
    hard_analytic = hard_logit_gradient(pi, u_probabilities, allele, depth, reads, theta, rho, fractions)
    hard_finite = np.empty_like(u_logits)
    for index in np.ndindex(u_logits.shape):
        plus = u_logits.copy()
        minus = u_logits.copy()
        plus[index] += step
        minus[index] -= step
        hard_finite[index] = (
            hard_objective(pi, softmax(plus), allele, depth, reads, theta, rho, fractions)
            - hard_objective(pi, softmax(minus), allele, depth, reads, theta, rho, fractions)
        ) / (2.0 * step)
    assert float(np.max(np.abs(hard_analytic - hard_finite))) < 1e-4


def test_symmetric_start_is_a_fixed_point_and_the_reference_start_breaks_it():
    simulation = _simulate(UNEQUAL, 2, seed=7)
    for fitter in (fit_v2_plugin, fit_v2_hard_elbo):
        frozen = fitter(
            simulation.allele_count, simulation.allele_depth, simulation.read_depth,
            simulation.states, simulation.block_lengths, n_clones=2, seed=7,
            init="symmetric", max_iterations=4, tolerance=0.0,
        )
        assert column_gap(frozen.pi) < 1e-12
        assert column_gap(frozen.u) < 1e-12
    data = symmetry_dataset("v2", seed=11)
    separated = fit_v2_hard_elbo(
        data["allele_count"], data["allele_depth"], data["read_depth"],
        data["states"], data["block_lengths"], n_clones=2, seed=11, init="reference",
    )
    assert column_gap(separated.pi) > 1e-3
    assert column_gap(separated.u) > 1e-3
    reference = np.eye(2)[data["clone_labels"]]
    match = hungarian_assign(separated.pi, reference)
    assert match["adjusted_rand_index"] == 1.0
    permutation = match["permutation"]
    for block in range(2):
        for clone in range(2):
            predicted = int(np.argmax(separated.u[block, clone]))
            truth = int(data["state_assignments"][block, permutation[clone]])
            assert predicted == truth


def test_checkpoint_continuation_matches_a_continuous_run():
    simulation = _simulate(UNEQUAL, 2, seed=8)
    kwargs = dict(
        n_clones=2, seed=8, tolerance=0.0,
    )
    arrays = (
        simulation.allele_count, simulation.allele_depth, simulation.read_depth,
        simulation.states, simulation.block_lengths,
    )
    long_run = fit_v2_hard_elbo(*arrays, max_iterations=6, **kwargs)
    short_run = fit_v2_hard_elbo(*arrays, max_iterations=2, **kwargs)
    completed = len(short_run.objective_trace) - 1
    restored = fit_v2_hard_elbo(
        *arrays, max_iterations=max(0, 6 - completed), tolerance=0.0, seed=99, n_clones=2,
        initial_pi=short_run.pi, initial_u=short_run.u,
    )
    assert restored.init == "checkpoint"
    assert np.allclose(restored.pi, long_run.pi, atol=1e-8)
    assert np.allclose(restored.u, long_run.u, atol=1e-8)


def test_plugin_and_hard_agree_across_chunk_sizes():
    simulation = _simulate(EQUAL, 1, seed=9)
    arrays = (
        simulation.allele_count, simulation.allele_depth, simulation.read_depth,
        simulation.states, simulation.block_lengths,
    )
    fine = fit_v2_plugin(*arrays, n_clones=1, seed=9, chunk=1, max_iterations=3, tolerance=0.0)
    coarse = fit_v2_plugin(*arrays, n_clones=1, seed=9, chunk=32, max_iterations=3, tolerance=0.0)
    assert np.allclose(fine.pi, coarse.pi, atol=1e-12)
    assert np.allclose(fine.u, coarse.u, atol=1e-12)


def test_printed_model_is_not_built_and_large_hard_enumeration_is_refused():
    assert V2_PRINTED_STATUS == "specified but not a standard experiment"
    import clonophase.v2 as v2_module

    assert not hasattr(v2_module, "fit_v2_printed")
    with pytest.raises(ValueError, match="T\\*\\*N|enumerates"):
        fit_v2_hard_elbo(
            np.ones((5, 2)),
            np.full((5, 2), 4.0),
            np.ones((5, 2)),
            [(0, 1), (1, 0), (1, 1), (2, 0)],
            np.ones(5),
            n_clones=1,
            max_iterations=1,
        )


def test_constructed_unequal_posterior_is_coupled():
    states = np.asarray(UNEQUAL)
    exact = enumerate_v2(
        np.zeros((2, 1)),
        np.zeros((2, 1)),
        np.array([[10.0], [10.0]]),
        fixed_theta(states),
        amplification(states, 1e-3),
        np.ones(2),
        n_clones=1,
    )
    assert _product_marginal_tv(exact) > 1e-2
