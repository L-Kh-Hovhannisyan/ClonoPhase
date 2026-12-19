"""SPEC §11.3. V3 enumeration, anchors, and Propositions B and C."""

from pathlib import Path

import numpy as np

from clonophase.enumerate import configuration_elbo, enumerate_simulation
from clonophase.matching import hungarian_assign
from clonophase.mathutil import log_nb_pmf, relative_change
from clonophase.metrics import (
    co_clustering,
    column_gap,
    mean_absolute_pair_deviation,
    minimum_configuration_tv,
    q_configuration_probabilities,
)
from clonophase.simulate import gen_v3_fixed_theta, symmetry_dataset
from clonophase.v3 import WGD_NOT_IDENTIFIED, fit_v3, size_factor_total

STATES = ((2, 0), (2, 1))


def _simulate(n_clones, seed=0):
    return gen_v3_fixed_theta(
        seed,
        n_blocks=2,
        n_cells=6,
        n_clones=n_clones,
        states=STATES,
        allele_depth=20,
        library_size=1.0,
        mu0=10.0,
        dispersion=0.1,
    )


def _fit(simulation, **kwargs):
    return fit_v3(
        simulation.allele_count,
        simulation.allele_depth,
        simulation.read_depth,
        simulation.states,
        n_clones=simulation.state_assignments.shape[1],
        library_size=simulation.library_size,
        mu0=simulation.mu0,
        dispersion=simulation.dispersion,
        seed=simulation.seed,
        **kwargs,
    )


def _distance(fit, exact):
    q_probabilities = q_configuration_probabilities(
        fit.pi, fit.u, exact.clone_assignments, exact.state_assignments
    )
    best = minimum_configuration_tv(
        q_probabilities, exact.posterior, exact.clone_assignments, exact.state_assignments
    )
    return best, q_probabilities


def test_k1_matches_the_enumerated_posterior_on_unequal_totals():
    simulation = _simulate(1, seed=3)
    exact = enumerate_simulation(simulation)
    assert exact.posterior.shape == (4,)
    assert abs(float(np.sum(exact.posterior)) - 1.0) < 1e-10
    one_sweep = _fit(simulation, max_iterations=1, tolerance=0.0)
    distance, q_probabilities = _distance(one_sweep, exact)
    assert distance["total_variation"] < 1e-6
    assert abs(float(np.sum(q_probabilities)) - 1.0) < 1e-8
    elbo = configuration_elbo(q_probabilities, exact.log_joints)
    assert abs(elbo - one_sweep.objective_trace[-1]) < 1e-6
    assert elbo <= exact.log_evidence + 1e-6
    assert np.allclose(exact.co_clustering, 1.0)
    assert mean_absolute_pair_deviation(co_clustering(one_sweep.pi), exact.co_clustering) < 1e-8
    for previous, current in zip(one_sweep.objective_trace, one_sweep.objective_trace[1:]):
        assert relative_change(current, previous) >= -1e-8


def test_k2_permutation_distance_is_recorded_and_the_elbo_is_monotone():
    simulation = _simulate(2, seed=3)
    exact = enumerate_simulation(simulation)
    assert exact.posterior.shape == (1024,)
    for cell in range(6):
        margin = float(np.sum(exact.posterior[exact.clone_assignments[:, cell] == 0]))
        assert abs(margin - 0.5) < 1e-8
    fit = _fit(simulation, max_iterations=30)
    distance, q_probabilities = _distance(fit, exact)
    assert distance["n_permutations"] == 2
    assert 0.0 <= distance["total_variation"] <= 1.0
    elbo = configuration_elbo(q_probabilities, exact.log_joints)
    assert abs(elbo - fit.objective_trace[-1]) < 1e-5
    assert elbo <= exact.log_evidence + 1e-6
    increases = [relative_change(new, old) for old, new in zip(fit.objective_trace, fit.objective_trace[1:])]
    assert min(increases) >= -1e-8
    mae = mean_absolute_pair_deviation(co_clustering(fit.pi), exact.co_clustering)
    assert np.isfinite(mae)
    assert fit.formulation == "extension"
    assert fit.model_name == "v3"
    assert fit.wgd_call is None
    assert fit.nb_form == "mean_dispersion"


def test_proposition_c_measurement_names_both_parameterizations():
    source = Path(__file__).resolve().parents[1].joinpath("examples", "measure_stage1.py").read_text(encoding="utf-8")
    assert "1.0 * mu0 * 2.0" in source
    assert "2.0 * mu0 * 1.0" in source
    assert "log_nb_pmf(counts, 1.0 * mu0 * 2.0, phi)" in source
    assert "log_nb_pmf(counts, 2.0 * mu0 * 1.0, phi)" in source


def test_propositions_b_and_c():
    mu0 = 10.0
    phi = 0.1
    counts = np.array([0.0, 3.0, 10.0, 40.0])
    assert np.max(np.abs(log_nb_pmf(counts, 1.0 * mu0 * 2.0, phi) - log_nb_pmf(counts, 2.0 * mu0 * 1.0, phi))) < 1e-10
    assert abs((1.0 * 2.0 * mu0) - (2.0 * 1.0 * mu0)) < 1e-12
    assert abs((1.0 * 1.0 * mu0) - mu0) < 1e-12
    # Recorded seed 1. Seed 0 draws a count nearer the smaller mean, so the
    # likelihood comparison is not true for every seed.
    count = int(np.random.default_rng(1).negative_binomial(1.0 / phi, 1.0 / (1.0 + phi * 2.0 * mu0)))
    assert count == 19
    assert float(log_nb_pmf(count, 2.0 * mu0, phi)) > float(log_nb_pmf(count, mu0, phi))
    gap = (1.0 * mu0 * 2.002) - (1.0 * mu0 * 2.001)
    assert abs(gap - mu0 * 1e-3) < 1e-12


def test_scale_anchor_none_does_not_call_whole_genome_duplication():
    simulation = _simulate(1, seed=1)
    fit = _fit(simulation, scale_anchor="none")
    assert fit.scale_anchor == "none"
    assert fit.message == WGD_NOT_IDENTIFIED
    assert fit.wgd_call is None
    assert np.allclose(fit.library_size, 1.0)
    assert not np.allclose(fit.library_size, size_factor_total(simulation.read_depth, simulation.mu0))
    try:
        fit_v3(
            simulation.allele_count, simulation.allele_depth, simulation.read_depth,
            simulation.states, n_clones=1, library_size=None, mu0=None, scale_anchor="none",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("scale_anchor none accepted missing numeric inputs")


def test_other_anchors_freeze_scale_and_do_not_emit_a_call():
    states = np.asarray([(1, 1), (2, 0)])
    allele = np.full((2, 4), 10.0)
    depth = np.full((2, 4), 20.0)
    reads = np.full((2, 4), 25.0)
    diploid = fit_v3(
        allele, depth, reads, states, n_clones=2, mu0=10.0, library_size=None,
        scale_anchor="diploid_blocks", diploid_blocks=[0], seed=0, max_iterations=3,
    )
    assert diploid.wgd_call is None
    assert np.isfinite(diploid.objective_trace[-1])
    assert np.allclose(diploid.u[0], np.array([[1.0, 0.0], [1.0, 0.0]]))
    reference = fit_v3(
        allele, depth, reads, states, n_clones=2, library_size=np.ones(4), mu0=None,
        scale_anchor="reference_mu0", diploid_cells=[0, 1], seed=0, max_iterations=2,
    )
    assert reference.wgd_call is None
    assert reference.mu0.shape == (2,)
    assert np.all(reference.mu0 > 0.0)
    truth = fit_v3(
        allele, depth, reads, states, n_clones=2, library_size=np.ones(4), mu0=np.full(2, 10.0),
        scale_anchor="simulator_truth", seed=0, max_iterations=1,
    )
    assert truth.wgd_call is None
    assert "frozen" in truth.message


def test_symmetry_and_checkpoint():
    simulation = _simulate(2, seed=6)
    frozen = _fit(simulation, init="symmetric", max_iterations=4, tolerance=0.0)
    assert column_gap(frozen.pi) < 1e-12
    assert column_gap(frozen.u) < 1e-12
    data = symmetry_dataset("v3", seed=11)
    separated = fit_v3(
        data["allele_count"], data["allele_depth"], data["read_depth"], data["states"],
        n_clones=2, library_size=data["library_size"], mu0=data["mu0"],
        dispersion=data["dispersion"], seed=11, init="reference", scale_anchor="simulator_truth",
    )
    assert column_gap(separated.pi) > 1e-3
    assert column_gap(separated.u) > 1e-3
    match = hungarian_assign(separated.pi, np.eye(2)[data["clone_labels"]])
    assert match["adjusted_rand_index"] == 1.0
    long_run = _fit(simulation, max_iterations=6, tolerance=0.0, init="reference")
    short_run = _fit(simulation, max_iterations=2, tolerance=0.0, init="reference")
    completed = len(short_run.objective_trace) - 1
    restored = fit_v3(
        simulation.allele_count, simulation.allele_depth, simulation.read_depth, simulation.states,
        n_clones=2, library_size=simulation.library_size, mu0=simulation.mu0,
        dispersion=simulation.dispersion, seed=99, max_iterations=max(0, 6 - completed),
        tolerance=0.0, initial_pi=short_run.pi, initial_u=short_run.u,
        scale_anchor="simulator_truth",
    )
    assert np.allclose(restored.pi, long_run.pi, atol=1e-8)
    assert np.allclose(restored.u, long_run.u, atol=1e-8)


def test_chunk_size_does_not_change_the_fit():
    simulation = _simulate(2, seed=2)
    fine = _fit(simulation, chunk=1, max_iterations=3, tolerance=0.0)
    coarse = _fit(simulation, chunk=32, max_iterations=3, tolerance=0.0)
    assert np.allclose(fine.pi, coarse.pi, atol=1e-12)
    assert np.allclose(fine.u, coarse.u, atol=1e-12)
