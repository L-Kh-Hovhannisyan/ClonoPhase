"""Dump the Stage 1 measurements as JSON.

Every value is computed in this process, or in a fresh process for the
scaling curve. Nothing is copied from the diploma.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np

from clonophase import SPEC_VERSION, __version__
from clonophase.baseline import independent_product
from clonophase.enumerate import configuration_elbo, enumerate_simulation, enumerate_v2
from clonophase.example_11_3 import run as run_example
from clonophase.matching import hungarian_assign
from clonophase.mathutil import (
    amplification,
    fixed_theta,
    log_nb_pmf,
    multinomial_probabilities,
    relative_change,
    softmax,
    softmax_jacobian_gradient,
)
from clonophase.metrics import (
    co_clustering,
    co_clustering_from_configs,
    column_gap,
    mean_absolute_pair_deviation,
    mean_uniform_tv,
    minimum_configuration_tv,
    q_configuration_probabilities,
)
from clonophase.phasing import phasing_em
from clonophase.scaling import run_isolated, scaling_curve_isolated
from clonophase.simulate import gen_v2_fixed_theta, gen_v3_fixed_theta, symmetry_dataset
from clonophase.v1 import enumerate_label_posterior, prior_mean, v1_gibbs, v1_hillclimb
from clonophase.v2 import (
    V2_PRINTED_STATUS,
    fit_v2_hard_elbo,
    fit_v2_plugin,
    hard_logit_gradient,
    hard_objective,
    plugin_euclidean_gradient,
    plugin_logit_gradient,
    plugin_objective,
    practical_parameters,
)
from clonophase.v3 import fit_v3

EQUAL = ((1, 1), (2, 0))
UNEQUAL = ((2, 0), (2, 1))


def _min_increase(trace) -> float:
    if len(trace) < 2:
        return None
    return float(min(relative_change(new, old) for old, new in zip(trace, trace[1:])))


def _v2_simulation(states, n_clones, seed):
    return gen_v2_fixed_theta(
        seed, n_blocks=2, n_cells=6, n_clones=n_clones, states=states,
        allele_depth=20, total_depth=40, block_lengths=np.ones(2),
    )


def _fit_record(fit, exact) -> dict:
    q_probabilities = q_configuration_probabilities(
        fit.pi, fit.u, exact.clone_assignments, exact.state_assignments
    )
    distance = minimum_configuration_tv(
        q_probabilities, exact.posterior, exact.clone_assignments, exact.state_assignments
    )
    elbo = configuration_elbo(q_probabilities, exact.log_joints)
    return {
        "model_name": fit.model_name,
        "formulation": fit.formulation,
        "objective": getattr(fit, "objective", "elbo"),
        "configuration_tv": distance["total_variation"],
        "unpermuted_configuration_tv": distance["unpermuted_total_variation"],
        "n_permutations": distance["n_permutations"],
        "permutation": distance["permutation"],
        "cocustering_mae": mean_absolute_pair_deviation(co_clustering(fit.pi), exact.co_clustering),
        "uniform_tv": mean_uniform_tv(fit.pi),
        "enumerated_elbo": elbo,
        "fit_objective": float(fit.objective_trace[-1]),
        "elbo_minus_evidence": elbo - exact.log_evidence,
        "min_relative_increase": _min_increase(fit.objective_trace),
        "n_iterations": fit.provenance["n_iterations"],
        "q_mass": float(np.sum(q_probabilities)),
        "posterior_mass": float(np.sum(exact.posterior)),
    }


def _exchangeability(exact) -> float:
    gaps = []
    k = int(exact.clone_assignments.max()) + 1
    for cell in range(exact.clone_assignments.shape[1]):
        for label in range(k):
            margin = float(np.sum(exact.posterior[exact.clone_assignments[:, cell] == label]))
            gaps.append(abs(margin - 1.0 / k))
    return float(max(gaps))


def measure_v1() -> dict:
    states = np.array([[1, 1], [2, 0], [0, 2]])
    assignments = np.array([[0, 1]])
    dna_labels = np.array([0, 0, 1, 1])
    dna_depth = np.full((1, 4), 30.0)
    rna_depth = np.full((1, 4), 30.0)
    dna_allele = np.array([[14.0, 16.0, 28.0, 27.0]])
    rna_allele = np.array([[15.0, 13.0, 29.0, 26.0]])
    frequencies = np.array([0.5, 0.5])
    exact = enumerate_label_posterior(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth,
        assignments, states, frequencies,
    )
    gibbs = v1_gibbs(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth,
        assignments, states, frequencies, seed=7, n_sweeps=2000,
    )
    kept = gibbs.label_samples[gibbs.burnin:]
    n_samples = kept.shape[0]
    worst = 0.0
    for index, assignment in enumerate(exact["assignments"]):
        count = int(np.sum(np.all(kept == assignment, axis=1)))
        posterior = float(exact["posterior"][index])
        if posterior < 1.0 / n_samples:
            continue
        worst = max(worst, abs(count / n_samples - posterior))
    hill = v1_hillclimb(
        np.zeros((1, 2)), np.zeros((1, 2)), np.array([0, 1]),
        np.zeros((1, 2)), np.zeros((1, 2)), assignments[:, :2], states[:2],
        seed=0, max_proposals=5,
    )
    marginal = np.zeros((4, 2))
    for index, assignment in enumerate(exact["assignments"]):
        for cell, label in enumerate(assignment):
            marginal[cell, label] += exact["posterior"][index]
    enumerated_pairs = co_clustering_from_configs(exact["posterior"], exact["assignments"])
    return {
        "posterior_mass_error": abs(float(np.sum(exact["posterior"])) - 1.0),
        "n_labelings": int(exact["assignments"].shape[0]),
        "gibbs_formulation": gibbs.formulation,
        "hillclimb_formulation": hill.formulation,
        "n_sweeps": 2000,
        "burnin": gibbs.burnin,
        "n_kept": int(n_samples),
        "effective_sample_size": gibbs.effective_sample_size,
        "max_abs_frequency_gap": worst,
        "n_rejected_gibbs": gibbs.n_rejected,
        "n_rejected_hillclimb_on_zero_depth": hill.n_rejected,
        "n_unused_draws": gibbs.n_unused_draws,
        "initial_theta": gibbs.initial_theta[0].tolist(),
        "prior_means": [prior_mean(state) for state in states],
        "cocustering_mae_gibbs_vs_enumerated": mean_absolute_pair_deviation(
            co_clustering(gibbs.label_probabilities), enumerated_pairs
        ),
        "accepts_all": gibbs.accepts_all,
    }


def measure_v2() -> dict:
    records = {}
    for name, states in (("equal", EQUAL), ("unequal", UNEQUAL)):
        records[name] = {}
        for n_clones, seed in ((1, 4), (2, 5)):
            simulation = _v2_simulation(states, n_clones, seed)
            exact = enumerate_simulation(simulation)
            hard = fit_v2_hard_elbo(
                simulation.allele_count, simulation.allele_depth, simulation.read_depth,
                simulation.states, simulation.block_lengths, n_clones=n_clones, seed=seed,
                max_iterations=30,
            )
            plugin = fit_v2_plugin(
                simulation.allele_count, simulation.allele_depth, simulation.read_depth,
                simulation.states, simulation.block_lengths, n_clones=n_clones, seed=seed,
                max_iterations=30,
            )
            records[name][f"K={n_clones}"] = {
                "exchangeability_max_abs": _exchangeability(exact),
                "n_configurations": int(exact.posterior.shape[0]),
                "hard": _fit_record(hard, exact),
                "plugin": _fit_record(plugin, exact),
            }
    simulation = _v2_simulation(UNEQUAL, 2, 6)
    allele, depth, reads = simulation.allele_count, simulation.allele_depth, simulation.read_depth
    theta, rho, fractions = practical_parameters(simulation.states, simulation.block_lengths)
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
    euclidean = plugin_euclidean_gradient(pi, u_probabilities, allele, depth, reads, theta, rho, fractions)
    dropped = softmax_jacobian_gradient(u_probabilities, euclidean + np.log(u_probabilities / 0.5) + 1.0)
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
    data = symmetry_dataset("v2", seed=11)
    separated = fit_v2_hard_elbo(
        data["allele_count"], data["allele_depth"], data["read_depth"],
        data["states"], data["block_lengths"], n_clones=2, seed=11,
    )
    frozen = fit_v2_hard_elbo(
        simulation.allele_count, simulation.allele_depth, simulation.read_depth,
        simulation.states, simulation.block_lengths, n_clones=2, seed=7,
        init="symmetric", max_iterations=4, tolerance=0.0,
    )
    match = hungarian_assign(separated.pi, np.eye(2)[data["clone_labels"]])
    float_rho = np.array([1.001, 1.501])
    f_rho = float(multinomial_probabilities([0, 1], float_rho, [0.5, 0.5])[0])
    f_twice = float(multinomial_probabilities([0, 1], 2.0 * float_rho, [0.5, 0.5])[0])
    f_bio = float(multinomial_probabilities([0, 1], np.array([2.001, 3.001]), [0.5, 0.5])[0])
    coupled = enumerate_v2(
        np.zeros((2, 1)), np.zeros((2, 1)), np.array([[10.0], [10.0]]),
        fixed_theta(np.asarray(UNEQUAL)), amplification(np.asarray(UNEQUAL), 1e-3), np.ones(2), 1,
    )
    return {
        "grid": records,
        "plugin_gradient_max_abs_error": float(np.max(np.abs(analytic - finite))),
        "plugin_likelihood_only_max_abs_error": float(np.max(np.abs(dropped - finite))),
        "hard_gradient_max_abs_error": float(np.max(np.abs(hard_analytic - hard_finite))),
        "symmetry_column_gap_pi": column_gap(frozen.pi),
        "symmetry_column_gap_u": column_gap(frozen.u),
        "symmetry_break_gap_pi": column_gap(separated.pi),
        "symmetry_break_gap_u": column_gap(separated.u),
        "symmetry_break_ari": match["adjusted_rand_index"],
        "symmetry_break_l1": match["l1_cost"],
        "f_rho": f_rho,
        "f_twice": f_twice,
        "f_biological": f_bio,
        "f_multiplicative_abs_gap": abs(f_rho - f_twice),
        "f_biological_abs_gap": abs(f_rho - f_bio),
        "coupled_zero_baf_product_tv": _product_tv(coupled),
        "v2_printed": V2_PRINTED_STATUS,
    }


def _product_tv(exact) -> float:
    from clonophase.metrics import total_variation

    assigned = exact.state_assignments
    n_states = int(assigned.max()) + 1
    marginals = []
    for block in range(assigned.shape[1]):
        marginal = np.zeros(n_states)
        for state in range(n_states):
            marginal[state] = float(np.sum(exact.posterior[assigned[:, block, 0] == state]))
        marginals.append(marginal)
    product = np.empty(exact.posterior.shape[0])
    for index, states in enumerate(assigned):
        value = 1.0
        for block in range(assigned.shape[1]):
            value *= marginals[block][int(states[block, 0])]
        product[index] = value
    return total_variation(product, exact.posterior)


def measure_v3() -> dict:
    out = {}
    for n_clones, seed in ((1, 3), (2, 3)):
        simulation = gen_v3_fixed_theta(
            seed, n_blocks=2, n_cells=6, n_clones=n_clones, states=UNEQUAL,
            allele_depth=20, library_size=1.0, mu0=10.0, dispersion=0.1,
        )
        exact = enumerate_simulation(simulation)
        fit = fit_v3(
            simulation.allele_count, simulation.allele_depth, simulation.read_depth,
            simulation.states, n_clones=n_clones, library_size=simulation.library_size,
            mu0=simulation.mu0, dispersion=simulation.dispersion, seed=seed,
            scale_anchor="none", max_iterations=1 if n_clones == 1 else 30,
            tolerance=0.0 if n_clones == 1 else 1e-6,
        )
        record = _fit_record(fit, exact)
        record["message"] = fit.message
        record["wgd_call"] = fit.wgd_call
        record["exchangeability_max_abs"] = _exchangeability(exact)
        record["n_configurations"] = int(exact.posterior.shape[0])
        out[f"K={n_clones}"] = record
    data = symmetry_dataset("v3", seed=11)
    separated = fit_v3(
        data["allele_count"], data["allele_depth"], data["read_depth"], data["states"],
        n_clones=2, library_size=data["library_size"], mu0=data["mu0"],
        dispersion=data["dispersion"], seed=11, scale_anchor="simulator_truth",
    )
    match = hungarian_assign(separated.pi, np.eye(2)[data["clone_labels"]])
    mu0, phi = 10.0, 0.1
    count = int(np.random.default_rng(1).negative_binomial(1.0 / phi, 1.0 / (1.0 + phi * 20.0)))
    out["symmetry_break_gap_pi"] = column_gap(separated.pi)
    out["symmetry_break_gap_u"] = column_gap(separated.u)
    out["symmetry_break_ari"] = match["adjusted_rand_index"]
    out["proposition_b_count_seed_1"] = count
    out["proposition_b_loglik_gap"] = float(log_nb_pmf(count, 20.0, phi) - log_nb_pmf(count, 10.0, phi))
    counts = np.array([0.0, 3.0, 10.0, 40.0])
    # (s, rho) = (1, 2) and (2, 1). Both means equal 2 * mu0. Evaluated separately.
    loglik_s1_rho2 = log_nb_pmf(counts, 1.0 * mu0 * 2.0, phi)
    loglik_s2_rho1 = log_nb_pmf(counts, 2.0 * mu0 * 1.0, phi)
    out["proposition_c_loglik_s1_rho2"] = [float(value) for value in loglik_s1_rho2]
    out["proposition_c_loglik_s2_rho1"] = [float(value) for value in loglik_s2_rho1]
    out["proposition_c_mean_s1_rho2"] = float(1.0 * mu0 * 2.0)
    out["proposition_c_mean_s2_rho1"] = float(2.0 * mu0 * 1.0)
    out["proposition_c_loglik_abs"] = float(np.max(np.abs(loglik_s1_rho2 - loglik_s2_rho1)))
    out["floor_mean_gap"] = 10.0 * 2.002 - 10.0 * 2.001
    return out


def measure_baseline() -> dict:
    from clonophase.metrics import total_variation

    simulation = gen_v3_fixed_theta(
        0, n_blocks=2, n_cells=6, n_clones=1, states=UNEQUAL,
        allele_depth=20, mu0=10.0, dispersion=0.1, library_size=1.0,
    )
    exact = enumerate_simulation(simulation)
    rho = amplification(simulation.states, 1e-3)
    product = independent_product(
        simulation.allele_count, simulation.allele_depth, simulation.read_depth,
        simulation.theta, rho, library_size=1.0, mu0=simulation.mu0,
        dispersion=simulation.dispersion, depth_model="nb",
    )
    coupled = gen_v2_fixed_theta(
        1, n_blocks=2, n_cells=6, n_clones=1, states=UNEQUAL, allele_depth=20, total_depth=80,
    )
    coupled_exact = enumerate_simulation(coupled)
    independent = independent_product(
        coupled.allele_count, coupled.allele_depth, coupled.read_depth,
        coupled.theta, amplification(coupled.states, 1e-3), depth_model="independent_log_rho",
    )

    def mean_tv(estimate, exact_posterior):
        assigned = exact_posterior.state_assignments[:, :, 0]
        n_states = int(assigned.max()) + 1
        values = []
        for block in range(assigned.shape[1]):
            marginal = np.zeros(n_states)
            for state in range(n_states):
                marginal[state] = float(np.sum(exact_posterior.posterior[assigned[:, block] == state]))
            values.append(total_variation(estimate[block], marginal))
        return float(np.mean(values))

    return {
        "v3_k1_product_tv": mean_tv(product, exact),
        "v2_unequal_independent_log_rho_tv": mean_tv(independent, coupled_exact),
        "note": "uniform prior makes an extra prior factor constant on V3; the multinomial normalizer does not factor",
    }


def measure_phasing() -> dict:
    rng = np.random.default_rng(0)
    allele_a = rng.integers(0, 8, size=(6, 5)).astype(np.float64)
    allele_b = rng.integers(0, 8, size=(6, 5)).astype(np.float64)
    # Archived Stage 1 measurement. init="symmetric" is the 0.1.2 stationary start.
    result = phasing_em(allele_a, allele_b, seed=2, init="symmetric")
    trace = result.log_likelihood_trace
    return {
        "formulation": result.formulation,
        "n_iterations": result.n_iterations,
        "final_log_likelihood": trace[-1],
        "min_relative_increase": _min_increase(trace),
        "min_q_increase": float(min(result.q_increase_trace)),
        "clipped": result.clipped,
    }


def measure_switch() -> dict:
    from scipy.special import gammaln

    probability_loh = 0.5 * (0.95 ** 20 + 0.05 ** 20)
    probability_balanced = 2.0 ** -20

    def log_bin(trials, probability):
        return float(gammaln(trials + 1) - gammaln(trials + 1) + trials * np.log(1.0 - probability))

    return {
        "P_a_given_L": probability_loh,
        "P_a_given_balanced": probability_balanced,
        "bayes_factor": probability_loh / probability_balanced,
        "log_P_a_given_L": float(np.log(probability_loh)),
        "mean_field_score": 0.5 * log_bin(20, 0.05) + 0.5 * log_bin(20, 0.95),
        "log_bin_balanced": log_bin(20, 0.5),
    }


def main() -> int:
    curve = scaling_curve_isolated()
    standard = run_isolated("v3", 200, 200, seed=0)
    plugin = run_isolated("v2_plugin", 200, 200, seed=0)
    machine = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    with open("/proc/meminfo", encoding="ascii") as handle:
        for line in handle:
            if line.startswith("MemTotal:"):
                machine["mem_total_kib"] = int(line.split()[1])
                break
    payload = {
        "spec_version": SPEC_VERSION,
        "package_version": __version__,
        "machine": machine,
        "example_11_3": run_example(0),
        "v1": measure_v1(),
        "v2": measure_v2(),
        "v3": measure_v3(),
        "baseline": measure_baseline(),
        "phasing": measure_phasing(),
        "switch_guard": measure_switch(),
        "scaling_curve": curve,
        "standard_v3": standard,
        "standard_v2_plugin": plugin,
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    path = str(Path(__file__).resolve().parents[1] / "stage1_measurements.json")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.write("\n")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
