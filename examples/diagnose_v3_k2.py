"""Diagnose the weak-signal V3 K=2 run from STAGE1_FINAL_REPORT.md.

The Stage 1 measurement used gen_v3_fixed_theta seed 3, two blocks, six cells,
states (2, 0) and (2, 1), allele depth 20, mu0 10, dispersion 0.1, and fit
seed 3. This script does not change the model. It compares the exact posterior
with refits from many initializations and with stronger draws from the same
generator.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from clonophase.enumerate import configuration_elbo, enumerate_simulation
from clonophase.matching import hungarian_assign
from clonophase.mathutil import relative_change
from clonophase.metrics import (
    co_clustering,
    mean_absolute_pair_deviation,
    minimum_configuration_tv,
    q_configuration_probabilities,
)
from clonophase.simulate import gen_v2_fixed_theta, gen_v3_fixed_theta
from clonophase.v3 import fit_v3

STATES = ((2, 0), (2, 1))


def _pair_means(matrix, labels):
    labels = np.asarray(labels)
    same = []
    different = []
    n_cells = labels.shape[0]
    for left in range(n_cells):
        for right in range(left + 1, n_cells):
            bucket = same if labels[left] == labels[right] else different
            bucket.append(float(matrix[left, right]))
    return {
        "same_clone_mean": float(np.mean(same)) if same else None,
        "different_clone_mean": float(np.mean(different)) if different else None,
        "n_same_pairs": len(same),
        "n_different_pairs": len(different),
    }


def _truth_factors(simulation):
    labels = simulation.clone_labels
    assignments = simulation.state_assignments
    n_blocks, n_clones = assignments.shape
    n_cells = labels.shape[0]
    n_states = simulation.states.shape[0]
    pi = np.full((n_cells, n_clones), 1e-8)
    for cell, label in enumerate(labels):
        pi[cell, int(label)] = 1.0
    pi /= pi.sum(axis=1, keepdims=True)
    latent = np.full((n_blocks, n_clones, n_states), 1e-8)
    for block in range(n_blocks):
        for clone in range(n_clones):
            latent[block, clone, int(assignments[block, clone])] = 1.0
    latent /= latent.sum(axis=2, keepdims=True)
    return pi, latent


def _record(fit, exact, labels):
    probabilities = q_configuration_probabilities(
        fit.pi, fit.u, exact.clone_assignments, exact.state_assignments
    )
    distance = minimum_configuration_tv(
        probabilities, exact.posterior, exact.clone_assignments, exact.state_assignments
    )
    enumerated = configuration_elbo(probabilities, exact.log_joints)
    match = hungarian_assign(fit.pi, np.eye(fit.pi.shape[1])[labels])
    q_pairs = co_clustering(fit.pi)
    return {
        "configuration_tv": distance["total_variation"],
        "unpermuted_configuration_tv": distance["unpermuted_total_variation"],
        "permutation": distance["permutation"],
        "cocustering_mae": mean_absolute_pair_deviation(q_pairs, exact.co_clustering),
        "elbo_minus_evidence": enumerated - exact.log_evidence,
        "fit_objective": float(fit.objective_trace[-1]),
        "enumerated_elbo": enumerated,
        "n_iterations": fit.provenance["n_iterations"],
        "min_relative_increase": float(
            min(relative_change(new, old) for old, new in zip(fit.objective_trace, fit.objective_trace[1:]))
        ) if len(fit.objective_trace) > 1 else None,
        "adjusted_rand_index": match["adjusted_rand_index"],
        "q_pairs_by_simulator_label": _pair_means(q_pairs, labels),
        "init": fit.init,
        "seed": fit.seed,
    }


def _posterior_summary(exact, simulation):
    posterior = exact.posterior
    log_post = np.log(np.maximum(posterior, 1e-300))
    entropy = float(-np.sum(posterior * log_post))
    labels = simulation.clone_labels
    assignments = simulation.state_assignments
    n_clones = int(labels.max()) + 1
    clone_assignments = exact.clone_assignments
    state_assignments = exact.state_assignments
    matched = np.zeros(posterior.shape[0], dtype=bool)
    permutations = [np.arange(n_clones)]
    if n_clones == 2:
        permutations.append(np.array([1, 0]))
    for perm in permutations:
        clone_ok = np.all(clone_assignments == perm[labels][None, :], axis=1)
        state_ok = np.ones(posterior.shape[0], dtype=bool)
        for block in range(assignments.shape[0]):
            for clone in range(n_clones):
                # Simulator puts state assignments[block, clone] on simulator clone `clone`.
                # That clone is reported under label perm[clone].
                state_ok &= state_assignments[:, block, perm[clone]] == int(assignments[block, clone])
        matched |= clone_ok & state_ok
    return {
        "entropy_nats": entropy,
        "max_atom": float(np.max(posterior)),
        "n_atoms_above_0_01": int(np.sum(posterior > 0.01)),
        "uniform_entropy_nats": float(np.log(posterior.shape[0])),
        "simulator_configuration_mass": float(np.sum(posterior[matched])),
        "exact_pairs_by_simulator_label": _pair_means(exact.co_clustering, labels),
        "n_configurations": int(posterior.shape[0]),
    }


def _fit_grid(simulation, *, fit_seed, init="reference", initial=None, max_iterations=30):
    kwargs = dict(
        allele=simulation.allele_count,
        depth=simulation.allele_depth,
        reads=simulation.read_depth,
        states=simulation.states,
        n_clones=2,
        library_size=simulation.library_size,
        mu0=simulation.mu0,
        dispersion=simulation.dispersion,
        seed=fit_seed,
        scale_anchor="none",
        max_iterations=max_iterations,
        init=init,
    )
    if initial is not None:
        kwargs["initial_pi"], kwargs["initial_u"] = initial
        kwargs["init"] = "reference"
    exact = enumerate_simulation(simulation)
    fit = fit_v3(
        kwargs.pop("allele"), kwargs.pop("depth"), kwargs.pop("reads"), kwargs.pop("states"), **kwargs
    )
    return _record(fit, exact, simulation.clone_labels), exact


def diagnose() -> dict:
    base = gen_v3_fixed_theta(
        3, n_blocks=2, n_cells=6, n_clones=2, states=STATES,
        allele_depth=20, library_size=1.0, mu0=10.0, dispersion=0.1,
    )
    reference, exact = _fit_grid(base, fit_seed=3, max_iterations=30)
    posterior = _posterior_summary(exact, base)
    restarts = []
    for fit_seed in range(24):
        record, _exact = _fit_grid(base, fit_seed=fit_seed)
        record["fit_seed"] = fit_seed
        restarts.append(record)
    truth, _exact = _fit_grid(base, fit_seed=0, initial=_truth_factors(base), max_iterations=30)
    symmetric, _exact = _fit_grid(base, fit_seed=0, init="symmetric", max_iterations=4)
    signal = []
    for allele_depth, mu0 in ((5, 2.0), (10, 5.0), (20, 10.0), (40, 20.0), (80, 40.0)):
        for data_seed in range(8):
            simulation = gen_v3_fixed_theta(
                data_seed, n_blocks=2, n_cells=6, n_clones=2, states=STATES,
                allele_depth=allele_depth, mu0=mu0, dispersion=0.1, library_size=1.0,
            )
            # Skip a draw that did not place both clones. ARI is then undefined as a recovery score.
            if len(set(simulation.clone_labels.tolist())) < 2:
                signal.append({
                    "allele_depth": allele_depth,
                    "mu0": mu0,
                    "data_seed": data_seed,
                    "both_clones_present": False,
                })
                continue
            record, exact_draw = _fit_grid(simulation, fit_seed=0)
            summary = _posterior_summary(exact_draw, simulation)
            signal.append({
                "allele_depth": allele_depth,
                "mu0": mu0,
                "data_seed": data_seed,
                "both_clones_present": True,
                "cocustering_mae": record["cocustering_mae"],
                "configuration_tv": record["configuration_tv"],
                "adjusted_rand_index": record["adjusted_rand_index"],
                "elbo_minus_evidence": record["elbo_minus_evidence"],
                "simulator_configuration_mass": summary["simulator_configuration_mass"],
                "entropy_nats": summary["entropy_nats"],
                "exact_same_clone_mean": summary["exact_pairs_by_simulator_label"]["same_clone_mean"],
                "exact_different_clone_mean": summary["exact_pairs_by_simulator_label"]["different_clone_mean"],
            })
    # Same model family, wrong dispersion plugged into the fitter.
    misspecified = gen_v3_fixed_theta(
        3, n_blocks=2, n_cells=6, n_clones=2, states=STATES,
        allele_depth=20, mu0=10.0, dispersion=0.1, library_size=1.0,
    )
    wrong = fit_v3(
        misspecified.allele_count, misspecified.allele_depth, misspecified.read_depth,
        misspecified.states, n_clones=2, library_size=misspecified.library_size,
        mu0=misspecified.mu0, dispersion=2.0, seed=3, scale_anchor="none",
    )
    wrong_exact = enumerate_simulation(misspecified)
    # Multinomial depths from the V2 generator, scored by the V3 negative binomial.
    multinomial = gen_v2_fixed_theta(
        3, n_blocks=2, n_cells=6, n_clones=2, states=STATES,
        allele_depth=20, total_depth=40,
    )
    v3_on_v2 = fit_v3(
        multinomial.allele_count, multinomial.allele_depth, multinomial.read_depth,
        multinomial.states, n_clones=2, library_size=np.ones(6), mu0=10.0,
        dispersion=0.1, seed=3, scale_anchor="none",
    )
    return {
        "stage1_reference": reference,
        "posterior": posterior,
        "restarts": restarts,
        "truth_initialization": truth,
        "symmetric_initialization": {
            "configuration_tv": symmetric["configuration_tv"],
            "cocustering_mae": symmetric["cocustering_mae"],
            "adjusted_rand_index": symmetric["adjusted_rand_index"],
            "n_iterations": symmetric["n_iterations"],
        },
        "signal": signal,
        "wrong_dispersion_on_seed3": _record(wrong, wrong_exact, misspecified.clone_labels),
        "v3_fit_on_v2_multinomial_seed3": {
            "adjusted_rand_index": hungarian_assign(
                v3_on_v2.pi, np.eye(2)[multinomial.clone_labels]
            )["adjusted_rand_index"],
            "n_iterations": v3_on_v2.provenance["n_iterations"],
            "fit_objective": float(v3_on_v2.objective_trace[-1]),
            "note": "V2 data are not enumerated under the V3 likelihood here. ARI is against simulator labels only.",
        },
    }


def main() -> int:
    payload = diagnose()
    path = str(Path(__file__).resolve().parents[1] / "v3_failure_diagnosis.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    finite = [row for row in payload["restarts"]]
    maes = [row["cocustering_mae"] for row in finite]
    aris = [row["adjusted_rand_index"] for row in finite]
    print(json.dumps({
        "path": path,
        "posterior_entropy": payload["posterior"]["entropy_nats"],
        "uniform_entropy": payload["posterior"]["uniform_entropy_nats"],
        "max_atom": payload["posterior"]["max_atom"],
        "simulator_mass": payload["posterior"]["simulator_configuration_mass"],
        "exact_pairs": payload["posterior"]["exact_pairs_by_simulator_label"],
        "reference_mae": payload["stage1_reference"]["cocustering_mae"],
        "reference_tv": payload["stage1_reference"]["configuration_tv"],
        "reference_ari": payload["stage1_reference"]["adjusted_rand_index"],
        "restart_mae_min": min(maes),
        "restart_mae_median": float(np.median(maes)),
        "restart_ari_max": max(aris),
        "n_restarts_ari_1": int(sum(value == 1.0 for value in aris)),
        "truth_mae": payload["truth_initialization"]["cocustering_mae"],
        "truth_tv": payload["truth_initialization"]["configuration_tv"],
        "truth_ari": payload["truth_initialization"]["adjusted_rand_index"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
