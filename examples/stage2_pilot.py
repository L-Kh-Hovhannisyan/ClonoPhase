"""Stage 2 feasibility pilot. This is not a new inference method.

The biological questions are whether V3 coordinate ascent separates a true
reciprocal haplotype swap from an allele flip that does not change copy
number, and whether it recovers a one-cell minority clone better than a
k-means baseline. Ground truth is the process that drew the counts.
No caller output is used as truth.

Draws use ``numpy.random.SeedSequence(20261217)``. They are not the four
generator streams in SPEC §11.4. The likelihood is the fixed-theta V3
likelihood, so the counts can be enumerated.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from clonophase import __version__
from clonophase.constants import EPS_RHO, SPEC_VERSION
from clonophase.enumerate import (
    configuration_elbo,
    enumerate_simulation,
)
from clonophase.mathutil import (
    amplification,
    fixed_theta,
    log_binom_pmf,
    log_nb_pmf,
    logsumexp,
)
from clonophase.metrics import co_clustering, mean_absolute_pair_deviation, q_configuration_probabilities
from clonophase.phasing import phasing_em
from clonophase.simulate import Simulation
from clonophase.v1 import _ess
from clonophase.v3 import WGD_NOT_IDENTIFIED, fit_v3

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "stage2_pilot_results.json"
PROTOCOL_SEED = 20261217
DATA_SEEDS = list(range(8))
DEPTHS = (10, 40)
MIRROR_STATES = ((2, 0), (0, 2))
CN_STATES = ((2, 0), (2, 1))
DISPERSION = 0.1


def _meminfo() -> dict:
    values = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:", "VmPeak:")):
            key, rest = line.split(":", 1)
            values[key] = float(rest.split()[0]) / 1024.0
    total = None
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            total = float(line.split()[1]) / 1024.0
    values["MemTotal_MiB"] = total
    return values


def _pair_scores(predicted, truth) -> dict:
    predicted = np.asarray(predicted)
    truth = np.asarray(truth)
    tp = fp = fn = tn = 0
    n_cells = truth.shape[0]
    for left in range(n_cells):
        for right in range(left + 1, n_cells):
            same_pred = bool(predicted[left] == predicted[right])
            same_truth = bool(truth[left] == truth[right])
            if same_pred and same_truth:
                tp += 1
            elif same_pred and not same_truth:
                fp += 1
            elif same_truth:
                fn += 1
            else:
                tn += 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = None
    if precision is not None and recall is not None and precision + recall > 0.0:
        f1 = 2.0 * precision * recall / (precision + recall)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_predicted_labels": int(np.unique(predicted).size),
        "n_truth_labels": int(np.unique(truth).size),
        "extra_clones": int(max(0, np.unique(predicted).size - np.unique(truth).size)),
    }


def _biological_coclustering(labels) -> np.ndarray:
    labels = np.asarray(labels)
    return (labels[:, None] == labels[None, :]).astype(np.float64)


def _draw(rng, labels, assignments, states, allele_depth, mu0, flip_cells) -> Simulation:
    catalogue = np.asarray(states, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    assignments = np.asarray(assignments, dtype=np.int64)
    theta = fixed_theta(catalogue)
    rho = amplification(catalogue, EPS_RHO)
    n_blocks, n_cells = assignments.shape[0], labels.shape[0]
    theta_cells = np.empty((n_blocks, n_cells), dtype=np.float64)
    for block in range(n_blocks):
        for cell, label in enumerate(labels):
            theta_cells[block, cell] = theta[assignments[block, int(label)]]
    depth = np.full((n_blocks, n_cells), int(allele_depth), dtype=np.int64)
    allele = rng.binomial(depth, theta_cells).astype(np.int64)
    for cell in flip_cells:
        allele[:, int(cell)] = depth[:, int(cell)] - allele[:, int(cell)]
    library = np.ones(n_cells, dtype=np.float64)
    baseline = np.full(n_blocks, float(mu0), dtype=np.float64)
    mean = np.empty((n_blocks, n_cells), dtype=np.float64)
    for cell, label in enumerate(labels):
        mean[:, cell] = library[cell] * baseline * rho[assignments[:, int(label)]]
    successes = np.full(mean.shape, 1.0 / DISPERSION)
    probability = 1.0 / (1.0 + DISPERSION * mean)
    reads = rng.negative_binomial(successes, probability).astype(np.int64)
    return Simulation(
        generator_name="gen_v3_fixed_theta",
        theta_source="fixed_prior_mean",
        seed=PROTOCOL_SEED,
        spec_version=SPEC_VERSION,
        states=catalogue,
        theta=theta,
        clone_labels=labels.copy(),
        state_assignments=assignments.copy(),
        allele_count=allele,
        allele_depth=depth,
        read_depth=reads,
        library_size=library,
        mu0=baseline,
        dispersion=DISPERSION,
        block_lengths=np.ones(n_blocks, dtype=np.float64),
    )


def _kmeans_labels(simulation, random_state: int) -> np.ndarray:
    depth = simulation.allele_depth.astype(np.float64)
    fraction = np.divide(
        simulation.allele_count,
        depth,
        out=np.full(depth.shape, 0.5, dtype=np.float64),
        where=depth > 0.0,
    )
    features = np.concatenate([fraction, np.log1p(simulation.read_depth.astype(np.float64))], axis=0).T
    center = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0.0] = 1.0
    features = (features - center) / scale
    if np.allclose(features, features[:1]):
        return np.zeros(features.shape[0], dtype=np.int64)
    model = KMeans(n_clusters=2, n_init=10, random_state=int(random_state))
    return model.fit_predict(features).astype(np.int64)


def _plugin_loglik(simulation, fit, cells, prior) -> float:
    theta = fit.theta
    rho = fit.rho
    total = 0.0
    for cell in cells:
        terms = []
        for clone, weight in enumerate(prior):
            block_total = np.log(weight)
            for block in range(simulation.allele_count.shape[0]):
                log_states = []
                for state in range(theta.shape[0]):
                    mean = float(simulation.library_size[cell] * simulation.mu0[block] * rho[state])
                    log_states.append(
                        np.log(fit.u[block, clone, state] + 1e-300)
                        + float(log_binom_pmf(
                            simulation.allele_count[block, cell],
                            simulation.allele_depth[block, cell],
                            theta[state],
                        ))
                        + float(log_nb_pmf(simulation.read_depth[block, cell], mean, DISPERSION))
                    )
                block_total += float(logsumexp(np.asarray(log_states)))
            terms.append(block_total)
        total += float(logsumexp(np.asarray(terms)))
    return total / len(cells)


def _group_mass(exact, group_a, group_b) -> float:
    labels = exact.clone_assignments
    left = labels[:, list(group_a)]
    right = labels[:, list(group_b)]
    left_same = np.all(left == left[:, :1], axis=1)
    right_same = np.all(right == right[:, :1], axis=1)
    differ = left[:, 0] != right[:, 0]
    return float(exact.posterior[left_same & right_same & differ].sum())


def _one_clone_mass(exact) -> float:
    labels = exact.clone_assignments
    one = np.array([np.unique(row).size == 1 for row in labels])
    return float(exact.posterior[one].sum())


def _fit_record(simulation, truth, n_clones: int, fit_seed: int) -> dict:
    started = time.perf_counter()
    fit = fit_v3(
        simulation.allele_count,
        simulation.allele_depth,
        simulation.read_depth,
        simulation.states,
        n_clones=n_clones,
        library_size=simulation.library_size,
        mu0=simulation.mu0,
        dispersion=simulation.dispersion,
        scale_anchor="simulator_truth",
        seed=fit_seed,
    )
    seconds = time.perf_counter() - started
    hard = np.argmax(fit.pi, axis=1)
    exact = enumerate_simulation(simulation, n_clones=n_clones)
    probabilities = q_configuration_probabilities(
        fit.pi, fit.u, exact.clone_assignments, exact.state_assignments
    )
    enumerated = configuration_elbo(probabilities, exact.log_joints)
    bio = _biological_coclustering(truth)
    return {
        "seconds": seconds,
        "n_iterations": int(fit.provenance["n_iterations"]),
        "objective": float(fit.objective_trace[-1]),
        "enumerated_elbo": float(enumerated),
        "elbo_minus_objective": float(enumerated - fit.objective_trace[-1]),
        "log_evidence": float(exact.log_evidence),
        "adjusted_rand_index": float(adjusted_rand_score(truth, hard)),
        "pairs": _pair_scores(hard, truth),
        "biological_coclustering_mae": mean_absolute_pair_deviation(co_clustering(fit.pi), bio),
        "exact_biological_coclustering_mae": mean_absolute_pair_deviation(exact.co_clustering, bio),
        "one_clone_posterior_mass": _one_clone_mass(exact),
        "posterior_entropy_nats": float(-np.sum(exact.posterior * np.log(np.maximum(exact.posterior, 1e-300)))),
        "max_atom": float(exact.posterior.max()),
    }


def _median(values):
    usable = [value for value in values if value is not None]
    if not usable:
        return None
    return float(np.median(np.asarray(usable, dtype=np.float64)))


def _summarize(rows: list[dict]) -> dict:
    def column(name):
        return [row[name] for row in rows]

    def pair_column(name):
        return [row["pairs"][name] for row in rows]

    return {
        "n": len(rows),
        "v3_ari_median": _median(column("v3_ari")),
        "kmeans_ari_median": _median(column("kmeans_ari")),
        "v3_f1_median": _median(pair_column("f1") and [row["pairs"]["f1"] for row in rows]),
        "kmeans_f1_median": _median([row["kmeans_pairs"]["f1"] for row in rows]),
        "v3_precision_median": _median([row["pairs"]["precision"] for row in rows]),
        "v3_recall_median": _median([row["pairs"]["recall"] for row in rows]),
        "kmeans_precision_median": _median([row["kmeans_pairs"]["precision"] for row in rows]),
        "kmeans_recall_median": _median([row["kmeans_pairs"]["recall"] for row in rows]),
        "v3_extra_clone_rate": float(np.mean([row["pairs"]["extra_clones"] > 0 for row in rows])),
        "kmeans_extra_clone_rate": float(np.mean([row["kmeans_pairs"]["extra_clones"] > 0 for row in rows])),
        "v3_biological_mae_median": _median(column("v3_biological_mae")),
        "exact_biological_mae_median": _median(column("exact_biological_mae")),
        "k2_minus_k1_log_evidence_median": _median(column("k2_minus_k1_log_evidence")),
        "heldout_k2_minus_k1_median": _median(column("heldout_k2_minus_k1")),
        "one_clone_mass_k2_median": _median(column("one_clone_mass_k2")),
        "split_group_mass_median": _median(column("split_group_mass")),
        "max_abs_elbo_gap": float(np.max(np.abs(column("elbo_gap_k2")))),
        "fit_seconds_sum": float(np.sum(column("fit_seconds"))),
    }


def _mirror_case(name: str):
    if name == "true_mirror":
        labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        assignments = np.array([[0, 1], [1, 0]], dtype=np.int64)
        states = MIRROR_STATES
        flip = ()
        groups = ((0, 1, 2), (3, 4, 5))
    elif name == "phase_error":
        labels = np.zeros(6, dtype=np.int64)
        assignments = np.array([[0], [0]], dtype=np.int64)
        states = MIRROR_STATES
        flip = (3, 4, 5)
        groups = ((0, 1, 2), (3, 4, 5))
    elif name == "cn_difference":
        labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        assignments = np.array([[0, 1], [0, 1]], dtype=np.int64)
        states = CN_STATES
        flip = ()
        groups = ((0, 1, 2), (3, 4, 5))
    else:
        raise KeyError(name)
    return labels, assignments, states, flip, groups


def _run_grid(streams) -> dict:
    names = ("true_mirror", "phase_error", "cn_difference")
    cursor = 0
    output = {}
    for name in names:
        output[name] = {}
        labels, assignments, states, flip, groups = _mirror_case(name)
        for depth in DEPTHS:
            rows = []
            mu0 = depth / 2.0
            for data_seed in DATA_SEEDS:
                rng = streams[cursor]
                cursor += 1
                full_labels = labels
                simulation = _draw(rng, full_labels, assignments, states, depth, mu0, flip)
                # Enumeration and the K=2 fit see the catalogue. Phase-error
                # truth stays one biological clone even though the catalogue
                # contains the opposite haplotype.
                k2 = _fit_record(simulation, full_labels, 2, 0)
                k1 = _fit_record(simulation, full_labels, 1, 0)
                exact_k2 = enumerate_simulation(simulation, n_clones=2)
                train = [0, 1, 3, 4]
                held = [2, 5]
                train_sim = _slice_cells(simulation, train)
                fit_k1 = fit_v3(
                    train_sim.allele_count, train_sim.allele_depth, train_sim.read_depth, train_sim.states,
                    n_clones=1, library_size=train_sim.library_size, mu0=train_sim.mu0,
                    dispersion=DISPERSION, scale_anchor="simulator_truth", seed=0,
                )
                fit_k2 = fit_v3(
                    train_sim.allele_count, train_sim.allele_depth, train_sim.read_depth, train_sim.states,
                    n_clones=2, library_size=train_sim.library_size, mu0=train_sim.mu0,
                    dispersion=DISPERSION, scale_anchor="simulator_truth", seed=0,
                )
                held_k1 = _plugin_loglik(simulation, fit_k1, held, np.ones(1))
                held_k2 = _plugin_loglik(simulation, fit_k2, held, np.full(2, 0.5))
                kmeans = _kmeans_labels(simulation, data_seed)
                rows.append({
                    "data_seed": data_seed,
                    "allele_depth": depth,
                    "mu0": mu0,
                    "v3_ari": k2["adjusted_rand_index"],
                    "kmeans_ari": float(adjusted_rand_score(full_labels, kmeans)),
                    "pairs": k2["pairs"],
                    "kmeans_pairs": _pair_scores(kmeans, full_labels),
                    "v3_biological_mae": k2["biological_coclustering_mae"],
                    "exact_biological_mae": k2["exact_biological_coclustering_mae"],
                    "k2_minus_k1_log_evidence": k2["log_evidence"] - k1["log_evidence"],
                    "heldout_k2_minus_k1": held_k2 - held_k1,
                    "one_clone_mass_k2": k2["one_clone_posterior_mass"],
                    "split_group_mass": _group_mass(exact_k2, groups[0], groups[1]),
                    "elbo_gap_k2": k2["elbo_minus_objective"],
                    "fit_seconds": k2["seconds"] + k1["seconds"],
                    "k2_iterations": k2["n_iterations"],
                    "k2_log_evidence": k2["log_evidence"],
                    "k1_log_evidence": k1["log_evidence"],
                    "max_atom": k2["max_atom"],
                })
            output[name][f"depth_{depth}"] = {"rows": rows, "summary": _summarize(rows)}
    if cursor != len(streams):
        raise RuntimeError("protocol streams were not consumed in the documented order")
    return output


def _slice_cells(simulation: Simulation, cells) -> Simulation:
    cells = np.asarray(cells, dtype=np.int64)
    return Simulation(
        generator_name=simulation.generator_name,
        theta_source=simulation.theta_source,
        seed=simulation.seed,
        spec_version=simulation.spec_version,
        states=simulation.states.copy(),
        theta=simulation.theta.copy(),
        clone_labels=simulation.clone_labels[cells].copy(),
        state_assignments=simulation.state_assignments.copy(),
        allele_count=simulation.allele_count[:, cells].copy(),
        allele_depth=simulation.allele_depth[:, cells].copy(),
        read_depth=simulation.read_depth[:, cells].copy(),
        library_size=simulation.library_size[cells].copy(),
        mu0=simulation.mu0.copy(),
        dispersion=simulation.dispersion,
        block_lengths=simulation.block_lengths.copy(),
    )


def _rare(streams) -> dict:
    output = {}
    cursor = 0
    labels = np.zeros(24, dtype=np.int64)
    labels[0] = 1
    assignments = np.array([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=np.int64)
    for depth in (15, 60):
        rows = []
        mu0 = depth / 2.0
        for data_seed in DATA_SEEDS:
            simulation = _draw(streams[cursor], labels, assignments, CN_STATES, depth, mu0, ())
            cursor += 1
            started = time.perf_counter()
            fit = fit_v3(
                simulation.allele_count, simulation.allele_depth, simulation.read_depth, simulation.states,
                n_clones=2, library_size=simulation.library_size, mu0=simulation.mu0,
                dispersion=DISPERSION, scale_anchor="simulator_truth", seed=0,
            )
            seconds = time.perf_counter() - started
            hard = np.argmax(fit.pi, axis=1)
            kmeans = _kmeans_labels(simulation, data_seed)
            rows.append({
                "data_seed": data_seed,
                "v3_ari": float(adjusted_rand_score(labels, hard)),
                "kmeans_ari": float(adjusted_rand_score(labels, kmeans)),
                "v3_pairs": _pair_scores(hard, labels),
                "kmeans_pairs": _pair_scores(kmeans, labels),
                "v3_rare_cell_label": int(hard[0]),
                "v3_majority_label": int(np.bincount(hard[1:]).argmax()),
                "kmeans_rare_cell_label": int(kmeans[0]),
                "kmeans_majority_label": int(np.bincount(kmeans[1:]).argmax()),
                "seconds": seconds,
            })
        for row in rows:
            row["v3_rare_separated"] = row["v3_rare_cell_label"] != row["v3_majority_label"]
            row["kmeans_rare_separated"] = row["kmeans_rare_cell_label"] != row["kmeans_majority_label"]
        output[f"depth_{depth}"] = {
            "rows": rows,
            "v3_ari_median": _median([row["v3_ari"] for row in rows]),
            "kmeans_ari_median": _median([row["kmeans_ari"] for row in rows]),
            "v3_rare_recall": float(np.mean([row["v3_rare_separated"] for row in rows])),
            "kmeans_rare_recall": float(np.mean([row["kmeans_rare_separated"] for row in rows])),
            "v3_f1_median": _median([row["v3_pairs"]["f1"] for row in rows]),
            "kmeans_f1_median": _median([row["kmeans_pairs"]["f1"] for row in rows]),
            "seconds_sum": float(np.sum([row["seconds"] for row in rows])),
        }
    if cursor != len(streams):
        raise RuntimeError("rare-clone streams were not consumed in order")
    return output


def _init_sweep(simulation) -> list[dict]:
    truth = simulation.clone_labels
    rows = []
    for fit_seed in DATA_SEEDS:
        record = _fit_record(simulation, truth, 2, fit_seed)
        rows.append({
            "fit_seed": fit_seed,
            "adjusted_rand_index": record["adjusted_rand_index"],
            "extra_clones": record["pairs"]["extra_clones"],
            "f1": record["pairs"]["f1"],
            "biological_mae": record["biological_coclustering_mae"],
            "elbo_gap": record["elbo_minus_objective"],
            "n_iterations": record["n_iterations"],
            "objective": record["objective"],
        })
    return rows


def _wgd_check(simulation) -> dict:
    fit = fit_v3(
        simulation.allele_count, simulation.allele_depth, simulation.read_depth, simulation.states,
        n_clones=1, library_size=1.0, mu0=simulation.mu0, dispersion=DISPERSION,
        scale_anchor="none", seed=0,
    )
    states = np.asarray([(2, 0), (4, 0)], dtype=np.int64)
    rho = amplification(states, EPS_RHO)
    return {
        "scale_anchor": "none",
        "message": fit.message,
        "wgd_call": fit.wgd_call,
        "message_is_not_identified": fit.message == WGD_NOT_IDENTIFIED,
        "rho_state_2_0": float(rho[0]),
        "rho_state_4_0": float(rho[1]),
        "twice_rho_state_2_0": float(2.0 * rho[0]),
        "biological_minus_twice": float(rho[1] - 2.0 * rho[0]),
    }


def _mean_identity() -> dict:
    counts = np.array([0, 3, 10, 40], dtype=np.float64)
    mu0 = 10.0
    left = log_nb_pmf(counts, 1.0 * mu0 * 2.0, DISPERSION)
    right = log_nb_pmf(counts, 2.0 * mu0 * 1.0, DISPERSION)
    return {
        "counts": counts.astype(int).tolist(),
        "loglik_s1_rho2": [float(value) for value in left],
        "loglik_s2_rho1": [float(value) for value in right],
        "max_abs_gap": float(np.max(np.abs(left - right))),
    }


def _phasing_record() -> dict:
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
    fixed = phasing_em(allele_a, allele_b, seed=0, init="symmetric")
    started = phasing_em(allele_a, allele_b, seed=0, initial_theta=np.full(allele_a.shape[1], 0.2))
    return {
        "symmetric_iterations": int(fixed.n_iterations),
        "symmetric_loglik": float(fixed.log_likelihood_trace[-1]),
        "supplied_iterations": int(started.n_iterations),
        "supplied_loglik": float(started.log_likelihood_trace[-1]),
        "supplied_relative_increases": [
            float((new - old) / max(1.0, abs(old)))
            for old, new in zip(started.log_likelihood_trace, started.log_likelihood_trace[1:])
        ],
    }


def _diagnosis_summary() -> dict:
    document = json.loads((ROOT / "v3_failure_diagnosis.json").read_text())
    restarts = document["restarts"]
    mae = np.array([row["cocustering_mae"] for row in restarts])
    tv = np.array([row["configuration_tv"] for row in restarts])
    ari = np.array([row["adjusted_rand_index"] for row in restarts])
    by_depth = {}
    for row in document["signal"]:
        key = f"depth_{row['allele_depth']}"
        by_depth.setdefault(key, []).append(row)
    signal = {}
    for key, rows in by_depth.items():
        signal[key] = {
            "n": len(rows),
            "mae_median": float(np.median([row["cocustering_mae"] for row in rows])),
            "ari_median": float(np.median([row["adjusted_rand_index"] for row in rows if row["adjusted_rand_index"] is not None])),
            "ari_max": float(np.max([row["adjusted_rand_index"] for row in rows if row["adjusted_rand_index"] is not None])),
            "mass_median": float(np.median([row["simulator_configuration_mass"] for row in rows])),
            "entropy_median": float(np.median([row["entropy_nats"] for row in rows])),
            "n_ari_1": int(sum(row["adjusted_rand_index"] == 1.0 for row in rows if row["adjusted_rand_index"] is not None)),
            "seeds_ari_below_1": [
                int(row["data_seed"]) for row in rows
                if row["adjusted_rand_index"] is not None and row["adjusted_rand_index"] < 1.0
            ],
        }
    depth20 = [row for row in document["signal"] if row["allele_depth"] == 20]
    return {
        "reference": document["stage1_reference"],
        "posterior": document["posterior"],
        "truth_initialization": {
            key: document["truth_initialization"][key]
            for key in (
                "configuration_tv", "cocustering_mae", "adjusted_rand_index",
                "n_iterations", "elbo_minus_evidence",
            )
        },
        "symmetric_initialization": document["symmetric_initialization"],
        "restarts": {
            "n": len(restarts),
            "mae_min": float(mae.min()),
            "mae_median": float(np.median(mae)),
            "tv_min": float(tv.min()),
            "tv_median": float(np.median(tv)),
            "tv_max": float(tv.max()),
            "ari_max": float(ari.max()),
            "n_ari_1": int(np.sum(ari == 1.0)),
            "n_mae_below_0_1": int(np.sum(mae < 0.1)),
        },
        "signal": signal,
        "depth_20_rows": depth20,
        "wrong_dispersion_ari": document["wrong_dispersion_on_seed3"]["adjusted_rand_index"],
        "wrong_dispersion_mae": document["wrong_dispersion_on_seed3"]["cocustering_mae"],
        "v2_data_fit": document["v3_fit_on_v2_multinomial_seed3"],
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, float):
        if not np.isfinite(value):
            return None
        return value
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    return value


def main() -> None:
    started = time.perf_counter()
    before = _meminfo()
    mirror_streams = np.random.SeedSequence(PROTOCOL_SEED).spawn(3 * len(DEPTHS) * len(DATA_SEEDS))
    rare_streams = np.random.SeedSequence(PROTOCOL_SEED + 1).spawn(2 * len(DATA_SEEDS))
    mirror = _run_grid([np.random.default_rng(child) for child in mirror_streams])
    # One phase-error matrix at depth 40, seed 0, refit from eight fit seeds.
    # The draw is repeated with the same child so the sweep matches row 0.
    phase_child = np.random.SeedSequence(PROTOCOL_SEED).spawn(3 * len(DEPTHS) * len(DATA_SEEDS))
    # Stream order is condition, then depth, then data seed.
    # phase_error is index 1, depth 40 is index 1, data seed 0 is index 0.
    phase_index = (1 * len(DEPTHS) + 1) * len(DATA_SEEDS)
    phase = _draw(
        np.random.default_rng(phase_child[phase_index]),
        np.zeros(6, dtype=np.int64),
        np.array([[0], [0]], dtype=np.int64),
        MIRROR_STATES,
        40,
        20.0,
        (3, 4, 5),
    )
    rare = _rare([np.random.default_rng(child) for child in rare_streams])
    wgd_draw = _draw(
        np.random.default_rng(PROTOCOL_SEED + 2),
        np.array([0, 0, 0, 1, 1, 1], dtype=np.int64),
        np.array([[0, 1], [1, 0]], dtype=np.int64),
        MIRROR_STATES,
        40,
        20.0,
        (),
    )
    mixed_ess, mixed_status = _ess(np.concatenate([np.ones(40), np.zeros(40)]))
    payload = {
        "package_version": __version__,
        "spec_version": SPEC_VERSION,
        "protocol_seed": PROTOCOL_SEED,
        "note": (
            "Synthetic feasibility pilot. Counts are drawn from the V3 likelihood "
            "with a controlled label design. This is not a tumor dataset and is "
            "not evidence of biological utility."
        ),
        "mirror": mirror,
        "phase_error_depth40_seed0_init_sweep": _init_sweep(phase),
        "rare_clone": rare,
        "wgd": _wgd_check(wgd_draw),
        "proposition_c": _mean_identity(),
        "phasing": _phasing_record(),
        "ess_alternating_binary": {"value": mixed_ess, "status": mixed_status},
        "diagnosis": _diagnosis_summary(),
        "memory_before_mib": before,
        "memory_after_mib": _meminfo(),
        "wall_seconds": time.perf_counter() - started,
    }
    OUT.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "wall_seconds": payload["wall_seconds"],
        "memory_after_mib": payload["memory_after_mib"],
        "true_mirror_40": mirror["true_mirror"]["depth_40"]["summary"],
        "phase_error_40": mirror["phase_error"]["depth_40"]["summary"],
        "cn_difference_40": mirror["cn_difference"]["depth_40"]["summary"],
        "true_mirror_10": mirror["true_mirror"]["depth_10"]["summary"],
        "phase_error_10": mirror["phase_error"]["depth_10"]["summary"],
        "rare": {key: {k: v for k, v in value.items() if k != "rows"} for key, value in rare.items()},
        "wgd": payload["wgd"],
        "proposition_c_gap": payload["proposition_c"]["max_abs_gap"],
        "phasing": payload["phasing"],
        "ess": payload["ess_alternating_binary"],
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
