"""DNA-to-RNA baselines for the V1 investigation.

This script is an experiment. It does not change V1, V2, or V3. Clone indices
are the DNA label indices. RNA labels are used only for scoring. Streams come
from SeedSequence(20261219) and are not the four specification streams.

The dosage product and the agreement filter are standard combinations. They
are not a new estimator and they are not part of the reconstruction.
"""

from __future__ import annotations

import json
import resource
import time
import tracemalloc
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score

from clonophase import SPEC_VERSION, __version__
from clonophase.phasing import phasing_em
from clonophase.v1 import beta_prior, label_probabilities, prior_mean, v1_gibbs

ROOT = Path(__file__).resolve().parents[1]
SEED_SEQUENCE = 20261219
N_SWEEPS = 500
STATES = np.array([[2, 0], [0, 2]], dtype=np.int64)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    if isinstance(value, np.integer):
        return int(value)
    return value


def _safe_div(numerator, denominator):
    if denominator <= 0:
        return None
    return float(numerator / denominator)


def classification_metrics(y_true, y_pred, probabilities=None) -> dict:
    """Scores against DNA-identified clone indices. No label permutation."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n_clones = int(max(int(y_true.max(initial=0)), int(y_pred.max(initial=0))) + 1)
    counts = np.bincount(y_true, minlength=n_clones)
    present = np.flatnonzero(counts > 0)
    rare = int(present[np.argmin(counts[present])]) if present.size else 0
    per_class = []
    f1_values = []
    for clone in range(n_clones):
        tp = int(np.sum((y_pred == clone) & (y_true == clone)))
        fp = int(np.sum((y_pred == clone) & (y_true != clone)))
        fn = int(np.sum((y_pred != clone) & (y_true == clone)))
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        if precision is None or recall is None or precision + recall == 0.0:
            f1 = None
        else:
            f1 = float(2.0 * precision * recall / (precision + recall))
            f1_values.append(f1)
        per_class.append({"precision": precision, "recall": recall, "f1": f1, "support": int(counts[clone])})
    predicted_frequency = np.bincount(y_pred, minlength=n_clones) / y_true.shape[0]
    true_frequency = counts / y_true.shape[0]
    covered = None
    result = {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(np.mean(f1_values)) if f1_values else None,
        "adjusted_rand_index": float(adjusted_rand_score(y_true, y_pred)) if y_true.shape[0] > 1 else None,
        "rare_clone": rare,
        "rare_precision": per_class[rare]["precision"],
        "rare_recall": per_class[rare]["recall"],
        "frequency_l1": float(np.sum(np.abs(predicted_frequency - true_frequency))),
        "per_class": per_class,
        "brier": None,
        "ece": None,
        "fraction_above_0_99": None,
    }
    if probabilities is not None:
        probabilities = np.asarray(probabilities, dtype=np.float64)
        one_hot = np.eye(probabilities.shape[1], dtype=np.float64)[y_true]
        result["brier"] = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
        confidence = probabilities.max(axis=1)
        result["fraction_above_0_99"] = float(np.mean(confidence >= 0.99))
        correct = (probabilities.argmax(axis=1) == y_true).astype(np.float64)
        edges = np.linspace(0.0, 1.0, 6)
        total = 0.0
        weight_sum = 0
        for left, right in zip(edges[:-1], edges[1:]):
            if right == 1.0:
                chosen = (confidence >= left) & (confidence <= right)
            else:
                chosen = (confidence >= left) & (confidence < right)
            weight = int(np.sum(chosen))
            if weight == 0:
                continue
            total += weight * abs(float(np.mean(confidence[chosen])) - float(np.mean(correct[chosen])))
            weight_sum += weight
        result["ece"] = float(total / weight_sum) if weight_sum else None
    return result


def hungarian_accuracy(y_true, y_pred) -> float:
    """Accuracy after the optimal permutation. Used only for unsupervised fits."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n_clones = int(max(y_true.max(), y_pred.max()) + 1)
    cost = np.zeros((n_clones, n_clones), dtype=np.float64)
    for truth in range(n_clones):
        for pred in range(n_clones):
            cost[truth, pred] = -np.sum((y_true == truth) & (y_pred == pred))
    row, col = linear_sum_assignment(cost)
    mapping = {int(pred): int(truth) for truth, pred in zip(row, col)}
    mapped = np.array([mapping[int(label)] for label in y_pred], dtype=np.int64)
    return float(np.mean(mapped == y_true))


def _check_metrics():
    scores = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
    assert abs(scores["accuracy"] - 0.75) < 1e-12
    assert abs(scores["per_class"][0]["recall"] - 0.5) < 1e-12
    assert abs(scores["per_class"][1]["precision"] - (2.0 / 3.0)) < 1e-12
    assert abs(scores["frequency_l1"] - 0.5) < 1e-12
    assert hungarian_accuracy(np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])) == 1.0


def _draw_labels(rng, n_cells, probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities = probabilities / probabilities.sum()
    return rng.choice(probabilities.shape[0], size=n_cells, p=probabilities)


def _binomial_matrix(rng, theta_by_cell, depth):
    """``theta_by_cell`` is ``(n_segments, n_cells)``. ``depth`` is a scalar or the same shape."""
    if np.isscalar(depth):
        depth = np.full(theta_by_cell.shape, int(depth), dtype=np.int64)
    else:
        depth = np.asarray(depth, dtype=np.int64)
    allele = np.zeros(theta_by_cell.shape, dtype=np.int64)
    positive = depth > 0
    allele[positive] = rng.binomial(depth[positive], theta_by_cell[positive])
    return allele, depth


def _segment_theta(labels, assignments, theta_state):
    """``theta_state`` is ``(n_states,)`` or ``(n_segments, n_states)``."""
    n_segments = assignments.shape[0]
    out = np.empty((n_segments, labels.shape[0]), dtype=np.float64)
    shared = np.asarray(theta_state).ndim == 1
    for segment in range(n_segments):
        for cell, label in enumerate(labels):
            state = assignments[segment, label]
            out[segment, cell] = theta_state[state] if shared else theta_state[segment, state]
    return out


def _mask_rna(rng, allele, depth, keep_probability):
    if keep_probability >= 1.0:
        return allele.copy(), depth.copy()
    keep = rng.random(depth.shape) < keep_probability
    masked_depth = np.where(keep, depth, 0)
    masked_allele = np.where(keep, allele, 0)
    return masked_allele, masked_depth


def _dna_theta(dna_allele, dna_depth, dna_labels, assignments, states):
    """Posterior mean of each segment-state beta, DNA cells only."""
    n_segments, n_states = assignments.shape[0], states.shape[0]
    theta = np.empty((n_segments, n_states), dtype=np.float64)
    for state_index, state in enumerate(states):
        alpha, beta = beta_prior(tuple(int(part) for part in state))
        for segment in range(n_segments):
            clones = np.flatnonzero(assignments[segment] == state_index)
            chosen = np.isin(dna_labels, clones)
            maternal = float(np.sum(dna_allele[segment, chosen])) if np.any(chosen) else 0.0
            total = float(np.sum(dna_depth[segment, chosen])) if np.any(chosen) else 0.0
            theta[segment, state_index] = (alpha + maternal) / (alpha + beta + total)
    return theta


def _map_from_probabilities(probabilities):
    return np.argmax(probabilities, axis=1).astype(np.int64)


def plugin_assignment(dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, assignments, states, frequencies):
    theta = _dna_theta(dna_allele, dna_depth, dna_labels, assignments, states)
    probabilities = label_probabilities(rna_allele, rna_depth, theta, assignments, frequencies)
    return _map_from_probabilities(probabilities), probabilities, theta


def nearest_centroid(dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, frequencies):
    n_clones = int(dna_labels.max()) + 1
    n_segments = dna_allele.shape[0]
    centroid = np.full((n_segments, n_clones), 0.5, dtype=np.float64)
    for clone in range(n_clones):
        chosen = dna_labels == clone
        if not np.any(chosen):
            continue
        total = np.sum(dna_depth[:, chosen], axis=1)
        maternal = np.sum(dna_allele[:, chosen], axis=1)
        positive = total > 0
        centroid[positive, clone] = maternal[positive] / total[positive]
    centroid = np.clip(centroid, 1e-6, 1.0 - 1e-6)
    probabilities = label_probabilities(rna_allele, rna_depth, centroid, np.arange(n_clones)[None, :].repeat(n_segments, axis=0), frequencies)
    return _map_from_probabilities(probabilities), probabilities


def pooled_assignment(dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, frequencies):
    """Sum every segment, then use one binomial probability per clone."""
    n_clones = frequencies.shape[0]
    dna_maternal = np.array([np.sum(dna_allele[:, dna_labels == clone]) for clone in range(n_clones)], dtype=np.float64)
    dna_total = np.array([np.sum(dna_depth[:, dna_labels == clone]) for clone in range(n_clones)], dtype=np.float64)
    theta = (dna_maternal + 0.5) / (dna_total + 1.0)
    rna_maternal = np.sum(rna_allele, axis=0)
    rna_total = np.sum(rna_depth, axis=0)
    n_rna = rna_allele.shape[1]
    scores = np.empty((n_rna, n_clones), dtype=np.float64)
    for clone in range(n_clones):
        success = np.full(n_rna, theta[clone])
        # Depth zero contributes zero. The binomial coefficient does not depend on the clone.
        log_likelihood = np.zeros(n_rna, dtype=np.float64)
        positive = rna_total > 0
        log_likelihood[positive] = (
            rna_maternal[positive] * np.log(theta[clone])
            + (rna_total[positive] - rna_maternal[positive]) * np.log(1.0 - theta[clone])
        )
        scores[:, clone] = np.log(frequencies[clone]) + log_likelihood
    scores -= scores.max(axis=1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return _map_from_probabilities(probabilities), probabilities


def logistic_assignment(dna_allele, dna_depth, dna_labels, rna_allele, rna_depth):
    features_dna = (dna_allele + 0.5) / (dna_depth + 1.0)
    features_rna = (rna_allele + 0.5) / (rna_depth + 1.0)
    classes = np.unique(dna_labels)
    if classes.shape[0] < 2:
        return None, None, "one_training_class"
    model = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
    model.fit(features_dna.T, dna_labels)
    probabilities_raw = model.predict_proba(features_rna.T)
    n_clones = int(dna_labels.max()) + 1
    probabilities = np.zeros((rna_allele.shape[1], n_clones), dtype=np.float64)
    for column, clone in enumerate(model.classes_):
        probabilities[:, int(clone)] = probabilities_raw[:, column]
    return _map_from_probabilities(probabilities), probabilities, "fit"


def selected_segments(dna_allele, dna_depth, dna_labels, n_keep):
    n_clones = int(dna_labels.max()) + 1
    means = np.full((dna_allele.shape[0], n_clones), 0.5, dtype=np.float64)
    for clone in range(n_clones):
        chosen = dna_labels == clone
        total = np.sum(dna_depth[:, chosen], axis=1)
        maternal = np.sum(dna_allele[:, chosen], axis=1)
        positive = total > 0
        means[positive, clone] = maternal[positive] / total[positive]
    if n_clones < 2:
        return np.arange(min(n_keep, dna_allele.shape[0]))
    separation = np.abs(means[:, 0] - means[:, 1])
    order = np.argsort(-separation)
    return np.sort(order[:n_keep])


def _subset(allele, depth, segments):
    return allele[segments], depth[segments]


def gibbs_assignment(dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, assignments, states, frequencies, seed):
    started = time.perf_counter()
    result = v1_gibbs(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth,
        assignments, states, frequencies, seed=seed, n_sweeps=N_SWEEPS,
    )
    elapsed = time.perf_counter() - started
    prediction = _map_from_probabilities(result.label_probabilities)
    return prediction, result.label_probabilities, elapsed, result.ess_status, result.effective_sample_size


def _row(method, prediction, probabilities, y_true, seconds, **fields):
    payload = classification_metrics(y_true, prediction, probabilities)
    payload.update(fields)
    payload["method"] = method
    payload["seconds"] = float(seconds)
    covered = np.asarray(fields.get("covered_mask"))
    if covered is not None and covered.size:
        if int(np.sum(covered)) == 0:
            payload["accuracy_covered"] = None
        else:
            payload["accuracy_covered"] = float(np.mean(prediction[covered] == y_true[covered]))
        payload["n_covered"] = int(np.sum(covered))
    payload.pop("covered_mask", None)
    return payload


def _shared_block(rng, *, n_segments, n_dna, n_rna, dna_depth, rna_depth, dna_frequency, rna_frequency, theta_state, assignments, keep_probability):
    dna_labels = _draw_labels(rng, n_dna, dna_frequency)
    rna_labels = _draw_labels(rng, n_rna, rna_frequency)
    dna_allele, dna_depth_matrix = _binomial_matrix(rng, _segment_theta(dna_labels, assignments, theta_state), dna_depth)
    rna_allele, rna_depth_matrix = _binomial_matrix(rng, _segment_theta(rna_labels, assignments, theta_state), rna_depth)
    rna_allele, rna_depth_matrix = _mask_rna(rng, rna_allele, rna_depth_matrix, keep_probability)
    return dna_labels, rna_labels, dna_allele, dna_depth_matrix, rna_allele, rna_depth_matrix


def _clip_frequency(frequencies):
    frequencies = np.maximum(np.asarray(frequencies, dtype=np.float64), 1e-8)
    return frequencies / frequencies.sum()


def _evaluate_suite(data, assignments, states, frequencies, seed, segments=None):
    frequencies = _clip_frequency(frequencies)
    dna_labels, rna_labels, dna_allele, dna_depth, rna_allele, rna_depth = data
    if segments is not None:
        dna_allele, dna_depth = _subset(dna_allele, dna_depth, segments)
        rna_allele, rna_depth = _subset(rna_allele, rna_depth, segments)
        assignments = assignments[segments]
    covered = np.sum(rna_depth, axis=0) > 0
    rows = []
    started = time.perf_counter()
    prediction, probabilities, _theta = plugin_assignment(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, assignments, states, frequencies
    )
    rows.append(_row("plugin", prediction, probabilities, rna_labels, time.perf_counter() - started, covered_mask=covered, seed=seed))
    started = time.perf_counter()
    prediction, probabilities = nearest_centroid(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, frequencies
    )
    rows.append(_row("nearest_centroid", prediction, probabilities, rna_labels, time.perf_counter() - started, covered_mask=covered, seed=seed))
    started = time.perf_counter()
    prediction, probabilities = pooled_assignment(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, frequencies
    )
    rows.append(_row("pooled_binomial", prediction, probabilities, rna_labels, time.perf_counter() - started, covered_mask=covered, seed=seed))
    started = time.perf_counter()
    prediction, probabilities, status = logistic_assignment(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth
    )
    elapsed = time.perf_counter() - started
    if prediction is None:
        rows.append({"method": "logistic", "status": status, "seconds": elapsed, "seed": seed})
    else:
        rows.append(_row("logistic", prediction, probabilities, rna_labels, elapsed, covered_mask=covered, seed=seed, status=status))
    prediction, probabilities, elapsed, ess_status, ess = gibbs_assignment(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, assignments, states, frequencies, seed
    )
    rows.append(_row(
        "v1_gibbs", prediction, probabilities, rna_labels, elapsed, covered_mask=covered, seed=seed,
        ess_status=ess_status, effective_sample_size=ess, n_sweeps=N_SWEEPS,
    ))
    return rows


def _median(rows, method, key):
    values = [row[key] for row in rows if row.get("method") == method and row.get(key) is not None]
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _summarize(rows, method_names, keys):
    summary = []
    for method in method_names:
        item = {"method": method, "n": int(sum(row.get("method") == method and "accuracy" in row for row in rows))}
        for key in keys:
            item[key] = _median(rows, method, key)
        summary.append(item)
    return summary


def hypothesis_a(child):
    """Shared and segment-specific allele frequencies, with and without pooling."""
    rows = []
    n_segments = 8
    assignments = np.zeros((n_segments, 2), dtype=np.int64)
    assignments[:, 1] = 1
    streams = child.spawn(36)
    index = 0
    for dna_depth, rna_depth, keep in (
        (30, 1, 1.0), (30, 2, 1.0), (30, 5, 1.0), (30, 20, 1.0),
        (30, 2, 0.25), (30, 2, 0.05), (2, 2, 1.0), (30, 1, 0.25),
    ):
        for data_seed in range(4):
            rng = np.random.default_rng(streams[index])
            index += 1
            theta_state = np.array([0.8, 0.2])
            data = _shared_block(
                rng, n_segments=n_segments, n_dna=40, n_rna=40,
                dna_depth=dna_depth, rna_depth=rna_depth,
                dna_frequency=np.array([0.5, 0.5]), rna_frequency=np.array([0.5, 0.5]),
                theta_state=theta_state, assignments=assignments, keep_probability=keep,
            )
            evaluated = _evaluate_suite(data, assignments, STATES, np.array([0.5, 0.5]), data_seed)
            for row in evaluated:
                row.update({"dna_depth": dna_depth, "rna_depth": rna_depth, "keep_probability": keep, "signal": "shared"})
            rows.extend(evaluated)
            # Opposite allele frequency on the second half. Pooling is then the wrong reduction.
            theta_matrix = np.tile(theta_state, (n_segments, 1))
            theta_matrix[n_segments // 2 :, 0] = 0.2
            theta_matrix[n_segments // 2 :, 1] = 0.8
            data = _shared_block(
                rng, n_segments=n_segments, n_dna=40, n_rna=40,
                dna_depth=dna_depth, rna_depth=rna_depth,
                dna_frequency=np.array([0.5, 0.5]), rna_frequency=np.array([0.5, 0.5]),
                theta_state=theta_matrix, assignments=assignments, keep_probability=keep,
            )
            evaluated = _evaluate_suite(data, assignments, STATES, np.array([0.5, 0.5]), data_seed)
            for row in evaluated:
                row.update({"dna_depth": dna_depth, "rna_depth": rna_depth, "keep_probability": keep, "signal": "opposite_half"})
            rows.extend(evaluated)
    selection_rows = []
    for data_seed in range(4):
        rng = np.random.default_rng(streams[index])
        index += 1
        data = _shared_block(
            rng, n_segments=n_segments, n_dna=40, n_rna=40, dna_depth=30, rna_depth=2,
            dna_frequency=np.array([0.5, 0.5]), rna_frequency=np.array([0.5, 0.5]),
            theta_state=np.array([0.8, 0.2]), assignments=assignments, keep_probability=1.0,
        )
        # Two segments carry the clone difference. The other six are balanced noise.
        noisy = data
        dna_labels, rna_labels, dna_allele, dna_depth, rna_allele, rna_depth = noisy
        noise_theta = np.full((6, dna_labels.shape[0]), 0.5)
        noise_allele, noise_depth = _binomial_matrix(rng, noise_theta, 30)
        rna_noise_theta = np.full((6, rna_labels.shape[0]), 0.5)
        rna_noise_allele, rna_noise_depth = _binomial_matrix(rng, rna_noise_theta, 2)
        dna_allele = np.vstack((dna_allele[:2], noise_allele))
        dna_depth = np.vstack((dna_depth[:2], noise_depth))
        rna_allele = np.vstack((rna_allele[:2], rna_noise_allele))
        rna_depth = np.vstack((rna_depth[:2], rna_noise_depth))
        assignments_noise = np.zeros((8, 2), dtype=np.int64)
        assignments_noise[:, 1] = 1
        packed = (dna_labels, rna_labels, dna_allele, dna_depth, rna_allele, rna_depth)
        chosen = selected_segments(dna_allele, dna_depth, dna_labels, 2)
        for name, segments in (("all8", None), ("top2", chosen)):
            evaluated = _evaluate_suite(packed, assignments_noise, STATES, np.array([0.5, 0.5]), data_seed, segments)
            for row in evaluated:
                row.update({"selection": name, "dna_depth": 30, "rna_depth": 2})
            selection_rows.extend(evaluated)
    return {
        "rows": rows,
        "selection_rows": selection_rows,
        "summary_shared_depth20": _summarize(
            [row for row in rows if row.get("signal") == "shared" and row.get("rna_depth") == 20 and row.get("keep_probability") == 1.0],
            ["plugin", "nearest_centroid", "pooled_binomial", "logistic", "v1_gibbs"],
            ["accuracy", "accuracy_covered", "macro_f1", "adjusted_rand_index", "brier", "ece", "rare_recall"],
        ),
        "summary_shared_depth1": _summarize(
            [row for row in rows if row.get("signal") == "shared" and row.get("rna_depth") == 1 and row.get("keep_probability") == 1.0 and row.get("dna_depth") == 30],
            ["plugin", "nearest_centroid", "pooled_binomial", "logistic", "v1_gibbs"],
            ["accuracy", "accuracy_covered", "macro_f1", "adjusted_rand_index", "brier"],
        ),
        "summary_opposite_depth20": _summarize(
            [row for row in rows if row.get("signal") == "opposite_half" and row.get("rna_depth") == 20 and row.get("keep_probability") == 1.0],
            ["plugin", "pooled_binomial", "v1_gibbs"],
            ["accuracy", "macro_f1"],
        ),
        "summary_selection_all8": _summarize(
            [row for row in selection_rows if row.get("selection") == "all8"],
            ["plugin", "v1_gibbs", "logistic"],
            ["accuracy"],
        ),
        "summary_selection_top2": _summarize(
            [row for row in selection_rows if row.get("selection") == "top2"],
            ["plugin", "v1_gibbs", "logistic"],
            ["accuracy"],
        ),
    }


def _dosage_em(expression, copy_number, baf_scores, sigma, seed):
    """One shared slope of 1 and a gene intercept. BAF scores may be omitted."""
    rng = np.random.default_rng(seed)
    n_genes, n_cells = expression.shape
    n_clones = copy_number.shape[1]
    dosage = np.log2(np.maximum(copy_number, 0.5) / 2.0)
    if baf_scores is None:
        responsibilities = rng.dirichlet(np.ones(n_clones), size=n_cells)
    else:
        shifted = baf_scores - baf_scores.max(axis=1, keepdims=True)
        responsibilities = np.exp(shifted)
        responsibilities /= responsibilities.sum(axis=1, keepdims=True)
    intercept = np.zeros(n_genes, dtype=np.float64)
    for _ in range(25):
        for gene in range(n_genes):
            residual = expression[gene, :, None] - dosage[gene]
            intercept[gene] = float(np.sum(responsibilities * residual) / n_cells)
        mean = intercept[:, None] + dosage
        log_expression = -0.5 * np.sum(((expression[:, :, None] - mean[:, None, :]) / sigma) ** 2, axis=0)
        scores = log_expression if baf_scores is None else baf_scores + log_expression
        scores -= scores.max(axis=1, keepdims=True)
        responsibilities = np.exp(scores)
        responsibilities /= responsibilities.sum(axis=1, keepdims=True)
    prediction = _map_from_probabilities(responsibilities)
    return prediction, responsibilities


def hypothesis_b(child):
    """BAF, dosage expression, and their product. The slope is fixed at 1."""
    rows = []
    n_segments = 6
    n_genes = 12
    assignments = np.zeros((n_segments, 2), dtype=np.int64)
    assignments[:, 1] = 1
    copy_number = np.array([[2, 2]] * n_genes, dtype=np.float64)
    # Genes 0-5 follow segment copy number. Genes 6-11 have no dosage.
    for gene in range(6):
        copy_number[gene, 0] = 2
        copy_number[gene, 1] = 1
    streams = child.spawn(3 * 3 * 4)
    index = 0
    for rna_depth in (1, 5, 20):
        for sigma in (0.25, 1.0, 2.5):
            for data_seed in range(4):
                rng = np.random.default_rng(streams[index])
                index += 1
                data = _shared_block(
                    rng, n_segments=n_segments, n_dna=30, n_rna=40, dna_depth=30, rna_depth=rna_depth,
                    dna_frequency=np.array([0.5, 0.5]), rna_frequency=np.array([0.5, 0.5]),
                    theta_state=np.array([0.85, 0.15]), assignments=assignments, keep_probability=1.0,
                )
                dna_labels, rna_labels, dna_allele, dna_depth, rna_allele, rna_depth_matrix = data
                prediction, probabilities, _theta = plugin_assignment(
                    dna_allele, dna_depth, dna_labels, rna_allele, rna_depth_matrix, assignments, STATES, np.array([0.5, 0.5])
                )
                baf_scores = np.log(np.clip(probabilities, 1e-12, 1.0))
                intercept = rng.normal(0.0, 0.2, size=n_genes)
                expression = np.empty((n_genes, rna_labels.shape[0]), dtype=np.float64)
                for cell, label in enumerate(rna_labels):
                    expression[:, cell] = rng.normal(intercept + np.log2(copy_number[:, label] / 2.0), sigma)
                started = time.perf_counter()
                expression_prediction, expression_probability = _dosage_em(expression, copy_number, None, sigma, data_seed)
                expression_seconds = time.perf_counter() - started
                started = time.perf_counter()
                product_prediction, product_probability = _dosage_em(expression, copy_number, baf_scores, sigma, data_seed)
                product_seconds = time.perf_counter() - started
                common = {"rna_depth": rna_depth, "sigma": sigma, "seed": data_seed}
                covered = np.ones(rna_labels.shape[0], dtype=bool)
                rows.append(_row("plugin", prediction, probabilities, rna_labels, 0.0, covered_mask=covered, **common))
                rows.append(_row(
                    "dosage_em", expression_prediction, expression_probability, rna_labels, expression_seconds,
                    covered_mask=covered, hungarian_accuracy=hungarian_accuracy(rna_labels, expression_prediction), **common,
                ))
                rows.append(_row(
                    "product_em", product_prediction, product_probability, rna_labels, product_seconds,
                    covered_mask=covered, hungarian_accuracy=hungarian_accuracy(rna_labels, product_prediction), **common,
                ))
                agree = prediction == expression_prediction
                if int(np.sum(agree)) == 0:
                    agreed_accuracy = None
                    coverage = 0.0
                else:
                    agreed_accuracy = float(np.mean(prediction[agree] == rna_labels[agree]))
                    coverage = float(np.mean(agree))
                rows.append({
                    "method": "agreement_filter",
                    "accuracy_on_agreement": agreed_accuracy,
                    "coverage": coverage,
                    **common,
                })
    return {
        "rows": rows,
        "summary_depth5_sigma1": _summarize(
            [row for row in rows if row.get("rna_depth") == 5 and row.get("sigma") == 1.0 and "accuracy" in row],
            ["plugin", "dosage_em", "product_em"],
            ["accuracy", "macro_f1", "adjusted_rand_index", "hungarian_accuracy"],
        ),
        "summary_depth1_sigma0_25": _summarize(
            [row for row in rows if row.get("rna_depth") == 1 and row.get("sigma") == 0.25 and "accuracy" in row],
            ["plugin", "dosage_em", "product_em"],
            ["accuracy", "macro_f1", "adjusted_rand_index"],
        ),
        "note": "dosage_em and product_em fix the dosage slope at 1 and estimate only a gene intercept. Sigma is the simulation value, not estimated. This is an oracle-scale dosage model, not clonealign and not TreeAlign.",
    }


def hypothesis_c(child):
    rows = []
    n_segments = 6
    assignments = np.zeros((n_segments, 2), dtype=np.int64)
    assignments[:, 1] = 1
    scenarios = {
        "matched": (np.array([0.9, 0.1]), np.array([0.9, 0.1])),
        "reversed": (np.array([0.9, 0.1]), np.array([0.1, 0.9])),
        "rna_balanced": (np.array([0.9, 0.1]), np.array([0.5, 0.5])),
        "rna_missing_rare": (np.array([0.9, 0.1]), np.array([1.0, 0.0])),
    }
    streams = child.spawn(len(scenarios) * 4)
    index = 0
    for name, (dna_frequency, rna_frequency) in scenarios.items():
        for data_seed in range(4):
            rng = np.random.default_rng(streams[index])
            index += 1
            data = _shared_block(
                rng, n_segments=n_segments, n_dna=80, n_rna=40, dna_depth=20, rna_depth=10,
                dna_frequency=dna_frequency, rna_frequency=rna_frequency,
                theta_state=np.array([0.8, 0.2]), assignments=assignments, keep_probability=1.0,
            )
            dna_labels = data[0]
            empirical = np.bincount(dna_labels, minlength=2).astype(np.float64)
            empirical = empirical / empirical.sum()
            oracle = rna_frequency / rna_frequency.sum()
            for frequency_name, frequencies in (
                ("uniform", np.array([0.5, 0.5])),
                ("dna_empirical", empirical),
                ("oracle_rna", oracle),
            ):
                evaluated = _evaluate_suite(data, assignments, STATES, frequencies, data_seed)
                for row in evaluated:
                    if row.get("method") not in {"plugin", "v1_gibbs"}:
                        continue
                    row.update({"scenario": name, "frequency_source": frequency_name})
                    rows.append(row)
    by_scenario = {}
    for name in scenarios:
        by_scenario[name] = {}
        for frequency_name in ("uniform", "dna_empirical", "oracle_rna"):
            chosen = [
                row for row in rows
                if row.get("scenario") == name and row.get("frequency_source") == frequency_name
            ]
            by_scenario[name][frequency_name] = _summarize(
                chosen, ["plugin", "v1_gibbs"], ["accuracy", "rare_recall", "rare_precision", "frequency_l1"],
            )
    return {"rows": rows, "by_scenario": by_scenario}


def hypothesis_d(child):
    """Genetically identical or genetically similar clones, with expression that may disagree."""
    rows = []
    streams = child.spawn(3 * 6)
    index = 0
    for separation in (0.02, 0.1, 0.3):
        for data_seed in range(6):
            rng = np.random.default_rng(streams[index])
            index += 1
            n_segments = 8
            assignments = np.zeros((n_segments, 2), dtype=np.int64)
            assignments[:, 1] = 1
            theta_state = np.array([0.5 + separation, 0.5 - separation])
            data = _shared_block(
                rng, n_segments=n_segments, n_dna=40, n_rna=40, dna_depth=30, rna_depth=10,
                dna_frequency=np.array([0.5, 0.5]), rna_frequency=np.array([0.5, 0.5]),
                theta_state=theta_state, assignments=assignments, keep_probability=1.0,
            )
            evaluated = _evaluate_suite(data, assignments, STATES, np.array([0.5, 0.5]), data_seed)
            for row in evaluated:
                if row.get("method") in {"plugin", "v1_gibbs", "logistic"}:
                    row.update({"separation": separation})
                    rows.append(row)
    # Identical allele frequencies, separated expression. V1 has no expression term.
    identical_rows = []
    identical_streams = child.spawn(6)
    for data_seed in range(6):
        rng = np.random.default_rng(identical_streams[data_seed])
        n_segments = 4
        assignments = np.zeros((n_segments, 2), dtype=np.int64)
        data = _shared_block(
            rng, n_segments=n_segments, n_dna=20, n_rna=40, dna_depth=20, rna_depth=20,
            dna_frequency=np.array([0.5, 0.5]), rna_frequency=np.array([0.5, 0.5]),
            theta_state=np.array([0.5, 0.5]), assignments=assignments, keep_probability=1.0,
        )
        dna_labels, rna_labels, dna_allele, dna_depth, rna_allele, rna_depth = data
        evaluated = _evaluate_suite(data, assignments, STATES, np.array([0.5, 0.5]), data_seed)
        expression = np.vstack([
            rng.normal(0.0 if label == 0 else 2.0, 0.4, size=8) for label in rna_labels
        ]).T
        # Expression-only MAP with known means. This is an oracle, reported as such.
        mean = np.array([[0.0, 2.0]] * 8)
        scores = -0.5 * np.sum(((expression[:, :, None] - mean[:, None, :]) / 0.4) ** 2, axis=0)
        scores -= scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        prediction = _map_from_probabilities(probabilities)
        covered = np.sum(rna_depth, axis=0) > 0
        for row in evaluated:
            if row.get("method") in {"plugin", "v1_gibbs"}:
                row.update({"case": "identical_genetics"})
                identical_rows.append(row)
        identical_rows.append(_row(
            "oracle_expression", prediction, probabilities, rna_labels, 0.0,
            covered_mask=covered, seed=data_seed, case="identical_genetics",
        ))
    return {
        "separation_rows": rows,
        "identical_rows": identical_rows,
        "summary_separation": _summarize(rows, ["plugin", "v1_gibbs", "logistic"], ["accuracy", "macro_f1"]),
        "summary_identical": _summarize(identical_rows, ["plugin", "v1_gibbs", "oracle_expression"], ["accuracy", "adjusted_rand_index"]),
    }


def _aggregate(allele, depth, switch):
    maternal = np.zeros(allele.shape[1], dtype=np.float64)
    total = np.zeros(allele.shape[1], dtype=np.float64)
    for window, probability in enumerate(switch):
        if probability >= 0.5:
            maternal += allele[window]
        else:
            maternal += depth[window] - allele[window]
        total += depth[window]
    return maternal, total


def hypothesis_e(child):
    """Block aggregation after phasing. Switches cancel a naive sum."""
    rows = []
    reference_a = np.array([
        [8, 2, 7, 3, 6, 4], [2, 8, 3, 7, 4, 6], [7, 3, 2, 8, 5, 5], [3, 6, 8, 2, 4, 7],
        [5, 5, 4, 6, 8, 2], [6, 4, 5, 5, 2, 8], [4, 7, 6, 3, 7, 2], [9, 1, 1, 8, 3, 6],
    ], dtype=float)
    reference_b = np.array([
        [1, 6, 2, 5, 2, 5], [6, 1, 5, 2, 5, 2], [2, 5, 6, 1, 3, 4], [5, 2, 1, 6, 4, 2],
        [3, 4, 4, 2, 1, 6], [2, 4, 3, 4, 6, 1], [4, 2, 2, 5, 2, 6], [1, 7, 7, 1, 5, 2],
    ], dtype=float)
    fixed = phasing_em(reference_a, reference_b, seed=0, init="symmetric")
    corrected = phasing_em(reference_a, reference_b, seed=0, init="correlation")
    reference = {
        "symmetric_iterations": int(fixed.n_iterations),
        "symmetric_log_likelihood": float(fixed.log_likelihood_trace[-1]),
        "correlation_iterations": int(corrected.n_iterations),
        "correlation_initial_log_likelihood": float(corrected.log_likelihood_trace[0]),
        "correlation_log_likelihood": float(corrected.log_likelihood_trace[-1]),
        "correlation_relative_increases": [
            float((new - old) / max(1.0, abs(old)))
            for old, new in zip(corrected.log_likelihood_trace, corrected.log_likelihood_trace[1:])
        ],
    }
    n_windows = 12
    true_switch = np.array([0.95 if index % 2 == 0 else 0.05 for index in range(n_windows)])
    streams = child.spawn(3 * 2 * 6)
    index = 0
    for rna_depth in (2, 10, 30):
        for extra_flip in (0.0, 0.25):
            for data_seed in range(6):
                rng = np.random.default_rng(streams[index])
                index += 1
                n_dna = 36
                n_rna = 36
                dna_labels = np.array([0, 1] * (n_dna // 2))
                rna_labels = np.array([0, 1] * (n_rna // 2))
                dna_theta = np.where(dna_labels == 0, 0.85, 0.15)
                rna_theta = np.where(rna_labels == 0, 0.85, 0.15)
                dna_depth = np.full((n_windows, n_dna), 15, dtype=np.int64)
                rna_depth_matrix = np.full((n_windows, n_rna), rna_depth, dtype=np.int64)
                dna_success = np.where(true_switch[:, None] >= 0.5, dna_theta, 1.0 - dna_theta)
                rna_success = np.where(true_switch[:, None] >= 0.5, rna_theta, 1.0 - rna_theta)
                dna_allele, _ = _binomial_matrix(rng, dna_success, dna_depth)
                rna_allele, _ = _binomial_matrix(rng, rna_success, rna_depth_matrix)
                if extra_flip > 0.0:
                    flip = rng.random(n_windows) < extra_flip
                    for window in np.flatnonzero(flip):
                        rna_allele[window] = rna_depth_matrix[window] - rna_allele[window]
                fits = {
                    "symmetric": phasing_em(dna_allele, dna_depth - dna_allele, seed=data_seed, init="symmetric"),
                    "correlation": phasing_em(dna_allele, dna_depth - dna_allele, seed=data_seed, init="correlation"),
                    "random": phasing_em(dna_allele, dna_depth - dna_allele, seed=data_seed, init="random"),
                }
                orientations = {name: fit.switch_probability for name, fit in fits.items()}
                orientations["truth"] = true_switch
                orientations["unphased"] = np.full(n_windows, 0.95)
                for name, switch in orientations.items():
                    dna_maternal, dna_total = _aggregate(dna_allele, dna_depth, switch)
                    rna_maternal, rna_total = _aggregate(rna_allele, rna_depth_matrix, switch)
                    theta = np.array([
                        (np.sum(dna_maternal[dna_labels == clone]) + 0.5) / (np.sum(dna_total[dna_labels == clone]) + 1.0)
                        for clone in (0, 1)
                    ])
                    scores = np.column_stack([
                        rna_maternal * np.log(theta[clone]) + (rna_total - rna_maternal) * np.log(1.0 - theta[clone])
                        for clone in (0, 1)
                    ])
                    prediction = np.argmax(scores, axis=1).astype(np.int64)
                    probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                    row = _row(
                        name, prediction, probabilities, rna_labels, float(fits[name].n_iterations) if name in fits else 0.0,
                        covered_mask=np.ones(n_rna, dtype=bool), seed=data_seed,
                        rna_depth=rna_depth, extra_flip=extra_flip,
                        final_log_likelihood=float(fits[name].log_likelihood_trace[-1]) if name in fits else None,
                        n_iterations=int(fits[name].n_iterations) if name in fits else None,
                    )
                    rows.append(row)
    return {"reference_matrix": reference, "rows": rows, "summary": _summarize(
        [row for row in rows if row.get("rna_depth") == 10 and row.get("extra_flip") == 0.0],
        ["symmetric", "correlation", "random", "truth", "unphased"],
        ["accuracy", "macro_f1", "brier", "final_log_likelihood"],
    )}


def main():
    _check_metrics()
    tracemalloc.start()
    started = time.perf_counter()
    root = np.random.SeedSequence(SEED_SEQUENCE)
    hypothesis_streams = root.spawn(5)
    document = {
        "package_version": __version__,
        "spec_version": SPEC_VERSION,
        "seed_sequence": SEED_SEQUENCE,
        "spec_streams": False,
        "n_sweeps": N_SWEEPS,
        "hypothesis_a": hypothesis_a(hypothesis_streams[0]),
        "hypothesis_b": hypothesis_b(hypothesis_streams[1]),
        "hypothesis_c": hypothesis_c(hypothesis_streams[2]),
        "hypothesis_d": hypothesis_d(hypothesis_streams[3]),
        "hypothesis_e": hypothesis_e(hypothesis_streams[4]),
    }
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    document["wall_seconds"] = time.perf_counter() - started
    document["tracemalloc_peak_bytes"] = int(peak)
    document["tracemalloc_current_bytes"] = int(current)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    document["ru_maxrss_kib"] = int(usage.ru_maxrss)
    path = ROOT / "v1_applied_results.json"
    path.write_text(json.dumps(_jsonable(document), indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "path": str(path),
        "wall_seconds": document["wall_seconds"],
        "ru_maxrss_kib": document["ru_maxrss_kib"],
        "tracemalloc_peak_bytes": document["tracemalloc_peak_bytes"],
        "phasing_reference": document["hypothesis_e"]["reference_matrix"],
        "phasing_summary": document["hypothesis_e"]["summary"],
        "shared_depth1": document["hypothesis_a"]["summary_shared_depth1"],
        "shared_depth20": document["hypothesis_a"]["summary_shared_depth20"],
        "opposite_depth20": document["hypothesis_a"]["summary_opposite_depth20"],
        "joint_depth5": document["hypothesis_b"]["summary_depth5_sigma1"],
        "joint_sparse": document["hypothesis_b"]["summary_depth1_sigma0_25"],
        "identical": document["hypothesis_d"]["summary_identical"],
        "selection_all8": document["hypothesis_a"]["summary_selection_all8"],
        "selection_top2": document["hypothesis_a"]["summary_selection_top2"],
        "frequency": document["hypothesis_c"]["by_scenario"],
        "separation": document["hypothesis_d"]["summary_separation"],
    }, indent=2))


if __name__ == "__main__":
    main()
