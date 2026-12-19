"""Evaluation metrics that do not alter inference.

Configuration total variation is SPEC §11.5. Pairwise co-clustering is the
evaluation extension in §11.6. Hungarian L1 lives in ``matching.py`` and is
not reused here as a posterior score.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from clonophase.mathutil import as_f64


def total_variation(left, right) -> float:
    """Half the L1 distance between two arrays with the same total mass."""
    left = as_f64(left).ravel()
    right = as_f64(right).ravel()
    return float(0.5 * np.sum(np.abs(left - right)))


def mean_uniform_tv(clone_probabilities) -> float:
    """Mean over cells of the categorical TV against the uniform vector.

    This is the symmetry diagnostic of SPEC §11.5. It is not the score used
    to accept a fit.
    """
    probabilities = as_f64(clone_probabilities)
    k = probabilities.shape[1]
    uniform = np.full(k, 1.0 / k, dtype=np.float64)
    per_cell = 0.5 * np.sum(np.abs(probabilities - uniform), axis=1)
    return float(np.mean(per_cell))


def column_gap(probabilities) -> float:
    """``max_{k != k'} ||column_k - column_k'||_∞``."""
    probabilities = as_f64(probabilities)
    k = probabilities.shape[-1] if probabilities.ndim == 2 else probabilities.shape[1]
    # Accept (n, K) or (n, K, T). The clone axis is 1.
    if probabilities.ndim == 2:
        columns = [probabilities[:, index] for index in range(probabilities.shape[1])]
    elif probabilities.ndim == 3:
        columns = [probabilities[:, index, :] for index in range(probabilities.shape[1])]
    else:
        raise ValueError("expected a clone axis of length K in position 1")
    gap = 0.0
    for left in range(len(columns)):
        for right in range(left + 1, len(columns)):
            gap = max(gap, float(np.max(np.abs(columns[left] - columns[right]))))
    if k < 2:
        return 0.0
    return gap


def co_clustering(clone_probabilities) -> np.ndarray:
    """``c_jj' = sum_k π_jk π_j'k``. Invariant to a column permutation.

    Extension, SPEC §11.6.
    """
    probabilities = as_f64(clone_probabilities)
    return probabilities @ probabilities.T


def co_clustering_from_configs(posterior, clone_assignments) -> np.ndarray:
    """Exact co-clustering from enumerated configurations.

    ``posterior`` sums to 1. ``clone_assignments`` has shape ``(n_configs, M)``.
    """
    posterior = as_f64(posterior)
    labels = np.asarray(clone_assignments, dtype=np.int64)
    n_configs, n_cells = labels.shape
    if posterior.shape != (n_configs,):
        raise ValueError("posterior and configurations do not align")
    same = labels[:, :, None] == labels[:, None, :]
    return np.sum(posterior[:, None, None] * same, axis=0)


def mean_absolute_pair_deviation(left, right) -> float:
    """Mean absolute deviation over unordered pairs ``j < j'``."""
    left = as_f64(left)
    right = as_f64(right)
    if left.shape != right.shape or left.shape[0] != left.shape[1]:
        raise ValueError("co-clustering matrices must be square and aligned")
    index = np.triu_indices(left.shape[0], k=1)
    if index[0].size == 0:
        return 0.0
    return float(np.mean(np.abs(left[index] - right[index])))


def apply_clone_permutation(clone_assignments, state_assignments, permutation):
    """Relabel clones in both ``Z`` and ``Y``.

    ``permutation[k]`` is the new label of old clone ``k``. State assignments
    have shape ``(n_configs, N, K)`` or ``None`` when the model has no ``Y``.
    """
    permutation = np.asarray(permutation, dtype=np.int64)
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(permutation.size)
    relabeled_clones = permutation[np.asarray(clone_assignments, dtype=np.int64)]
    relabeled_states = None
    if state_assignments is not None:
        states = np.asarray(state_assignments, dtype=np.int64)
        relabeled_states = states[:, :, inverse]
    return relabeled_clones, relabeled_states


def minimum_configuration_tv(
    q_probabilities,
    posterior,
    clone_assignments,
    state_assignments=None,
    n_clones=None,
) -> dict:
    """Minimum configuration TV over the ``K!`` clone permutations.

    The permutation is applied to the exact posterior. When that posterior is
    exchangeable the minimum equals the unpermuted distance. The minimum is
    not required to be zero for ``K > 1``.
    """
    q_probabilities = as_f64(q_probabilities)
    posterior = as_f64(posterior)
    labels = np.asarray(clone_assignments, dtype=np.int64)
    if n_clones is None:
        if state_assignments is not None:
            n_clones = int(np.asarray(state_assignments).shape[-1])
        else:
            n_clones = int(labels.max()) + 1 if labels.size else 1
    best = None
    unpermuted = total_variation(q_probabilities, posterior)
    for permutation in permutations(range(n_clones)):
        relabeled_clones, relabeled_states = apply_clone_permutation(
            labels, state_assignments, permutation
        )
        order = _reindex(labels, state_assignments, relabeled_clones, relabeled_states)
        distance = total_variation(q_probabilities, posterior[order])
        if best is None or distance < best["total_variation"]:
            best = {"total_variation": distance, "permutation": list(permutation)}
    best["unpermuted_total_variation"] = unpermuted
    best["n_permutations"] = _factorial(n_clones)
    return best


def _factorial(k: int) -> int:
    value = 1
    for factor in range(2, k + 1):
        value *= factor
    return value


def _reindex(original_clones, original_states, new_clones, new_states) -> np.ndarray:
    """Map each original config index to the index of its relabeled config.

    Enumeration order is the lexicographic order of
    ``(clone assignment flattened, state assignment flattened)``. The caller
    must have built ``posterior`` in that same order. This helper recovers the
    permutation of that list.
    """
    original_key = _keys(original_clones, original_states)
    new_key = _keys(new_clones, new_states)
    # new_key[i] is the key of the image of config i.
    # We need posterior mass of sigma(config) at the slot of config, i.e.
    # p(sigma^{-1}(c)) when comparing q(c) to p(sigma(c))? SPEC writes
    # |q(Z,Y) - p(sigma(Z), sigma(Y))|. If sigma is applied to the posterior's
    # arguments, p∘sigma at config c is p(sigma(c)).
    # original_key[j] == new_key[i] means config j is sigma(config i), so
    # p(sigma(c_i)) lives at index j.
    lookup = {key: index for index, key in enumerate(original_key)}
    order = np.empty(len(new_key), dtype=np.int64)
    for index, key in enumerate(new_key):
        order[index] = lookup[key]
    return order


def _keys(clones, states):
    clones = np.asarray(clones, dtype=np.int64)
    if states is None:
        return [tuple(row.tolist()) for row in clones]
    states = np.asarray(states, dtype=np.int64)
    keys = []
    for index in range(clones.shape[0]):
        keys.append((tuple(clones[index].tolist()), tuple(states[index].reshape(-1).tolist())))
    return keys


def q_configuration_probabilities(clone_probabilities, state_probabilities, clone_assignments, state_assignments):
    """Factorized ``q(Z, Y)`` on an enumerated list of configurations."""
    clones = as_f64(clone_probabilities)
    states = None if state_probabilities is None else as_f64(state_probabilities)
    labels = np.asarray(clone_assignments, dtype=np.int64)
    gathered = clones[np.arange(labels.shape[1])[None, :], labels]
    with np.errstate(divide="ignore"):
        log_q = np.sum(np.log(gathered), axis=1)
    if states is not None:
        assigned = np.asarray(state_assignments, dtype=np.int64)
        _n_configs, n_blocks, n_clones = assigned.shape
        for block in range(n_blocks):
            for clone in range(n_clones):
                choice = assigned[:, block, clone]
                with np.errstate(divide="ignore"):
                    log_q = log_q + np.log(states[block, clone, choice])
    # Do not renormalize. A product of normalized categoricals already sums to 1.
    with np.errstate(invalid="ignore"):
        return np.exp(log_q)


def logsumexp_stable(values) -> float:
    values = as_f64(values)
    peak = np.max(values)
    return float(peak + np.log(np.sum(np.exp(values - peak))))
