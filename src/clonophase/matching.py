"""Clone-label matching. SPEC.md §4.4.

Historical cost: column-wise L1 distance. Corrected complexity: the
Kuhn–Munkres algorithm is cubic. Adjusted Rand index is an extension metric
and is reported beside the L1 cost. Neither metric is the posterior
calibration of SPEC §11.5.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score


def l1_cost(predicted, reference) -> np.ndarray:
    """Cost of pairing columns. Both arguments have shape ``(n_cells, K)``."""
    predicted = np.asarray(predicted, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if predicted.shape != reference.shape:
        raise ValueError("label matrices must share a shape")
    difference = predicted[:, :, None] - reference[:, None, :]
    return np.sum(np.abs(difference), axis=0)


def hungarian_assign(predicted, reference) -> dict:
    """Minimum-L1 assignment of predicted clone columns onto reference columns.

    Returns the permutation ``sigma`` such that predicted column ``k`` matches
    reference column ``sigma[k]``, the total L1 cost, and the adjusted Rand
    index of the hard labels after that permutation.
    """
    cost = l1_cost(predicted, reference)
    row, col = linear_sum_assignment(cost)
    sigma = np.empty(cost.shape[0], dtype=np.int64)
    sigma[row] = col
    hard_predicted = np.argmax(predicted, axis=1)
    hard_reference = np.argmax(reference, axis=1)
    aligned = sigma[hard_predicted]
    return {
        "permutation": sigma,
        "l1_cost": float(cost[row, col].sum()),
        "adjusted_rand_index": float(adjusted_rand_score(hard_reference, aligned)),
        "complexity": "O(K^3)",
        "metric_role": "simulator-truth match, not posterior calibration",
    }


def brute_force_assignment_cost(predicted, reference) -> float:
    """Minimum L1 cost over all permutations. For tests with ``K <= 6``."""
    from itertools import permutations

    cost = l1_cost(predicted, reference)
    k = cost.shape[0]
    if k > 6:
        raise ValueError("brute-force assignment is limited to K <= 6")
    best = None
    for perm in permutations(range(k)):
        total = float(sum(cost[i, perm[i]] for i in range(k)))
        if best is None or total < best:
            best = total
    return float(best)
