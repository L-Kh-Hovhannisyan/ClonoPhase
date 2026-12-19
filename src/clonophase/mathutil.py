"""Float64 primitives used by every model.

Binomial and negative-binomial coefficients use ``gammaln``. Ramanujan's
approximation of ``log n!`` is not implemented and is not called.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp as scipy_logsumexp

from clonophase.constants import THETA_CLIP


def as_f64(array) -> np.ndarray:
    return np.asarray(array, dtype=np.float64)


def clip_user_theta(theta, limit: float = THETA_CLIP):
    """Clip a user-supplied allele frequency into ``[limit, 1 - limit]``.

    The clip is recorded. Fixed θ from the beta prior mean is already inside
    ``(0, 1)`` and does not go through this function.
    """
    array = as_f64(theta)
    clipped = np.clip(array, limit, 1.0 - limit)
    changed = np.nonzero(clipped != array)
    return clipped, {
        "clipped": bool(changed[0].size),
        "n_clipped": int(changed[0].size),
        "limit": float(limit),
    }


def logsumexp(values, axis=None, keepdims=False) -> np.ndarray:
    """Log-sum-exp. Categorical updates call this and do not multiply raw probabilities."""
    return scipy_logsumexp(as_f64(values), axis=axis, keepdims=keepdims)


def softmax(logits) -> np.ndarray:
    """Softmax on the last axis, in float64."""
    logits = as_f64(logits)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    expo = np.exp(shifted)
    return expo / np.sum(expo, axis=-1, keepdims=True)


def log_binom_pmf(allele_count, depth, theta) -> np.ndarray:
    """Log binomial pmf. A depth of 0 contributes 0 for every success probability.

    Corrected numerical form. ``allele_count`` and ``depth`` broadcast against
    ``theta``. The binomial coefficient is ``gammaln``.
    """
    allele = as_f64(allele_count)
    depth = as_f64(depth)
    theta = as_f64(theta)
    log_theta = np.log(theta)
    log_one_minus = np.log1p(-theta)
    out = (
        gammaln(depth + 1.0)
        - gammaln(allele + 1.0)
        - gammaln(depth - allele + 1.0)
        + allele * log_theta
        + (depth - allele) * log_one_minus
    )
    return np.where(depth == 0.0, 0.0, out)


def log_multinomial_pmf(counts, probabilities) -> np.ndarray:
    """Log multinomial pmf along the last axis. Coefficients use ``gammaln``."""
    counts = as_f64(counts)
    probabilities = as_f64(probabilities)
    total = np.sum(counts, axis=-1)
    return (
        gammaln(total + 1.0)
        - np.sum(gammaln(counts + 1.0), axis=-1)
        + np.sum(counts * np.log(probabilities), axis=-1)
    )


def log_nb_pmf(count, mean, dispersion) -> np.ndarray:
    """Log negative binomial in the mean-dispersion form of SPEC §6.2.

    Extension. ``Var = mean + dispersion * mean**2``. ``mean`` must be positive.
    A count of 0 is a legal observation.
    """
    count = as_f64(count)
    mean = as_f64(mean)
    dispersion = as_f64(dispersion)
    inv = 1.0 / dispersion
    return (
        gammaln(count + inv)
        - gammaln(inv)
        - gammaln(count + 1.0)
        + count * np.log(mean / (mean + inv))
        + inv * np.log(1.0 / (1.0 + dispersion * mean))
    )


def amplification(states, eps_rho: float) -> np.ndarray:
    """``rho_t = (c_m + c_p) / 2 + eps_rho`` for each state pair."""
    states = np.asarray(states, dtype=np.int64)
    totals = states[:, 0] + states[:, 1]
    return totals.astype(np.float64) / 2.0 + float(eps_rho)


def fixed_theta(states, pseudocount: float = 0.01) -> np.ndarray:
    """Prior mean ``(c_m + a) / (c_m + c_p + 2a)``. Defined at ``(0, 0)``.

    Corrected fixed allele frequency of ``v2_practical``. The ratio
    ``c_m / (c_m + c_p)`` is not used.
    """
    states = np.asarray(states, dtype=np.int64)
    maternal = states[:, 0].astype(np.float64)
    paternal = states[:, 1].astype(np.float64)
    return (maternal + pseudocount) / (maternal + paternal + 2.0 * pseudocount)


def block_fractions(lengths) -> np.ndarray:
    """Historical ``m_i``, the block length fraction."""
    lengths = as_f64(lengths)
    total = np.sum(lengths)
    if total <= 0.0:
        raise ValueError("block lengths must be positive")
    return lengths / total


def multinomial_probabilities(state_index, rho, lengths_or_m) -> np.ndarray:
    """``f_i = m_i rho_{y_i} / sum_b m_b rho_{y_b}`` for one clone's assignment.

    ``state_index`` has shape ``(N,)``. ``lengths_or_m`` is either raw lengths
    or fractions; a common positive scale cancels.
    """
    weights = as_f64(lengths_or_m) * as_f64(rho)[np.asarray(state_index, dtype=np.int64)]
    denominator = np.sum(weights)
    if denominator <= 0.0:
        raise ValueError("multinomial weights sum to zero")
    return weights / denominator


def relative_change(new, old) -> float:
    """``(new - old) / max(1, |old|)``."""
    return float((new - old) / max(1.0, abs(old)))


def softmax_jacobian_gradient(probabilities, euclidean_gradient) -> np.ndarray:
    """Push a Euclidean derivative through the softmax Jacobian on the last axis.

    The constant ``-1`` in a categorical entropy gradient is removed here when
    it is constant on the simplex. A term that varies across states is not.
    """
    probabilities = as_f64(probabilities)
    gradient = as_f64(euclidean_gradient)
    centered = gradient - np.sum(probabilities * gradient, axis=-1, keepdims=True)
    return probabilities * centered
