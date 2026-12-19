"""V3 negative-binomial depth. SPEC.md §6.

The likelihood, the ELBO, and the coordinate updates are an extension that
completes the diploma's proposal. ``s``, ``μ0``, and ``φ`` are inputs.
``size_factor_total`` is available for the confounding check and is not the
default library size.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from clonophase.constants import CELL_CHUNK, DECREASE_BUG_TOLERANCE, EPS_RHO, RELATIVE_TOLERANCE
from clonophase.mathutil import amplification, as_f64, fixed_theta, log_binom_pmf, log_nb_pmf, logsumexp, relative_change, softmax
from clonophase.provenance import provenance
from clonophase.v2 import initialize_logits


WGD_NOT_IDENTIFIED = "whole-genome duplication is not identified"


def size_factor_total(read_depth, mu0) -> np.ndarray:
    """``sum_i R_ij / sum_i μ0_i``. Absorbs average ploidy. Not the default input of ``v3``."""
    read_depth = as_f64(read_depth)
    mu0 = as_f64(mu0)
    denominator = float(np.sum(mu0))
    if denominator <= 0.0:
        raise ValueError("mu0 must be positive")
    return np.sum(read_depth, axis=0) / denominator


@dataclass
class V3Result:
    model_name: str
    formulation: str
    pi: np.ndarray
    u: np.ndarray
    theta: np.ndarray
    rho: np.ndarray
    library_size: np.ndarray
    mu0: np.ndarray
    dispersion: float
    scale_anchor: str
    objective_trace: list
    init: str
    seed: int
    message: str
    wgd_call: None
    provenance: dict
    constants: dict = field(default_factory=dict)
    nb_form: str = "mean_dispersion"


def _as_vector(value, length: int, name: str) -> np.ndarray:
    if np.isscalar(value):
        return np.full(length, float(value), dtype=np.float64)
    array = as_f64(value)
    if array.shape != (length,):
        raise ValueError(f"{name} must have length {length}")
    return array


def _diploid_rho(states, eps_rho: float) -> float:
    states = np.asarray(states, dtype=np.int64)
    for state in states:
        if int(state[0]) == 1 and int(state[1]) == 1:
            return float(amplification(np.asarray([state]), eps_rho)[0])
    return 1.0 + float(eps_rho)


def resolve_anchor(
    read_depth, states, library_size, mu0, scale_anchor: str, *,
    diploid_blocks=None, diploid_cells=None, eps_rho: float = EPS_RHO,
):
    """Freeze the library-size anchor. ``v3`` does not estimate ``s`` inside the ELBO."""
    n_blocks, n_cells = read_depth.shape
    rho_diploid = _diploid_rho(states, eps_rho)
    size = None if library_size is None else _as_vector(library_size, n_cells, "library_size")
    baseline = None if mu0 is None else _as_vector(mu0, n_blocks, "mu0")
    if scale_anchor == "simulator_truth":
        if size is None or baseline is None:
            raise ValueError("simulator_truth requires library_size and mu0")
        message = "library size is the simulator value and is frozen"
    elif scale_anchor == "diploid_blocks":
        if baseline is None or diploid_blocks is None:
            raise ValueError("diploid_blocks requires mu0 and a block index set")
        blocks = np.asarray(diploid_blocks, dtype=np.int64)
        ratio = read_depth[blocks] / (baseline[blocks, None] * rho_diploid)
        size = np.mean(ratio, axis=0)
        message = "library size was estimated on blocks fixed at (1, 1) and then frozen"
    elif scale_anchor == "reference_mu0":
        if size is None or diploid_cells is None:
            raise ValueError("reference_mu0 requires library_size and a diploid cell set")
        cells = np.asarray(diploid_cells, dtype=np.int64)
        ratio = read_depth[:, cells] / (size[cells][None, :] * rho_diploid)
        baseline = np.mean(ratio, axis=1)
        message = "mu0 was estimated on diploid cells and then frozen; library size is an input"
    elif scale_anchor == "none":
        if size is None or baseline is None:
            raise ValueError("scale_anchor none still requires positive numeric inputs for s and mu0")
        message = WGD_NOT_IDENTIFIED
    else:
        raise ValueError("unknown scale_anchor")
    if np.any(size <= 0.0) or np.any(baseline <= 0.0):
        raise ValueError("library size and mu0 must be positive")
    return size, baseline, message


def elbo(pi, u, allele, depth, reads, theta, rho, library_size, mu0, dispersion, chunk: int = CELL_CHUNK) -> float:
    """Factorized ELBO of SPEC §6.3. The binomial and negative binomial are multilinear."""
    scores = _cell_scores(u, allele, depth, reads, theta, rho, library_size, mu0, dispersion, chunk)
    expected = float(np.sum(pi * scores))
    pi_prior = np.full(pi.shape[1], 1.0 / pi.shape[1])
    u_prior = np.full(u.shape[-1], 1.0 / u.shape[-1])
    return expected - _safe_kl(pi, pi_prior) - _safe_kl(u, u_prior)


def _safe_kl(probabilities, prior) -> float:
    """KL that treats a structural zero, used by a frozen diploid block, as a point mass."""
    prior = np.broadcast_to(as_f64(prior), probabilities.shape)
    mask = probabilities > 0.0
    return float(np.sum(probabilities[mask] * np.log(probabilities[mask] / prior[mask])))


def _cell_scores(u, allele, depth, reads, theta, rho, library_size, mu0, dispersion, chunk, blocks=None):
    n_blocks, n_clones, _n_states = u.shape
    n_cells = allele.shape[1]
    scores = np.zeros((n_cells, n_clones), dtype=np.float64)
    block_index = np.arange(n_blocks) if blocks is None else np.asarray(blocks, dtype=np.int64)
    for start in range(0, n_cells, chunk):
        stop = min(n_cells, start + chunk)
        log_likelihood = _block_log_likelihood(
            allele[:, start:stop], depth[:, start:stop], reads[:, start:stop],
            theta, rho, library_size[start:stop], mu0, dispersion,
        )
        log_likelihood = log_likelihood[block_index]
        scores[start:stop] += np.einsum("ikt,ict->ck", u[block_index], log_likelihood, optimize=True)
    return scores


def _block_log_likelihood(allele, depth, reads, theta, rho, library_size, mu0, dispersion):
    """Shape ``(N, C, T)``."""
    binomial = log_binom_pmf(allele[:, :, None], depth[:, :, None], theta[None, None, :])
    mean = library_size[None, :, None] * mu0[:, None, None] * rho[None, None, :]
    negative_binomial = log_nb_pmf(reads[:, :, None], mean, dispersion)
    return binomial + negative_binomial


def _state_scores(pi, allele, depth, reads, theta, rho, library_size, mu0, dispersion, chunk, blocks):
    n_states = theta.shape[0]
    n_clones = pi.shape[1]
    scores = np.zeros((allele.shape[0], n_clones, n_states), dtype=np.float64)
    n_cells = allele.shape[1]
    for start in range(0, n_cells, chunk):
        stop = min(n_cells, start + chunk)
        log_likelihood = _block_log_likelihood(
            allele[:, start:stop], depth[:, start:stop], reads[:, start:stop],
            theta, rho, library_size[start:stop], mu0, dispersion,
        )
        for block in blocks:
            scores[block] += np.einsum("ck,ct->kt", pi[start:stop], log_likelihood[block], optimize=True)
    return scores


def fit_v3(
    allele, depth, reads, states, *, n_clones: int, library_size=1.0, mu0=10.0,
    dispersion: float = 0.1, scale_anchor: str = "simulator_truth", diploid_blocks=None,
    diploid_cells=None, seed: int = 0, init: str = "reference",
    max_iterations: int = 50, tolerance: float = RELATIVE_TOLERANCE,
    eps_rho: float = EPS_RHO, chunk: int = CELL_CHUNK, initial_pi=None, initial_u=None,
) -> V3Result:
    """Coordinate ascent on ``q(Z) q(Y)``. Each sweep weakly increases the ELBO."""
    allele = as_f64(allele)
    depth = as_f64(depth)
    reads = as_f64(reads)
    states = np.asarray(states, dtype=np.int64)
    size, baseline, message = resolve_anchor(
        reads, states, library_size, mu0, scale_anchor,
        diploid_blocks=diploid_blocks, diploid_cells=diploid_cells, eps_rho=eps_rho,
    )
    theta = fixed_theta(states)
    rho = amplification(states, eps_rho)
    n_blocks, n_cells = allele.shape
    n_states = states.shape[0]
    if (initial_pi is None) != (initial_u is None):
        raise ValueError("initial_pi and initial_u are restored together")
    if initial_pi is None:
        pi_logits, _u_logits = initialize_logits(n_cells, n_blocks, n_clones, n_states, seed, init)
        pi = softmax(pi_logits)
        u = softmax(_u_logits)
    else:
        init = "checkpoint"
        pi = as_f64(initial_pi).copy()
        u = as_f64(initial_u).copy()
    frozen = np.asarray([] if diploid_blocks is None or scale_anchor != "diploid_blocks" else diploid_blocks, dtype=np.int64)
    if frozen.size:
        diploid_state = _state_index(states, (1, 1))
        u[frozen] = 0.0
        u[frozen, :, diploid_state] = 1.0
    free_blocks = [block for block in range(n_blocks) if block not in set(frozen.tolist())]
    trace = [elbo(pi, u, allele, depth, reads, theta, rho, size, baseline, dispersion, chunk)]
    pi_prior = np.full(n_clones, 1.0 / n_clones)
    u_prior = np.full(n_states, 1.0 / n_states)
    for _ in range(max_iterations):
        scores = _cell_scores(u, allele, depth, reads, theta, rho, size, baseline, dispersion, chunk)
        logits = np.log(pi_prior) + scores
        pi = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        if free_blocks:
            state_scores = _state_scores(
                pi, allele, depth, reads, theta, rho, size, baseline, dispersion, chunk, free_blocks
            )
            for block in free_blocks:
                block_logits = np.log(u_prior) + state_scores[block]
                u[block] = np.exp(block_logits - logsumexp(block_logits, axis=1, keepdims=True))
        updated = elbo(pi, u, allele, depth, reads, theta, rho, size, baseline, dispersion, chunk)
        if relative_change(updated, trace[-1]) < -DECREASE_BUG_TOLERANCE:
            raise RuntimeError("v3 coordinate ascent decreased the ELBO")
        trace.append(updated)
        if relative_change(updated, trace[-2]) < tolerance:
            break
    return V3Result(
        model_name="v3",
        formulation="extension",
        pi=pi,
        u=u,
        theta=theta,
        rho=rho,
        library_size=size,
        mu0=baseline,
        dispersion=float(dispersion),
        scale_anchor=scale_anchor,
        objective_trace=trace,
        init=init,
        seed=int(seed),
        message=message,
        wgd_call=None,
        provenance=provenance(
            seed, "v3", init=init, scale_anchor=scale_anchor, nb_form="mean_dispersion",
            n_iterations=len(trace) - 1,
        ),
        constants={"eps_rho": eps_rho, "dispersion": float(dispersion), "tolerance": tolerance},
    )


def _state_index(states, pair) -> int:
    for index, state in enumerate(states):
        if int(state[0]) == pair[0] and int(state[1]) == pair[1]:
            return index
    raise ValueError(f"state {pair} is not in the catalogue")
