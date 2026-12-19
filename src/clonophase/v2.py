"""V2 practical model: fixed θ, fixed block fractions, floored amplification.

``v2_plugin`` plugs ``ũ`` into the multinomial frequency and ascends that
objective, including the KL term in ``Y``. ``v2_hard_elbo`` replaces the
plug-in by the expectation of ``log f(Y)`` under the factorized ``q(Y)``.
The two functions are not the same model. ``v2_printed``, with a free normal
``γ``, is specified in SPEC §5 and is not a standard experiment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from clonophase.constants import (
    CELL_CHUNK,
    DECREASE_BUG_TOLERANCE,
    EPS_RHO,
    RELATIVE_TOLERANCE,
    V2_PSEUDOCOUNT,
)
from clonophase.mathutil import (
    amplification,
    as_f64,
    block_fractions,
    fixed_theta,
    log_binom_pmf,
    log_multinomial_pmf,
    logsumexp,
    multinomial_probabilities,
    relative_change,
    softmax,
    softmax_jacobian_gradient,
)
from clonophase.provenance import provenance

V2_PRINTED_STATUS = "specified but not a standard experiment"


@dataclass
class V2Result:
    model_name: str
    formulation: str
    objective: str
    pi: np.ndarray
    u: np.ndarray
    theta: np.ndarray
    rho: np.ndarray
    objective_trace: list
    init: str
    seed: int
    provenance: dict
    stopped_reason: str = ""
    wgd_call: None = None
    constants: dict = field(default_factory=dict)


def practical_parameters(states, lengths, eps_rho: float = EPS_RHO, pseudocount: float = V2_PSEUDOCOUNT):
    """Fixed parameters of ``v2_practical``. θ is the beta prior mean."""
    states = np.asarray(states, dtype=np.int64)
    theta = fixed_theta(states, pseudocount)
    rho = amplification(states, eps_rho)
    fractions = block_fractions(lengths)
    return theta, rho, fractions


def initialize_logits(n_cells, n_blocks, n_clones, n_states, seed: int, init: str):
    """Reference start, or the diagnostic fixed point ``init_symmetric``.

    Logits are drawn cell-then-clone for ``π``, then block-then-clone-then-state
    for ``u``. A fresh normal draw is used for every clone.
    """
    if init == "symmetric":
        return (
            np.zeros((n_cells, n_clones), dtype=np.float64),
            np.zeros((n_blocks, n_clones, n_states), dtype=np.float64),
        )
    if init != "reference":
        raise ValueError("init must be 'reference' or 'symmetric'")
    rng = np.random.default_rng(int(seed))
    pi_logits = rng.normal(size=(n_cells, n_clones))
    u_logits = rng.normal(size=(n_blocks, n_clones, n_states))
    return pi_logits, u_logits


def _pi_prior(n_clones: int) -> np.ndarray:
    return np.full(n_clones, 1.0 / n_clones, dtype=np.float64)


def _u_prior(n_states: int) -> np.ndarray:
    return np.full(n_states, 1.0 / n_states, dtype=np.float64)


def _baf_cell_scores(u, allele, depth, theta, chunk: int) -> np.ndarray:
    """``sum_{i,t} ũ_ikt log Binomial``. Shape ``(M, K)``. Chunked over cells."""
    n_blocks, n_clones, n_states = u.shape
    n_cells = allele.shape[1]
    scores = np.empty((n_cells, n_clones), dtype=np.float64)
    del n_blocks
    for start in range(0, n_cells, chunk):
        stop = min(n_cells, start + chunk)
        log_likelihood = log_binom_pmf(
            allele[:, start:stop, None],
            depth[:, start:stop, None],
            theta[None, None, :],
        )
        scores[start:stop] = np.einsum("ikt,ict->ck", u, log_likelihood, optimize=True)
    return scores


def _baf_state_scores(pi, allele, depth, theta, chunk: int) -> np.ndarray:
    """``sum_j π_jk log Binomial``. Shape ``(N, K, T)``."""
    n_blocks = allele.shape[0]
    n_clones = pi.shape[1]
    n_states = theta.shape[0]
    scores = np.zeros((n_blocks, n_clones, n_states), dtype=np.float64)
    n_cells = allele.shape[1]
    for start in range(0, n_cells, chunk):
        stop = min(n_cells, start + chunk)
        log_likelihood = log_binom_pmf(
            allele[:, start:stop, None],
            depth[:, start:stop, None],
            theta[None, None, :],
        )
        scores += np.einsum("ck,nct->nkt", pi[start:stop], log_likelihood, optimize=True)
    return scores


def plugin_frequencies(u, rho, fractions):
    """Plug ``ũ`` into (4.13). Returns ``(ρ̄, f)``."""
    rho_bar = np.einsum("nkt,t->nk", u, rho)
    rate = fractions[:, None] * rho_bar
    normalizer = np.sum(rate, axis=0)
    if np.any(normalizer <= 0.0):
        raise RuntimeError("multinomial structural zero: the floored amplification has a zero normalizer")
    return rho_bar, rate / normalizer


def _check_structural_zero(frequencies, reads, pi) -> None:
    expected = pi.T @ reads.T
    # expected has shape (K, N). A zero frequency that still expects reads stops the fit.
    if np.any((frequencies.T <= 0.0) & (expected > 0.0)):
        raise RuntimeError("multinomial structural zero: f_ik = 0 while R_ij > 0")


def plugin_objective(pi, u, allele, depth, reads, theta, rho, fractions, chunk: int = CELL_CHUNK) -> float:
    """Plugin ELBO, including both KL terms. This is not the hard-model ELBO."""
    _, frequencies = plugin_frequencies(u, rho, fractions)
    _check_structural_zero(frequencies, reads, pi)
    baf = _baf_cell_scores(u, allele, depth, theta, chunk)
    depth_term = reads.T @ np.log(frequencies)
    coefficient = _multinomial_coefficient(reads)
    expected = np.sum(pi * (baf + depth_term + coefficient[:, None]))
    return float(expected - _kl(pi, _pi_prior(pi.shape[1])) - _kl(u, _u_prior(u.shape[-1])))


def _multinomial_coefficient(reads) -> np.ndarray:
    from scipy.special import gammaln

    total = np.sum(reads, axis=0)
    return gammaln(total + 1.0) - np.sum(gammaln(reads + 1.0), axis=0)


def _kl(probabilities, prior) -> float:
    return float(np.sum(probabilities * np.log(probabilities / prior)))


def plugin_euclidean_gradient(pi, u, allele, depth, reads, theta, rho, fractions, chunk: int = CELL_CHUNK):
    """``∂J/∂ũ``, including ``-log(ũ/u) - 1``.

    The final ``-1`` is removed by the softmax Jacobian. The KL term is not.
    """
    rho_bar, frequencies = plugin_frequencies(u, rho, fractions)
    n_weight = np.einsum("jk,nj->nk", pi, reads)
    total_weight = np.sum(n_weight, axis=0)
    depth_derivative = (n_weight - total_weight * frequencies) / rho_bar
    gradient = _baf_state_scores(pi, allele, depth, theta, chunk)
    gradient = gradient + depth_derivative[:, :, None] * rho[None, None, :]
    gradient = gradient - np.log(u / _u_prior(u.shape[-1])) - 1.0
    return gradient


def plugin_logit_gradient(pi, u, allele, depth, reads, theta, rho, fractions, chunk: int = CELL_CHUNK):
    """``∇_λ J`` for ``ũ = softmax(λ)``. Drops a likelihood-only gradient on purpose."""
    euclidean = plugin_euclidean_gradient(pi, u, allele, depth, reads, theta, rho, fractions, chunk)
    return softmax_jacobian_gradient(u, euclidean)


def _clone_configs(n_blocks: int, n_states: int):
    if n_states ** n_blocks > 256:
        raise ValueError(
            "v2_hard_elbo enumerates T**N state configurations per clone. "
            "Off the §11 grid the reference objective is v2_plugin."
        )
    configs = []
    for flat in np.ndindex(*([n_states] * n_blocks)):
        configs.append(np.asarray(flat, dtype=np.int64))
    return configs


def _hard_depth_tables(u, reads, rho, fractions):
    """Expected ``log Mult`` and its value given one block's state.

    ``expected`` has shape ``(M, K)``. ``conditional`` has shape ``(N, K, T, M)``
    and entry ``[i, k, t]`` is ``E[log Mult | y_ik = t]``, which does not depend
    on ``ũ_ikt``.
    """
    n_blocks, n_clones, n_states = u.shape
    n_cells = reads.shape[1]
    configs = _clone_configs(n_blocks, n_states)
    expected = np.zeros((n_cells, n_clones), dtype=np.float64)
    conditional = np.zeros((n_blocks, n_clones, n_states, n_cells), dtype=np.float64)
    for clone in range(n_clones):
        log_paths = []
        weights = []
        for config in configs:
            weight = float(np.prod(u[np.arange(n_blocks), clone, config]))
            probabilities = multinomial_probabilities(config, rho, fractions)
            log_paths.append(log_multinomial_pmf(reads.T, probabilities))
            weights.append(weight)
        weights = as_f64(weights)
        log_paths = np.stack(log_paths, axis=0)
        expected[:, clone] = weights @ log_paths
        for block in range(n_blocks):
            for state in range(n_states):
                direct = np.zeros(n_cells, dtype=np.float64)
                mass = 0.0
                for path, config in zip(log_paths, configs):
                    if int(config[block]) != state:
                        continue
                    weight = 1.0
                    for other, other_state in enumerate(config):
                        if other == block:
                            continue
                        weight *= float(u[other, clone, int(other_state)])
                    direct += weight * path
                    mass += weight
                if mass <= 0.0:
                    raise RuntimeError("conditional state distribution has zero mass")
                conditional[block, clone, state] = direct / mass
    return expected, conditional


def hard_objective(pi, u, allele, depth, reads, theta, rho, fractions, chunk: int = CELL_CHUNK) -> float:
    """Enumerated ELBO ``E_q[log p] - KL(q||p)`` of the hard multinomial model."""
    baf = _baf_cell_scores(u, allele, depth, theta, chunk)
    expected_depth, _ = _hard_depth_tables(u, reads, rho, fractions)
    expected = np.sum(pi * (baf + expected_depth))
    return float(expected - _kl(pi, _pi_prior(pi.shape[1])) - _kl(u, _u_prior(u.shape[-1])))


def hard_logit_gradient(pi, u, allele, depth, reads, theta, rho, fractions, chunk: int = CELL_CHUNK):
    """Logit gradient of the hard ELBO, not of ``E_q[log p]`` alone."""
    _, conditional = _hard_depth_tables(u, reads, rho, fractions)
    # conditional is (N, K, T, M). Sum over cells with weight π_jk.
    depth_part = np.einsum("ck,nktc->nkt", pi, conditional, optimize=True)
    gradient = _baf_state_scores(pi, allele, depth, theta, chunk) + depth_part
    gradient = gradient - np.log(u / _u_prior(u.shape[-1])) - 1.0
    return softmax_jacobian_gradient(u, gradient)


def _update_pi_from_scores(scores) -> np.ndarray:
    """Closed form. ``scores[j, k]`` already includes the expected complete log-likelihood."""
    log_prior = np.log(_pi_prior(scores.shape[1]))
    logits = log_prior + scores
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def _backtracking(logits, objective, gradient):
    base = objective(logits)
    eta = 1.0
    for _ in range(40):
        candidate = logits + eta * gradient
        value = objective(candidate)
        if relative_change(value, base) >= -DECREASE_BUG_TOLERANCE:
            return candidate, value
        eta *= 0.5
    return logits, base


def hard_coordinate_update(pi, u, allele, depth, reads, theta, rho, fractions, chunk: int = CELL_CHUNK):
    """Optimal categorical update of one block at a time.

    Given the other blocks, ``E[log p | y_ik = t]`` does not depend on
    ``ũ_ikt``, so the maximizer is the normalized exponential of that
    expectation plus ``log u_t``. A sweep over blocks is coordinate ascent.
    """
    u = np.array(u, copy=True)
    n_blocks = u.shape[0]
    prior = _u_prior(u.shape[-1])
    baf = _baf_state_scores(pi, allele, depth, theta, chunk)
    for block in range(n_blocks):
        _, conditional = _hard_depth_tables(u, reads, rho, fractions)
        depth_part = np.einsum("jk,ktj->kt", pi, conditional[block], optimize=True)
        logits = np.log(prior) + baf[block] + depth_part
        u[block] = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    return u


def _fit(
    objective_name, objective, logit_gradient, score_fn, data, *,
    seed, init, max_iterations, tolerance, chunk, update_u=None,
    initial_pi=None, initial_u=None, eps_rho=EPS_RHO,
):
    allele, depth, reads, theta, rho, fractions = data
    n_blocks, n_cells = allele.shape
    n_states = theta.shape[0]
    n_clones = score_fn.n_clones
    if (initial_pi is None) != (initial_u is None):
        raise ValueError("initial_pi and initial_u are restored together")
    if initial_pi is None:
        pi_logits, u_logits = initialize_logits(n_cells, n_blocks, n_clones, n_states, seed, init)
        pi = softmax(pi_logits)
        u = softmax(u_logits)
    else:
        # Restoring probabilities, not the original logit offset. Softmax is
        # invariant to a per-simplex shift, so log(u) is a valid preimage.
        init = "checkpoint"
        pi = as_f64(initial_pi).copy()
        u = as_f64(initial_u).copy()
        u_logits = np.log(np.clip(u, 1e-300, 1.0))
    trace = [objective(pi, u)]
    for _ in range(max_iterations):
        scores = score_fn(pi, u)
        updated_pi = _update_pi_from_scores(scores)
        after_pi = objective(updated_pi, u)
        if relative_change(after_pi, trace[-1]) < -DECREASE_BUG_TOLERANCE:
            raise RuntimeError(f"{objective_name} decreased at the closed-form π update")
        pi = updated_pi

        if update_u is None:
            def value_at(logits, pi=pi):
                return objective(pi, softmax(logits))

            gradient = logit_gradient(pi, u)
            u_logits, _ = _backtracking(u_logits, value_at, gradient)
            u = softmax(u_logits)
        else:
            u = update_u(pi, u)
            u_logits = np.log(np.clip(u, 1e-300, 1.0))
        updated = objective(pi, u)
        if relative_change(updated, trace[-1]) < -DECREASE_BUG_TOLERANCE:
            raise RuntimeError(f"{objective_name} decreased on a stored step")
        trace.append(updated)
        if relative_change(updated, trace[-2]) < tolerance:
            break
    model_name = "v2_plugin" if objective_name == "plugin" else "v2_hard_elbo"
    return V2Result(
        model_name=model_name,
        formulation="historical" if model_name == "v2_plugin" else "corrected",
        objective=objective_name,
        pi=pi,
        u=u,
        theta=theta,
        rho=rho,
        objective_trace=trace,
        init=init,
        seed=int(seed),
        provenance=provenance(
            seed, model_name, init=init, formulation="v2_practical",
            n_iterations=len(trace) - 1,
        ),
        constants={"eps_rho": float(eps_rho), "pseudocount": V2_PSEUDOCOUNT, "tolerance": tolerance},
    )


class _PluginScores:
    def __init__(self, allele, depth, reads, theta, rho, fractions, n_clones, chunk):
        self.allele = allele
        self.depth = depth
        self.reads = reads
        self.theta = theta
        self.rho = rho
        self.fractions = fractions
        self.n_clones = n_clones
        self.chunk = chunk

    def __call__(self, pi, u):
        del pi
        _, frequencies = plugin_frequencies(u, self.rho, self.fractions)
        baf = _baf_cell_scores(u, self.allele, self.depth, self.theta, self.chunk)
        return baf + self.reads.T @ np.log(frequencies)


class _HardScores:
    def __init__(self, allele, depth, reads, theta, rho, fractions, n_clones, chunk):
        self.allele = allele
        self.depth = depth
        self.reads = reads
        self.theta = theta
        self.rho = rho
        self.fractions = fractions
        self.n_clones = n_clones
        self.chunk = chunk

    def __call__(self, pi, u):
        del pi
        baf = _baf_cell_scores(u, self.allele, self.depth, self.theta, self.chunk)
        expected, _ = _hard_depth_tables(u, self.reads, self.rho, self.fractions)
        return baf + expected


def _pack(allele, depth, reads, states, lengths, eps_rho):
    allele = as_f64(allele)
    depth = as_f64(depth)
    reads = as_f64(reads)
    theta, rho, fractions = practical_parameters(states, lengths, eps_rho)
    return allele, depth, reads, theta, rho, fractions


def fit_v2_plugin(
    allele, depth, reads, states, lengths, *, n_clones: int, seed: int = 0,
    init: str = "reference", max_iterations: int = 50, tolerance: float = RELATIVE_TOLERANCE,
    eps_rho: float = EPS_RHO, chunk: int = CELL_CHUNK, initial_pi=None, initial_u=None,
) -> V2Result:
    """Coordinate ascent on the plugin objective. Not the ELBO of the hard model."""
    data = _pack(allele, depth, reads, states, lengths, eps_rho)
    allele, depth, reads, theta, rho, fractions = data

    def objective(pi, u):
        return plugin_objective(pi, u, allele, depth, reads, theta, rho, fractions, chunk)

    def gradient(pi, u):
        return plugin_logit_gradient(pi, u, allele, depth, reads, theta, rho, fractions, chunk)

    scores = _PluginScores(allele, depth, reads, theta, rho, fractions, n_clones, chunk)
    return _fit(
        "plugin", objective, gradient, scores, data, seed=seed, init=init,
        max_iterations=max_iterations, tolerance=tolerance, chunk=chunk,
        initial_pi=initial_pi, initial_u=initial_u, eps_rho=eps_rho,
    )


def fit_v2_hard_elbo(
    allele, depth, reads, states, lengths, *, n_clones: int, seed: int = 0,
    init: str = "reference", max_iterations: int = 50, tolerance: float = RELATIVE_TOLERANCE,
    eps_rho: float = EPS_RHO, chunk: int = CELL_CHUNK, initial_pi=None, initial_u=None,
) -> V2Result:
    """Coordinate ascent on the enumerated hard ELBO."""
    data = _pack(allele, depth, reads, states, lengths, eps_rho)
    allele, depth, reads, theta, rho, fractions = data

    def objective(pi, u):
        return hard_objective(pi, u, allele, depth, reads, theta, rho, fractions, chunk)

    def gradient(pi, u):
        return hard_logit_gradient(pi, u, allele, depth, reads, theta, rho, fractions, chunk)

    scores = _HardScores(allele, depth, reads, theta, rho, fractions, n_clones, chunk)

    def update_u(pi, variational_u):
        return hard_coordinate_update(
            pi, variational_u, allele, depth, reads, theta, rho, fractions, chunk
        )

    return _fit(
        "hard", objective, gradient, scores, data, seed=seed, init=init,
        max_iterations=max_iterations, tolerance=tolerance, chunk=chunk, update_u=update_u,
        initial_pi=initial_pi, initial_u=initial_u, eps_rho=eps_rho,
    )
