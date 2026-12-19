"""Exact posteriors on the SPEC §11 grids.

Configurations are listed with clone assignments in ``numpy.ndindex`` order
and, inside each clone assignment, state assignments in ``ndindex`` order
reshaped to ``(N, K)`` in C order. 1024 configurations at ``K=2, M=6, N=2, T=2``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from clonophase.mathutil import (
    as_f64,
    log_binom_pmf,
    log_multinomial_pmf,
    log_nb_pmf,
    logsumexp,
    multinomial_probabilities,
)
from clonophase.metrics import co_clustering_from_configs


@dataclass
class ExactPosterior:
    log_evidence: float
    posterior: np.ndarray
    clone_assignments: np.ndarray
    state_assignments: np.ndarray
    model: str
    log_joints: np.ndarray

    @property
    def co_clustering(self) -> np.ndarray:
        return co_clustering_from_configs(self.posterior, self.clone_assignments)


def iter_configurations(n_cells: int, n_blocks: int, n_clones: int, n_states: int):
    clone_grid = list(np.ndindex(*([n_clones] * n_cells))) if n_cells else [()]
    state_grid = list(np.ndindex(*([n_states] * (n_blocks * n_clones))))
    for clones in clone_grid:
        clone_array = np.asarray(clones, dtype=np.int64)
        for states in state_grid:
            state_array = np.asarray(states, dtype=np.int64).reshape(n_blocks, n_clones)
            yield clone_array, state_array


def log_joint_v2(clones, states, allele, depth, reads, theta, rho, lengths, pi_prior, u_prior) -> float:
    """Complete-data log joint of the hard multinomial model with θ and ρ fixed."""
    theta = as_f64(theta)
    total = float(np.sum(np.log(pi_prior[clones])))
    total += float(np.sum(np.log(u_prior[states])))
    for cell, clone in enumerate(clones):
        success = theta[states[:, clone]]
        total += float(np.sum(log_binom_pmf(allele[:, cell], depth[:, cell], success)))
        probabilities = multinomial_probabilities(states[:, clone], rho, lengths)
        total += float(log_multinomial_pmf(reads[:, cell], probabilities))
    return total


def log_joint_v3(
    clones, states, allele, depth, reads, theta, rho, lengths, pi_prior, u_prior,
    library_size, mu0, dispersion,
) -> float:
    """Complete-data log joint of the negative-binomial model. ``lengths`` is unused."""
    del lengths
    theta = as_f64(theta)
    library_size = as_f64(library_size)
    mu0 = as_f64(mu0)
    total = float(np.sum(np.log(pi_prior[clones])))
    total += float(np.sum(np.log(u_prior[states])))
    for cell, clone in enumerate(clones):
        success = theta[states[:, clone]]
        total += float(np.sum(log_binom_pmf(allele[:, cell], depth[:, cell], success)))
        mean = library_size[cell] * mu0 * rho[states[:, clone]]
        total += float(np.sum(log_nb_pmf(reads[:, cell], mean, dispersion)))
    return total


def _enumerate(log_joint, n_cells, n_blocks, n_clones, n_states, model: str) -> ExactPosterior:
    clones = []
    states = []
    weights = []
    for clone_assignment, state_assignment in iter_configurations(n_cells, n_blocks, n_clones, n_states):
        clones.append(clone_assignment)
        states.append(state_assignment)
        weights.append(log_joint(clone_assignment, state_assignment))
    log_weights = as_f64(weights)
    if not np.all(np.isfinite(log_weights)):
        raise RuntimeError("enumerated log joint is not finite")
    log_evidence = float(logsumexp(log_weights))
    posterior = np.exp(log_weights - log_evidence)
    return ExactPosterior(
        log_evidence=log_evidence,
        posterior=posterior,
        clone_assignments=np.stack(clones, axis=0),
        state_assignments=np.stack(states, axis=0),
        model=model,
        log_joints=log_weights,
    )


def configuration_elbo(q_probabilities, log_joints) -> float:
    """``E_q[log joint] - E_q[log q]`` on one enumerated list.

    ``q_probabilities`` must already be aligned with ``log_joints``. This is
    the enumerated ELBO. It is not recomputed from a plugin frequency.
    """
    q_probabilities = as_f64(q_probabilities)
    log_joints = as_f64(log_joints)
    if q_probabilities.shape != log_joints.shape:
        raise ValueError("q and the log joint are not aligned")
    positive = q_probabilities > 0.0
    entropy = float(np.sum(q_probabilities[positive] * np.log(q_probabilities[positive])))
    return float(np.sum(q_probabilities * log_joints) - entropy)


def enumerate_v2(allele, depth, reads, theta, rho, lengths, n_clones: int, pi_prior=None, u_prior=None) -> ExactPosterior:
    """Hard multinomial posterior of ``(Z, Y)``. Counts must come from ``gen_v2_fixed_theta``."""
    n_blocks, n_cells = allele.shape
    n_states = len(theta)
    if pi_prior is None:
        pi_prior = np.full(n_clones, 1.0 / n_clones)
    if u_prior is None:
        u_prior = np.full(n_states, 1.0 / n_states)
    pi_prior = as_f64(pi_prior)
    u_prior = as_f64(u_prior)
    lengths = as_f64(lengths)

    def log_joint(clones, states):
        return log_joint_v2(clones, states, allele, depth, reads, theta, rho, lengths, pi_prior, u_prior)

    return _enumerate(log_joint, n_cells, n_blocks, n_clones, n_states, "v2_hard")


def enumerate_v3(
    allele, depth, reads, theta, rho, library_size, mu0, dispersion, n_clones: int,
    pi_prior=None, u_prior=None,
) -> ExactPosterior:
    """Negative-binomial posterior of ``(Z, Y)``. Counts must come from ``gen_v3_fixed_theta``."""
    n_blocks, n_cells = allele.shape
    n_states = len(theta)
    if pi_prior is None:
        pi_prior = np.full(n_clones, 1.0 / n_clones)
    if u_prior is None:
        u_prior = np.full(n_states, 1.0 / n_states)
    pi_prior = as_f64(pi_prior)
    u_prior = as_f64(u_prior)
    library_size = np.full(n_cells, float(library_size)) if np.isscalar(library_size) else as_f64(library_size)
    mu0 = np.full(n_blocks, float(mu0)) if np.isscalar(mu0) else as_f64(mu0)

    def log_joint(clones, states):
        return log_joint_v3(
            clones, states, allele, depth, reads, theta, rho, None, pi_prior, u_prior,
            library_size, mu0, dispersion,
        )

    return _enumerate(log_joint, n_cells, n_blocks, n_clones, n_states, "v3")


def enumerate_simulation(simulation, n_clones: int | None = None, eps_rho: float = 1e-3) -> ExactPosterior:
    """Enumerate a fixed-θ simulation. Refuses ``gen_v2_random_theta``.

    Fixed-θ enumeration reads only ``gen_v2_fixed_theta`` or
    ``gen_v3_fixed_theta``. Passing the random-θ generator is the
    misspecification check in SPEC §11.4, not the §11.2 pass.
    ``eps_rho`` must be the floor used to draw the counts. The default is
    the extension value in SPEC §13.
    """
    from clonophase.mathutil import amplification

    name = simulation.generator_name
    clones = int(simulation.state_assignments.shape[1] if n_clones is None else n_clones)
    if name == "gen_v2_random_theta":
        raise ValueError(
            "fixed-theta enumeration does not read gen_v2_random_theta; "
            "that draw is a misspecification check, not the section 11.2 pass"
        )
    rho = amplification(simulation.states, eps_rho)
    if name == "gen_v2_fixed_theta":
        if simulation.theta_source != "fixed_prior_mean":
            raise ValueError("gen_v2_fixed_theta must store theta_source fixed_prior_mean")
        return enumerate_v2(
            simulation.allele_count,
            simulation.allele_depth,
            simulation.read_depth,
            simulation.theta,
            rho,
            simulation.block_lengths,
            clones,
        )
    if name == "gen_v3_fixed_theta":
        if simulation.theta_source != "fixed_prior_mean":
            raise ValueError("gen_v3_fixed_theta must store theta_source fixed_prior_mean")
        return enumerate_v3(
            simulation.allele_count,
            simulation.allele_depth,
            simulation.read_depth,
            simulation.theta,
            rho,
            simulation.library_size,
            simulation.mu0,
            simulation.dispersion,
            clones,
        )
    raise ValueError(f"{name} is not a fixed-theta enumeration source")
