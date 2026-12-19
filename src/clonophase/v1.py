"""V1 BAF transfer from DNA labels to RNA cells. SPEC.md §4.

``v1_gibbs`` is the corrected Gibbs sampler. It draws every catalogue beta,
including unused pairs, and it has no rejection branch. ``v1_hillclimb`` is
historical Algorithm 2: a full-conditional proposal is kept only when the
likelihood, which excludes the beta prior, increases.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import betaln

from clonophase.constants import V1_BURNIN_FRACTION, V1_C, V1_EPSILON, V1_GIBBS_SWEEPS
from clonophase.mathutil import as_f64, log_binom_pmf, logsumexp
from clonophase.provenance import provenance


def beta_prior(state, concentration: float = V1_C, epsilon: float = V1_EPSILON):
    """Historical beta prior whose mode is the maternal copy fraction.

    Extension defaults are ``concentration = 2`` and ``epsilon = 0.01``.
    ``(0, 0)`` is outside the V1 catalogue.
    """
    maternal = int(state[0])
    paternal = int(state[1])
    if maternal == 0 and paternal == 0:
        raise ValueError("(0, 0) is outside the V1 catalogue")
    if maternal == 0:
        return 1.0, 1.0 + float(epsilon)
    beta = (float(concentration) - 1.0) * (paternal / maternal) + 1.0
    return float(concentration), beta


def prior_mean(state, concentration: float = V1_C, epsilon: float = V1_EPSILON) -> float:
    """``α / (α + β)``. This is the corrected initial value, not the mode."""
    alpha, beta = beta_prior(state, concentration, epsilon)
    return alpha / (alpha + beta)


def prior_parameters(states, concentration: float = V1_C, epsilon: float = V1_EPSILON):
    states = np.asarray(states, dtype=np.int64)
    alpha = np.empty(states.shape[0], dtype=np.float64)
    beta = np.empty(states.shape[0], dtype=np.float64)
    for index, state in enumerate(states):
        alpha[index], beta[index] = beta_prior(state, concentration, epsilon)
    return alpha, beta


def _configuration_index(assignments, labels):
    """State of each segment for each cell. ``assignments`` is ``(N, K)``."""
    return assignments[:, labels]


def label_log_scores(allele_count, allele_depth, theta, assignments, frequencies) -> np.ndarray:
    """Statement 4.2 in log space. DNA counts do not enter.

    Returns an array of shape ``(n_rna, K)``.
    """
    allele_count = as_f64(allele_count)
    allele_depth = as_f64(allele_depth)
    theta = as_f64(theta)
    assignments = np.asarray(assignments, dtype=np.int64)
    frequencies = as_f64(frequencies)
    n_segments, n_rna = allele_count.shape
    n_clones = assignments.shape[1]
    scores = np.empty((n_rna, n_clones), dtype=np.float64)
    for clone in range(n_clones):
        success = theta[np.arange(n_segments), assignments[:, clone]]
        log_likelihood = log_binom_pmf(allele_count, allele_depth, success[:, None])
        scores[:, clone] = np.log(frequencies[clone]) + np.sum(log_likelihood, axis=0)
    return scores


def label_probabilities(allele_count, allele_depth, theta, assignments, frequencies) -> np.ndarray:
    """Categorical probabilities from Statement 4.2."""
    scores = label_log_scores(allele_count, allele_depth, theta, assignments, frequencies)
    return np.exp(scores - logsumexp(scores, axis=1, keepdims=True))


def sufficient_statistics(
    dna_allele,
    dna_depth,
    dna_labels,
    rna_allele,
    rna_depth,
    rna_labels,
    assignments,
    n_states: int,
):
    """``(u, v)`` in Statement 4.3. Every state is present, even at zero counts."""
    n_segments = assignments.shape[0]
    maternal = np.zeros((n_segments, n_states), dtype=np.float64)
    paternal = np.zeros((n_segments, n_states), dtype=np.float64)
    _accumulate(maternal, paternal, dna_allele, dna_depth, dna_labels, assignments)
    _accumulate(maternal, paternal, rna_allele, rna_depth, rna_labels, assignments)
    return maternal, paternal


def _accumulate(maternal, paternal, allele, depth, labels, assignments):
    labels = np.asarray(labels, dtype=np.int64)
    if labels.size == 0:
        return
    states = assignments[:, labels]
    flat_states = states.reshape(-1)
    flat_allele = as_f64(allele).reshape(-1)
    flat_depth = as_f64(depth).reshape(-1)
    segment_index = np.repeat(np.arange(assignments.shape[0]), labels.shape[0])
    np.add.at(maternal, (segment_index, flat_states), flat_allele)
    np.add.at(paternal, (segment_index, flat_states), flat_depth - flat_allele)


def conditional_beta_parameters(alpha, beta, maternal_counts, paternal_counts):
    """Statement 4.3. Unused pairs keep the prior parameters."""
    return alpha + maternal_counts, beta + paternal_counts


def likelihood(theta, rna_labels, dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, assignments, frequencies) -> float:
    """Likelihood (4.2) with DNA labels fixed. The beta prior is not included."""
    frequencies = as_f64(frequencies)
    total = float(np.sum(np.log(frequencies[np.asarray(rna_labels, dtype=np.int64)])))
    total += _binomial_evidence(theta, dna_allele, dna_depth, dna_labels, assignments)
    total += _binomial_evidence(theta, rna_allele, rna_depth, rna_labels, assignments)
    return total


def _binomial_evidence(theta, allele, depth, labels, assignments) -> float:
    if np.asarray(labels).size == 0:
        return 0.0
    states = assignments[:, np.asarray(labels, dtype=np.int64)]
    n_segments = assignments.shape[0]
    success = theta[np.arange(n_segments)[:, None], states]
    return float(np.sum(log_binom_pmf(allele, depth, success)))


def enumerate_label_posterior(
    dna_allele,
    dna_depth,
    dna_labels,
    rna_allele,
    rna_depth,
    assignments,
    states,
    frequencies,
    concentration: float = V1_C,
    epsilon: float = V1_EPSILON,
) -> dict:
    """Exact posterior of RNA labels after integrating θ with the beta integral.

    Binomial coefficients do not depend on the label assignment and are omitted.
    """
    assignments = np.asarray(assignments, dtype=np.int64)
    frequencies = as_f64(frequencies)
    alpha, beta = prior_parameters(states, concentration, epsilon)
    n_segments, n_clones = assignments.shape
    n_rna = rna_allele.shape[1]
    n_states = alpha.shape[0]
    labels = np.stack(np.meshgrid(*([np.arange(n_clones)] * n_rna), indexing="ij"), axis=-1)
    # meshgrid ij gives shape (K, K, ..., K, n_rna). Flatten to (K**M, M).
    labels = labels.reshape(-1, n_rna)
    log_weights = np.empty(labels.shape[0], dtype=np.float64)
    for index, assignment in enumerate(labels):
        maternal, paternal = sufficient_statistics(
            dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, assignment, assignments, n_states
        )
        log_weights[index] = np.sum(np.log(frequencies[assignment]))
        log_weights[index] += np.sum(betaln(alpha + maternal, beta + paternal) - betaln(alpha, beta))
    log_evidence = float(logsumexp(log_weights))
    posterior = np.exp(log_weights - log_evidence)
    return {
        "log_evidence": log_evidence,
        "posterior": posterior,
        "assignments": labels.astype(np.int64),
    }


def _ess(samples: np.ndarray) -> tuple[float, str]:
    """Initial-positive-sequence effective sample size of one binary series.

    A constant series has zero variance, so the autocorrelation is undefined.
    The status is ``constant_chain`` and the size is NaN. The length of a stuck
    chain is not a sample size and is not evidence that the chain mixed.
    A series shorter than four draws is ``too_short`` and is also NaN.
    """
    series = as_f64(samples)
    n_samples = int(series.shape[0])
    centered = series - np.mean(series)
    if n_samples < 4:
        return float("nan"), "too_short"
    if np.allclose(centered, 0.0):
        return float("nan"), "constant_chain"
    variance = float(np.dot(centered, centered) / n_samples)
    if variance <= 0.0:
        return float("nan"), "constant_chain"
    series = centered
    n_fft = 1 << int(np.ceil(np.log2(2 * n_samples)))
    spectrum = np.fft.rfft(series, n=n_fft)
    autocorr = np.fft.irfft(spectrum * np.conjugate(spectrum), n=n_fft)[:n_samples].real
    autocorr /= variance * n_samples
    total = 0.0
    lag = 1
    while lag + 1 < n_samples:
        pair = float(autocorr[lag] + autocorr[lag + 1])
        if pair < 0.0:
            break
        total += pair
        lag += 2
    tau = 1.0 + 2.0 * total
    return (float(n_samples / tau) if tau > 0.0 else float(n_samples)), "computed"


@dataclass
class V1Result:
    model_name: str
    formulation: str
    theta: np.ndarray
    initial_theta: np.ndarray
    label_probabilities: np.ndarray
    label_samples: np.ndarray
    frequencies: np.ndarray
    log_objective_trace: list
    n_rejected: int
    n_unused_draws: int
    effective_sample_size: float
    ess_status: str
    burnin: int
    provenance: dict
    accepts_all: bool = field(default=False)


def _initial_theta(states, n_segments, concentration, epsilon):
    means = np.array([prior_mean(state, concentration, epsilon) for state in states], dtype=np.float64)
    return np.broadcast_to(means, (n_segments, means.shape[0])).copy()


def v1_gibbs(
    dna_allele,
    dna_depth,
    dna_labels,
    rna_allele,
    rna_depth,
    assignments,
    states,
    frequencies=None,
    *,
    seed: int = 0,
    n_sweeps: int = V1_GIBBS_SWEEPS,
    burnin_fraction: float = V1_BURNIN_FRACTION,
    concentration: float = V1_C,
    epsilon: float = V1_EPSILON,
) -> V1Result:
    """Corrected Gibbs sampler. Every proposal is accepted."""
    return _run_v1(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, assignments, states, frequencies,
        seed=seed, n_sweeps=n_sweeps, burnin_fraction=burnin_fraction,
        concentration=concentration, epsilon=epsilon, hillclimb=False,
    )


def v1_hillclimb(
    dna_allele,
    dna_depth,
    dna_labels,
    rna_allele,
    rna_depth,
    assignments,
    states,
    frequencies=None,
    *,
    seed: int = 0,
    max_proposals: int = 200,
    concentration: float = V1_C,
    epsilon: float = V1_EPSILON,
) -> V1Result:
    """Historical Algorithm 2. Not the reference inference and not a Gibbs sampler."""
    return _run_v1(
        dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, assignments, states, frequencies,
        seed=seed, n_sweeps=max_proposals, burnin_fraction=0.0,
        concentration=concentration, epsilon=epsilon, hillclimb=True,
    )


def _run_v1(
    dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, assignments, states, frequencies,
    *, seed, n_sweeps, burnin_fraction, concentration, epsilon, hillclimb,
):
    dna_allele = as_f64(dna_allele)
    dna_depth = as_f64(dna_depth)
    rna_allele = as_f64(rna_allele)
    rna_depth = as_f64(rna_depth)
    dna_labels = np.asarray(dna_labels, dtype=np.int64)
    assignments = np.asarray(assignments, dtype=np.int64)
    states = np.asarray(states, dtype=np.int64)
    n_segments, n_rna = rna_allele.shape
    n_clones = assignments.shape[1]
    if frequencies is None:
        frequencies = np.full(n_clones, 1.0 / n_clones, dtype=np.float64)
    frequencies = as_f64(frequencies)
    alpha, beta = prior_parameters(states, concentration, epsilon)
    rng = np.random.default_rng(int(seed))
    labels = rng.choice(n_clones, size=n_rna, p=frequencies)
    theta = _initial_theta(states, n_segments, concentration, epsilon)
    initial_theta = theta.copy()
    objective = likelihood(
        theta, labels, dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, assignments, frequencies
    )
    samples = []
    trace = [objective]
    n_rejected = 0
    n_unused = 0
    sweeps_run = 0
    for _ in range(n_sweeps):
        probabilities = label_probabilities(rna_allele, rna_depth, theta, assignments, frequencies)
        proposed_labels = np.array(
            [rng.choice(n_clones, p=probabilities[cell]) for cell in range(n_rna)],
            dtype=np.int64,
        )
        maternal, paternal = sufficient_statistics(
            dna_allele, dna_depth, dna_labels, rna_allele, rna_depth, proposed_labels, assignments, alpha.shape[0]
        )
        posterior_alpha, posterior_beta = conditional_beta_parameters(alpha, beta, maternal, paternal)
        unused = (maternal == 0.0) & (paternal == 0.0)
        n_unused += int(np.sum(unused))
        proposed_theta = rng.beta(posterior_alpha, posterior_beta)
        proposed_objective = likelihood(
            proposed_theta, proposed_labels, dna_allele, dna_depth, dna_labels,
            rna_allele, rna_depth, assignments, frequencies,
        )
        sweeps_run += 1
        if hillclimb and proposed_objective <= objective:
            n_rejected += 1
            trace.append(objective)
            break
        labels = proposed_labels
        theta = proposed_theta
        objective = proposed_objective
        samples.append(labels.copy())
        trace.append(objective)
    sample_array = np.asarray(samples, dtype=np.int64) if samples else np.zeros((0, n_rna), dtype=np.int64)
    burnin = 0 if hillclimb else int(np.floor(burnin_fraction * sample_array.shape[0]))
    kept = sample_array[burnin:]
    probabilities = np.zeros((n_rna, n_clones), dtype=np.float64)
    if kept.size:
        for clone in range(n_clones):
            probabilities[:, clone] = np.mean(kept == clone, axis=0)
    ess_pairs = []
    if kept.shape[0] > 1:
        for cell in range(n_rna):
            ess_pairs.append(_ess((kept[:, cell] == kept[-1, cell]).astype(np.float64)))
    statuses = [status for _value, status in ess_pairs]
    computed = [value for value, status in ess_pairs if status == "computed" and np.isfinite(value)]
    if not ess_pairs:
        ess_status = "empty"
        ess_value = float("nan")
    elif "constant_chain" in statuses:
        # One stuck cell is enough. A finite ESS on the other cells would hide it.
        ess_status = "constant_chain"
        ess_value = float("nan")
    elif computed:
        ess_status = "computed"
        ess_value = float(min(computed))
    else:
        ess_status = "too_short"
        ess_value = float("nan")
    model_name = "v1_hillclimb" if hillclimb else "v1_gibbs"
    return V1Result(
        model_name=model_name,
        formulation="historical" if hillclimb else "corrected",
        theta=theta,
        initial_theta=initial_theta,
        label_probabilities=probabilities,
        label_samples=sample_array,
        frequencies=frequencies,
        log_objective_trace=trace,
        n_rejected=n_rejected,
        n_unused_draws=n_unused,
        effective_sample_size=ess_value,
        ess_status=ess_status,
        burnin=burnin,
        provenance=provenance(
            seed, model_name, n_sweeps=sweeps_run, concentration=concentration, epsilon=epsilon,
        ),
        accepts_all=not hillclimb,
    )
