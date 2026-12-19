"""Four generators with isolated child streams. SPEC.md §11.4.

``numpy.random.SeedSequence(seed).spawn(4)`` is consumed in this order and
in no other order: ``gen_v1``, ``gen_v2_fixed_theta``, ``gen_v2_random_theta``,
``gen_v3_fixed_theta``. Each generator reads only its own child. The historical
cell-tied draw of one ``θ_i`` per cell is not implemented.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from clonophase.constants import EPS_RHO, SPEC_VERSION, V1_C, V1_EPSILON, V2_PSEUDOCOUNT
from clonophase.mathutil import amplification, block_fractions, fixed_theta, multinomial_probabilities
from clonophase.v1 import beta_prior

GENERATOR_ORDER = (
    "gen_v1",
    "gen_v2_fixed_theta",
    "gen_v2_random_theta",
    "gen_v3_fixed_theta",
)

THETA_SOURCE = {
    "gen_v1": "v1_beta_prior",
    "gen_v2_fixed_theta": "fixed_prior_mean",
    "gen_v2_random_theta": "beta_per_block_and_state",
    "gen_v3_fixed_theta": "fixed_prior_mean",
}


def child_generator(seed: int, name: str) -> np.random.Generator:
    """Return the child stream reserved for ``name``. Other children are untouched."""
    if name not in GENERATOR_ORDER:
        raise KeyError(name)
    children = np.random.SeedSequence(int(seed)).spawn(len(GENERATOR_ORDER))
    return np.random.default_rng(children[GENERATOR_ORDER.index(name)])


@dataclass
class Simulation:
    generator_name: str
    theta_source: str
    seed: int
    spec_version: str
    states: np.ndarray
    theta: np.ndarray
    clone_labels: np.ndarray
    state_assignments: np.ndarray
    allele_count: np.ndarray
    allele_depth: np.ndarray
    read_depth: np.ndarray
    library_size: np.ndarray | None = None
    mu0: np.ndarray | None = None
    dispersion: float | None = None
    block_lengths: np.ndarray | None = None
    dna_labels: np.ndarray | None = None
    rna_labels: np.ndarray | None = None
    dna_allele_count: np.ndarray | None = None
    dna_allele_depth: np.ndarray | None = None
    rna_allele_count: np.ndarray | None = None
    rna_allele_depth: np.ndarray | None = None

    def canonical_bytes(self) -> bytes:
        """Byte payload of every stored array, in a fixed field order."""
        payload = []
        for name, value in self._ordered_arrays():
            array = np.ascontiguousarray(value)
            payload.append(name.encode("utf-8") + b"\0" + array.dtype.str.encode("ascii") + b"\0")
            payload.append(np.array(array.shape, dtype=np.int64).tobytes())
            payload.append(array.tobytes())
        return b"".join(payload)

    def to_json(self) -> str:
        body = {
            "generator_name": self.generator_name,
            "theta_source": self.theta_source,
            "seed": self.seed,
            "spec_version": self.spec_version,
        }
        for name, value in self._ordered_arrays():
            body[name] = np.asarray(value).tolist()
        if self.dispersion is not None:
            body["dispersion"] = self.dispersion
        return json.dumps(body, sort_keys=True)

    def _ordered_arrays(self):
        fields = (
            "states",
            "theta",
            "clone_labels",
            "state_assignments",
            "allele_count",
            "allele_depth",
            "read_depth",
            "library_size",
            "mu0",
            "block_lengths",
            "dna_labels",
            "rna_labels",
            "dna_allele_count",
            "dna_allele_depth",
            "rna_allele_count",
            "rna_allele_depth",
        )
        for name in fields:
            value = getattr(self, name)
            if value is not None:
                yield name, np.asarray(value)


def _states_array(states) -> np.ndarray:
    array = np.asarray(states, dtype=np.int64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("states must be an array of (maternal, paternal) pairs")
    return array


def _reject_zero_state(states: np.ndarray) -> None:
    if np.any((states[:, 0] == 0) & (states[:, 1] == 0)):
        raise ValueError("the V1 catalogue excludes (0, 0)")


def gen_v1(
    seed: int,
    *,
    n_segments: int = 1,
    n_dna: int = 4,
    n_rna: int = 4,
    n_clones: int = 2,
    states=((1, 1), (2, 0), (0, 2)),
    allele_depth: int = 20,
    concentration: float = V1_C,
    epsilon: float = V1_EPSILON,
    rng: np.random.Generator | None = None,
) -> Simulation:
    """Draw θ from the V1 beta prior, then independent binomials.

    The pseudocount 0.01 of the V2 prior is not used. ``(0, 0)`` is rejected.
    """
    rng = child_generator(seed, "gen_v1") if rng is None else rng
    catalogue = _states_array(states)
    _reject_zero_state(catalogue)
    n_states = catalogue.shape[0]
    theta = np.empty((n_segments, n_states), dtype=np.float64)
    for index, state in enumerate(catalogue):
        alpha, beta = beta_prior(state, concentration, epsilon)
        theta[:, index] = rng.beta(alpha, beta, size=n_segments)
    state_assignments = rng.integers(0, n_states, size=(n_segments, n_clones))
    dna_labels = rng.integers(0, n_clones, size=n_dna)
    rna_labels = rng.integers(0, n_clones, size=n_rna)
    depth = np.full((n_segments, n_dna), allele_depth, dtype=np.int64)
    rna_depth = np.full((n_segments, n_rna), allele_depth, dtype=np.int64)
    dna_theta = np.empty((n_segments, n_dna), dtype=np.float64)
    rna_theta = np.empty((n_segments, n_rna), dtype=np.float64)
    for segment in range(n_segments):
        for cell, label in enumerate(dna_labels):
            dna_theta[segment, cell] = theta[segment, state_assignments[segment, label]]
        for cell, label in enumerate(rna_labels):
            rna_theta[segment, cell] = theta[segment, state_assignments[segment, label]]
    dna_allele = rng.binomial(depth, dna_theta)
    rna_allele = rng.binomial(rna_depth, rna_theta)
    return Simulation(
        generator_name="gen_v1",
        theta_source=THETA_SOURCE["gen_v1"],
        seed=int(seed),
        spec_version=SPEC_VERSION,
        states=catalogue,
        theta=theta,
        clone_labels=rna_labels.astype(np.int64),
        state_assignments=state_assignments.astype(np.int64),
        allele_count=rna_allele.astype(np.int64),
        allele_depth=rna_depth,
        read_depth=np.zeros((n_segments, n_rna), dtype=np.int64),
        dna_labels=dna_labels.astype(np.int64),
        rna_labels=rna_labels.astype(np.int64),
        dna_allele_count=dna_allele.astype(np.int64),
        dna_allele_depth=depth,
        rna_allele_count=rna_allele.astype(np.int64),
        rna_allele_depth=rna_depth,
    )


def _draw_labels_and_states(rng, n_blocks, n_cells, n_clones, n_states):
    clone_labels = rng.integers(0, n_clones, size=n_cells)
    state_assignments = rng.integers(0, n_states, size=(n_blocks, n_clones))
    return clone_labels.astype(np.int64), state_assignments.astype(np.int64)


def _allele_counts(rng, theta_by_block_cell, allele_depth: int):
    depth = np.full(theta_by_block_cell.shape, allele_depth, dtype=np.int64)
    return rng.binomial(depth, theta_by_block_cell).astype(np.int64), depth


def _theta_for_cells(theta_block_state, state_assignments, clone_labels):
    """``theta_block_state`` is ``(T,)`` or ``(N, T)``."""
    n_blocks, n_clones = state_assignments.shape
    n_cells = clone_labels.shape[0]
    out = np.empty((n_blocks, n_cells), dtype=np.float64)
    per_block = np.asarray(theta_block_state).ndim == 2
    for block in range(n_blocks):
        for cell, label in enumerate(clone_labels):
            state = state_assignments[block, label]
            out[block, cell] = theta_block_state[block, state] if per_block else theta_block_state[state]
    return out


def _multinomial_depths(rng, state_assignments, clone_labels, rho, lengths, total_depth: int):
    n_blocks, n_cells = lengths.shape[0], clone_labels.shape[0]
    read_depth = np.empty((n_blocks, n_cells), dtype=np.int64)
    for cell, label in enumerate(clone_labels):
        probabilities = multinomial_probabilities(state_assignments[:, label], rho, lengths)
        read_depth[:, cell] = rng.multinomial(int(total_depth), probabilities)
    return read_depth


def gen_v2_fixed_theta(
    seed: int,
    *,
    n_blocks: int = 2,
    n_cells: int = 6,
    n_clones: int = 2,
    states=((2, 0), (2, 1)),
    allele_depth: int = 20,
    total_depth: int = 40,
    block_lengths=None,
    eps_rho: float = EPS_RHO,
    rng: np.random.Generator | None = None,
) -> Simulation:
    """Fixed θ at the prior mean, multinomial depth given the realized states.

    Enumeration of the fixed-θ model consumes only this generator.
    """
    rng = child_generator(seed, "gen_v2_fixed_theta") if rng is None else rng
    catalogue = _states_array(states)
    theta = fixed_theta(catalogue, V2_PSEUDOCOUNT)
    rho = amplification(catalogue, eps_rho)
    lengths = np.ones(n_blocks, dtype=np.float64) if block_lengths is None else np.asarray(block_lengths, dtype=np.float64)
    labels, assignments = _draw_labels_and_states(rng, n_blocks, n_cells, n_clones, catalogue.shape[0])
    theta_cells = _theta_for_cells(theta, assignments, labels)
    allele_count, depth = _allele_counts(rng, theta_cells, allele_depth)
    read_depth = _multinomial_depths(rng, assignments, labels, rho, lengths, total_depth)
    return Simulation(
        generator_name="gen_v2_fixed_theta",
        theta_source=THETA_SOURCE["gen_v2_fixed_theta"],
        seed=int(seed),
        spec_version=SPEC_VERSION,
        states=catalogue,
        theta=theta,
        clone_labels=labels,
        state_assignments=assignments,
        allele_count=allele_count,
        allele_depth=depth,
        read_depth=read_depth,
        block_lengths=lengths,
    )


def gen_v2_random_theta(
    seed: int,
    *,
    n_blocks: int = 2,
    n_cells: int = 6,
    n_clones: int = 2,
    states=((2, 0), (2, 1)),
    allele_depth: int = 20,
    total_depth: int = 40,
    block_lengths=None,
    eps_rho: float = EPS_RHO,
    rng: np.random.Generator | None = None,
) -> Simulation:
    """``θ_{i,t}`` drawn once per block and state, then stored.

    Feeding these counts to ``v2_hard_elbo`` with θ held fixed is a
    misspecification check. It is not the §11.2 pass.
    """
    rng = child_generator(seed, "gen_v2_random_theta") if rng is None else rng
    catalogue = _states_array(states)
    theta = np.empty((n_blocks, catalogue.shape[0]), dtype=np.float64)
    for index, state in enumerate(catalogue):
        alpha = float(state[0]) + V2_PSEUDOCOUNT
        beta = float(state[1]) + V2_PSEUDOCOUNT
        theta[:, index] = rng.beta(alpha, beta, size=n_blocks)
    rho = amplification(catalogue, eps_rho)
    lengths = np.ones(n_blocks, dtype=np.float64) if block_lengths is None else np.asarray(block_lengths, dtype=np.float64)
    labels, assignments = _draw_labels_and_states(rng, n_blocks, n_cells, n_clones, catalogue.shape[0])
    theta_cells = _theta_for_cells(theta, assignments, labels)
    allele_count, depth = _allele_counts(rng, theta_cells, allele_depth)
    read_depth = _multinomial_depths(rng, assignments, labels, rho, lengths, total_depth)
    return Simulation(
        generator_name="gen_v2_random_theta",
        theta_source=THETA_SOURCE["gen_v2_random_theta"],
        seed=int(seed),
        spec_version=SPEC_VERSION,
        states=catalogue,
        theta=theta,
        clone_labels=labels,
        state_assignments=assignments,
        allele_count=allele_count,
        allele_depth=depth,
        read_depth=read_depth,
        block_lengths=lengths,
    )


def gen_v3_fixed_theta(
    seed: int,
    *,
    n_blocks: int = 2,
    n_cells: int = 6,
    n_clones: int = 2,
    states=((2, 0), (2, 1)),
    allele_depth: int = 20,
    library_size=1.0,
    mu0=10.0,
    dispersion: float = 0.1,
    block_lengths=None,
    eps_rho: float = EPS_RHO,
    rng: np.random.Generator | None = None,
) -> Simulation:
    """Fixed θ and independent negative binomials at the ``(s, μ0, φ, ρ)`` given to the fitter."""
    rng = child_generator(seed, "gen_v3_fixed_theta") if rng is None else rng
    catalogue = _states_array(states)
    theta = fixed_theta(catalogue, V2_PSEUDOCOUNT)
    rho = amplification(catalogue, eps_rho)
    lengths = np.ones(n_blocks, dtype=np.float64) if block_lengths is None else np.asarray(block_lengths, dtype=np.float64)
    size = np.full(n_cells, float(library_size), dtype=np.float64) if np.isscalar(library_size) else np.asarray(library_size, dtype=np.float64)
    baseline = np.full(n_blocks, float(mu0), dtype=np.float64) if np.isscalar(mu0) else np.asarray(mu0, dtype=np.float64)
    labels, assignments = _draw_labels_and_states(rng, n_blocks, n_cells, n_clones, catalogue.shape[0])
    theta_cells = _theta_for_cells(theta, assignments, labels)
    allele_count, depth = _allele_counts(rng, theta_cells, allele_depth)
    mean = np.empty((n_blocks, n_cells), dtype=np.float64)
    for cell, label in enumerate(labels):
        mean[:, cell] = size[cell] * baseline * rho[assignments[:, label]]
    successes = np.full(mean.shape, 1.0 / float(dispersion), dtype=np.float64)
    probability = 1.0 / (1.0 + float(dispersion) * mean)
    read_depth = rng.negative_binomial(successes, probability).astype(np.int64)
    return Simulation(
        generator_name="gen_v3_fixed_theta",
        theta_source=THETA_SOURCE["gen_v3_fixed_theta"],
        seed=int(seed),
        spec_version=SPEC_VERSION,
        states=catalogue,
        theta=theta,
        clone_labels=labels,
        state_assignments=assignments,
        allele_count=allele_count,
        allele_depth=depth,
        read_depth=read_depth,
        library_size=size,
        mu0=baseline,
        dispersion=float(dispersion),
        block_lengths=lengths,
    )


def generate(name: str, seed: int, **kwargs) -> Simulation:
    """Dispatch on the generator name. The spawn order does not depend on ``name``."""
    functions = {
        "gen_v1": gen_v1,
        "gen_v2_fixed_theta": gen_v2_fixed_theta,
        "gen_v2_random_theta": gen_v2_random_theta,
        "gen_v3_fixed_theta": gen_v3_fixed_theta,
    }
    if name not in functions:
        raise KeyError(name)
    return functions[name](seed, **kwargs)


def symmetry_dataset(model: str, seed: int = 11):
    """Recorded dataset for the symmetry-breaking check in SPEC §11.5.

    Two clones, two blocks, six cells, states ``(2, 0)`` and ``(2, 1)``,
    allele depth 40 and at least 20 reads in every block. Clone 0 carries
    state 0 on both blocks. Clone 1 carries state 1. This is not one of the
    four generative-model streams.
    """
    if model not in ("v2", "v3"):
        raise ValueError("symmetry dataset model must be v2 or v3")
    states = np.asarray([(2, 0), (2, 1)], dtype=np.int64)
    theta = fixed_theta(states, V2_PSEUDOCOUNT)
    rho = amplification(states, EPS_RHO)
    n_blocks, n_cells, n_clones = 2, 6, 2
    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    assignments = np.array([[0, 1], [0, 1]], dtype=np.int64)
    lengths = np.ones(n_blocks, dtype=np.float64)
    rng = np.random.default_rng(int(seed) + (0 if model == "v2" else 1))
    theta_cells = _theta_for_cells(theta, assignments, labels)
    allele_count, depth = _allele_counts(rng, theta_cells, 40)
    if model == "v2":
        read_depth = None
        for _ in range(100):
            draw = _multinomial_depths(rng, assignments, labels, rho, lengths, 80)
            if int(draw.min()) >= 20:
                read_depth = draw
                break
        if read_depth is None:
            raise RuntimeError("symmetry dataset depth fell below 20")
        library_size = None
        mu0 = None
        dispersion = None
    else:
        library_size = np.ones(n_cells, dtype=np.float64)
        mu0 = np.full(n_blocks, 80.0, dtype=np.float64)
        dispersion = 0.1
        read_depth = None
        for _ in range(100):
            mean = np.empty((n_blocks, n_cells), dtype=np.float64)
            for cell, label in enumerate(labels):
                mean[:, cell] = mu0 * rho[assignments[:, label]]
            successes = np.full(mean.shape, 1.0 / dispersion)
            probability = 1.0 / (1.0 + dispersion * mean)
            draw = rng.negative_binomial(successes, probability).astype(np.int64)
            if int(draw.min()) >= 20:
                read_depth = draw
                break
        if read_depth is None:
            raise RuntimeError("symmetry dataset depth fell below 20")
    minimum_depth = int(read_depth.min())
    if minimum_depth < 20:
        raise RuntimeError("symmetry dataset depth fell below 20; change the seed")
    return {
        "model": model,
        "seed": int(seed),
        "states": states,
        "theta": theta,
        "rho": rho,
        "clone_labels": labels,
        "state_assignments": assignments,
        "allele_count": allele_count,
        "allele_depth": depth,
        "read_depth": read_depth,
        "block_lengths": lengths,
        "library_size": library_size,
        "mu0": mu0,
        "dispersion": dispersion,
        "minimum_depth": minimum_depth,
        "m": block_fractions(lengths),
    }
