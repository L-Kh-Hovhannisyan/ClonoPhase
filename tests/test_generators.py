"""SPEC §11.4. Four child streams, byte reproducibility, fixed-θ enumeration."""

import json
import subprocess
import sys

import numpy as np

from clonophase.constants import SPEC_VERSION
from clonophase.enumerate import enumerate_simulation
from clonophase.mathutil import amplification
from clonophase.simulate import (
    GENERATOR_ORDER,
    THETA_SOURCE,
    gen_v1,
    gen_v2_fixed_theta,
    gen_v2_random_theta,
    gen_v3_fixed_theta,
    symmetry_dataset,
)
from clonophase.v1 import beta_prior


def test_generator_order_and_sources_are_fixed():
    assert GENERATOR_ORDER == (
        "gen_v1",
        "gen_v2_fixed_theta",
        "gen_v2_random_theta",
        "gen_v3_fixed_theta",
    )
    assert list(THETA_SOURCE) == list(GENERATOR_ORDER)


def test_spawn_index_zero_is_gen_v1():
    seed = 5
    simulation = gen_v1(
        seed, n_segments=1, n_dna=1, n_rna=1, n_clones=1, states=((1, 1),), allele_depth=1
    )
    child = np.random.SeedSequence(seed).spawn(4)[0]
    alpha, beta = beta_prior((1, 1))
    expected = np.random.default_rng(child).beta(alpha, beta, size=1)
    assert simulation.generator_name == "gen_v1"
    assert simulation.theta_source == "v1_beta_prior"
    assert np.allclose(simulation.theta[:, 0], expected)


def test_spawn_index_one_draws_v2_labels():
    seed = 5
    simulation = gen_v2_fixed_theta(seed)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(4)[1])
    labels = rng.integers(0, 2, size=6)
    assignments = rng.integers(0, 2, size=(2, 2))
    assert np.array_equal(simulation.clone_labels, labels)
    assert np.array_equal(simulation.state_assignments, assignments)
    assert simulation.theta_source == "fixed_prior_mean"


def test_same_seed_is_byte_stable_and_a_second_process_matches():
    local = {
        "gen_v1": gen_v1(19).canonical_bytes().hex(),
        "gen_v2_fixed_theta": gen_v2_fixed_theta(19).canonical_bytes().hex(),
        "gen_v2_random_theta": gen_v2_random_theta(19).canonical_bytes().hex(),
        "gen_v3_fixed_theta": gen_v3_fixed_theta(19).canonical_bytes().hex(),
    }
    assert gen_v2_fixed_theta(19).canonical_bytes().hex() == local["gen_v2_fixed_theta"]
    script = (
        "from clonophase.simulate import gen_v1, gen_v2_fixed_theta, "
        "gen_v2_random_theta, gen_v3_fixed_theta\n"
        "print(gen_v1(19).canonical_bytes().hex())\n"
        "print(gen_v2_fixed_theta(19).canonical_bytes().hex())\n"
        "print(gen_v2_random_theta(19).canonical_bytes().hex())\n"
        "print(gen_v3_fixed_theta(19).canonical_bytes().hex())\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], check=True, capture_output=True, text=True
    )
    remote = completed.stdout.strip().splitlines()
    assert remote == [
        local["gen_v1"],
        local["gen_v2_fixed_theta"],
        local["gen_v2_random_theta"],
        local["gen_v3_fixed_theta"],
    ]


def test_one_generator_does_not_move_the_others():
    before = {
        name: function(8).canonical_bytes()
        for name, function in (
            ("gen_v1", gen_v1),
            ("gen_v2_fixed_theta", gen_v2_fixed_theta),
            ("gen_v2_random_theta", gen_v2_random_theta),
            ("gen_v3_fixed_theta", gen_v3_fixed_theta),
        )
    }
    gen_v1(8, n_segments=4, n_dna=12, n_rna=9, allele_depth=3)
    gen_v2_random_theta(8, n_blocks=3, n_cells=9, allele_depth=7, total_depth=30)
    gen_v3_fixed_theta(8, n_blocks=4, n_cells=3, mu0=3.0, dispersion=0.2)
    after = gen_v2_fixed_theta(8).canonical_bytes()
    assert after == before["gen_v2_fixed_theta"]
    assert gen_v1(8).canonical_bytes() == before["gen_v1"]
    assert gen_v3_fixed_theta(8).canonical_bytes() == before["gen_v3_fixed_theta"]


def test_call_order_does_not_change_bytes():
    alone = gen_v1(9).canonical_bytes()
    gen_v3_fixed_theta(9)
    gen_v2_random_theta(9)
    assert gen_v1(9).canonical_bytes() == alone


def test_json_records_identity_without_a_timestamp():
    payload = json.loads(gen_v3_fixed_theta(2, mu0=10.0, dispersion=0.1).to_json())
    assert payload["generator_name"] == "gen_v3_fixed_theta"
    assert payload["theta_source"] == "fixed_prior_mean"
    assert payload["seed"] == 2
    assert payload["spec_version"] == SPEC_VERSION
    assert payload["dispersion"] == 0.1
    assert "timestamp" not in payload
    assert "time" not in payload


def test_random_theta_is_per_block_and_not_enumerated():
    simulation = gen_v2_random_theta(3, n_blocks=2, n_cells=4, n_clones=2)
    assert simulation.theta.shape == (2, 2)
    assert simulation.theta_source == "beta_per_block_and_state"
    try:
        enumerate_simulation(simulation)
    except ValueError as error:
        assert "gen_v2_random_theta" in str(error)
    else:
        raise AssertionError("fixed-theta enumeration accepted gen_v2_random_theta")


def test_fixed_theta_enumeration_accepts_only_its_generator():
    exact = enumerate_simulation(gen_v2_fixed_theta(1, n_clones=1, n_cells=4))
    assert exact.model == "v2_hard"
    assert abs(float(np.sum(exact.posterior)) - 1.0) < 1e-10
    try:
        enumerate_simulation(gen_v1(1))
    except ValueError as error:
        assert "gen_v1" in str(error)
    else:
        raise AssertionError("gen_v1 was enumerated as a fixed-theta model")


def test_v3_negative_binomial_draw_is_a_nonnegative_integer():
    simulation = gen_v3_fixed_theta(0, n_blocks=2, n_cells=6, mu0=10.0, dispersion=0.1)
    assert simulation.read_depth.dtype == np.int64
    assert int(simulation.read_depth.min()) >= 0
    assert np.isfinite(simulation.read_depth).all()


def test_proposition_c_mean_identity_on_the_v3_formula():
    states = np.asarray([(2, 0), (2, 1)], dtype=np.int64)
    rho = amplification(states, 1e-3)
    mu0 = np.asarray([10.0, 12.0])
    library = 1.7
    mean = library * mu0[:, None] * rho[None, :]
    doubled = (2.0 * library) * mu0[:, None] * (rho[None, :] / 2.0)
    assert np.allclose(mean, doubled, atol=1e-12)


def test_symmetry_dataset_is_not_on_the_four_streams_and_meets_the_depth_floor():
    before = gen_v2_fixed_theta(11).canonical_bytes()
    data = symmetry_dataset("v2", seed=11)
    assert gen_v2_fixed_theta(11).canonical_bytes() == before
    assert data["minimum_depth"] >= 20
    assert int(symmetry_dataset("v3", seed=11)["minimum_depth"]) >= 20
    assert not np.array_equal(data["state_assignments"][:, 0], data["state_assignments"][:, 1])
