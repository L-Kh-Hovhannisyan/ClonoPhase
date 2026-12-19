"""SPEC §11.5 and §11.6. Permutations, co-clustering, and the uniform diagnostic."""

import numpy as np

from clonophase.metrics import (
    co_clustering,
    co_clustering_from_configs,
    column_gap,
    mean_absolute_pair_deviation,
    mean_uniform_tv,
    q_configuration_probabilities,
)


def test_co_clustering_is_invariant_to_a_column_permutation():
    probabilities = np.array(
        [[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.15, 0.85]], dtype=np.float64
    )
    swapped = probabilities[:, ::-1]
    assert np.allclose(co_clustering(probabilities), co_clustering(swapped))


def test_exact_co_clustering_depends_on_equality_not_on_label_names():
    labels = np.array([[0, 0, 1], [1, 0, 0], [1, 1, 0]])
    posterior = np.array([0.2, 0.5, 0.3])
    flipped = 1 - labels
    assert np.allclose(
        co_clustering_from_configs(posterior, labels),
        co_clustering_from_configs(posterior, flipped),
    )


def test_k1_co_clustering_is_identically_one():
    probabilities = np.ones((6, 1))
    matrix = co_clustering(probabilities)
    assert np.allclose(matrix, 1.0)
    assert mean_absolute_pair_deviation(matrix, np.ones_like(matrix)) == 0.0


def test_uniform_diagnostic_and_column_gap():
    uniform = np.full((5, 2), 0.5)
    assert mean_uniform_tv(uniform) == 0.0
    assert column_gap(uniform) == 0.0
    peaked = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert abs(mean_uniform_tv(peaked) - 0.5) < 1e-12
    assert column_gap(peaked) == 1.0
    cube = np.zeros((3, 2, 2))
    cube[:, 0, :] = 0.2
    cube[:, 1, :] = 0.2
    assert column_gap(cube) == 0.0


def test_factorized_q_sums_to_one_without_renormalization():
    clone = np.array([[0.7, 0.3], [0.2, 0.8]])
    state = np.array([[[0.4, 0.6], [0.9, 0.1]], [[0.2, 0.8], [0.5, 0.5]]])
    clones = []
    states = []
    for z0 in (0, 1):
        for z1 in (0, 1):
            for y in np.ndindex(2, 2, 2, 2):
                clones.append((z0, z1))
                states.append(np.asarray(y, dtype=np.int64).reshape(2, 2))
    q_probabilities = q_configuration_probabilities(
        clone, state, np.asarray(clones), np.stack(states)
    )
    assert abs(float(np.sum(q_probabilities)) - 1.0) < 1e-10
