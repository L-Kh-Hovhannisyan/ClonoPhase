"""Stage 1.7 baseline. A software product of independent categoricals, not 2024 XClone."""

import numpy as np

from clonophase.baseline import independent_product
from clonophase.enumerate import enumerate_simulation
from clonophase.metrics import total_variation
from clonophase.simulate import gen_v2_fixed_theta, gen_v3_fixed_theta


def _block_marginal(exact) -> np.ndarray:
    assigned = exact.state_assignments[:, :, 0]
    n_states = int(assigned.max()) + 1
    marginal = np.zeros((assigned.shape[1], n_states))
    for block in range(assigned.shape[1]):
        for state in range(n_states):
            marginal[block, state] = float(np.sum(exact.posterior[assigned[:, block] == state]))
    return marginal


def test_independent_product_on_v3_and_v2():
    from clonophase.mathutil import amplification

    simulation = gen_v3_fixed_theta(
        0, n_blocks=2, n_cells=6, n_clones=1, states=((2, 0), (2, 1)),
        allele_depth=20, mu0=10.0, dispersion=0.1, library_size=1.0,
    )
    exact = enumerate_simulation(simulation)
    rho = amplification(simulation.states, 1e-3)
    product = independent_product(
        simulation.allele_count, simulation.allele_depth, simulation.read_depth,
        simulation.theta, rho, library_size=1.0, mu0=simulation.mu0,
        dispersion=simulation.dispersion, depth_model="nb",
    )
    marginal = _block_marginal(exact)
    v3_tv = float(np.mean([total_variation(product[block], marginal[block]) for block in range(2)]))
    assert v3_tv < 1e-6

    coupled = gen_v2_fixed_theta(
        1, n_blocks=2, n_cells=6, n_clones=1, states=((2, 0), (2, 1)),
        allele_depth=20, total_depth=80,
    )
    coupled_exact = enumerate_simulation(coupled)
    coupled_rho = amplification(coupled.states, 1e-3)
    independent = independent_product(
        coupled.allele_count, coupled.allele_depth, coupled.read_depth,
        coupled.theta, coupled_rho, depth_model="independent_log_rho",
    )
    coupled_marginal = _block_marginal(coupled_exact)
    v2_tv = float(np.mean([
        total_variation(independent[block], coupled_marginal[block]) for block in range(2)
    ]))
    assert v2_tv > 1e-4
    assert v2_tv > v3_tv
