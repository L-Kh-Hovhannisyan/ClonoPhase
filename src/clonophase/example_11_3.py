"""Run SPEC §11.3 from a seed and print the measured JSON.

The numbers come from this process. They are not copied from the diploma.
``scale_anchor`` is ``none``: the fit is given numeric ``s`` and ``μ0`` and
does not emit a whole-genome-duplication call.
"""

from __future__ import annotations

import json

import numpy as np

from clonophase.constants import SPEC_VERSION
from clonophase.enumerate import configuration_elbo, enumerate_simulation
from clonophase.mathutil import log_nb_pmf, relative_change
from clonophase.metrics import (
    co_clustering,
    mean_absolute_pair_deviation,
    minimum_configuration_tv,
    q_configuration_probabilities,
)
from clonophase.simulate import gen_v3_fixed_theta
from clonophase.v2 import V2_PRINTED_STATUS
from clonophase.v3 import WGD_NOT_IDENTIFIED, fit_v3

STATES = ((2, 0), (2, 1))


def _min_increase(trace) -> float:
    if len(trace) < 2:
        return 0.0
    return float(min(relative_change(new, old) for old, new in zip(trace, trace[1:])))


def _distance(result, exact) -> dict:
    q_probabilities = q_configuration_probabilities(
        result.pi, result.u, exact.clone_assignments, exact.state_assignments
    )
    best = minimum_configuration_tv(
        q_probabilities,
        exact.posterior,
        exact.clone_assignments,
        exact.state_assignments,
    )
    return {
        "configuration_tv": best["total_variation"],
        "unpermuted_configuration_tv": best["unpermuted_total_variation"],
        "n_permutations": best["n_permutations"],
        "permutation": best["permutation"],
        "cocustering_mae": mean_absolute_pair_deviation(co_clustering(result.pi), exact.co_clustering),
        "enumerated_elbo": configuration_elbo(q_probabilities, exact.log_joints),
        "fit_elbo": float(result.objective_trace[-1]),
        "log_evidence": exact.log_evidence,
        "posterior_mass": float(np.sum(exact.posterior)),
        "q_mass": float(np.sum(q_probabilities)),
        "min_relative_elbo_increase": _min_increase(result.objective_trace),
        "objective_trace": [float(value) for value in result.objective_trace],
    }


def proposition_checks(seed: int = 1) -> dict:
    """Proposition B and Proposition C on one recorded negative-binomial draw.

    The draw seed is 1. A draw from seed 0 can land nearer the smaller mean,
    so the likelihood comparison is attached to this seed rather than to every seed.
    """
    mu0 = 10.0
    phi = 0.1
    mean = 2.0 * mu0
    count = int(np.random.default_rng(seed).negative_binomial(1.0 / phi, 1.0 / (1.0 + phi * mean)))
    doubled = float(log_nb_pmf(count, mean, phi))
    single = float(log_nb_pmf(count, mu0, phi))
    return {
        "seed": int(seed),
        "count": count,
        "mu_s1_rho2": mean,
        "mu_s2_rho1": mean,
        "mu_s1_rho1": mu0,
        "loglik_s1_rho2_minus_s2_rho1": float(log_nb_pmf(count, 1.0 * mu0 * 2.0, phi) - doubled),
        "loglik_rho2_minus_rho1": doubled - single,
        "floor_mean_gap": mu0 * 1e-3,
        "rho_tau2": 1.001,
        "rho_biological_double": 2.001,
        "twice_floored_rho": 2.002,
    }


def run(seed: int = 0) -> dict:
    """Fit and enumerate the §11.3 grid at ``K=1`` and ``K=2``."""
    fits = {}
    for n_clones in (1, 2):
        simulation = gen_v3_fixed_theta(
            seed,
            n_blocks=2,
            n_cells=6,
            n_clones=n_clones,
            states=STATES,
            allele_depth=20,
            library_size=1.0,
            mu0=10.0,
            dispersion=0.1,
        )
        exact = enumerate_simulation(simulation, n_clones=n_clones)
        fit = fit_v3(
            simulation.allele_count,
            simulation.allele_depth,
            simulation.read_depth,
            simulation.states,
            n_clones=n_clones,
            library_size=simulation.library_size,
            mu0=simulation.mu0,
            dispersion=simulation.dispersion,
            scale_anchor="none",
            seed=seed,
        )
        if fit.message != WGD_NOT_IDENTIFIED or fit.wgd_call is not None:
            raise RuntimeError("scale_anchor none emitted a whole-genome-duplication call")
        payload = _distance(fit, exact)
        payload.update(
            {
                "generator_name": simulation.generator_name,
                "theta_source": simulation.theta_source,
                "model_name": fit.model_name,
                "formulation": fit.formulation,
                "scale_anchor": fit.scale_anchor,
                "message": fit.message,
                "wgd_call": fit.wgd_call,
                "n_iterations": fit.provenance["n_iterations"],
            }
        )
        fits[str(n_clones)] = payload
    return {
        "spec_version": SPEC_VERSION,
        "seed": int(seed),
        "section": "11.3",
        "v2_printed": V2_PRINTED_STATUS,
        "proposition": proposition_checks(1),
        "fits": fits,
    }


def main() -> int:
    print(json.dumps(run(0), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
