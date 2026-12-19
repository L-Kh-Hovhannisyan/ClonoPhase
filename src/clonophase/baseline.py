"""Independent BAF and depth categoricals. SPEC Stage 1.7.

The product is a software baseline implemented in ClonoPhase. It is not the
2024 XClone program. With a uniform prior and a likelihood that already
factors across blocks, the product matches the exact one-clone posterior up
to that shared prior. It does not match the hard multinomial posterior when
the normalizer couples blocks.
"""

from __future__ import annotations

import numpy as np

from clonophase.mathutil import as_f64, log_binom_pmf, log_nb_pmf, logsumexp


def independent_product(
    allele, depth, reads, theta, rho, *, library_size=1.0, mu0=10.0, dispersion=0.1,
    depth_model: str = "nb",
) -> np.ndarray:
    """Per-block product of a BAF categorical and a depth categorical.

    Returns ``q`` of shape ``(N, T)`` for a one-clone comparison. ``depth_model``
    is ``nb`` or ``independent_log_rho``. The second drops the multinomial
    normalizer and scores each block by ``R_ij log rho_t``.
    """
    allele = as_f64(allele)
    depth = as_f64(depth)
    reads = as_f64(reads)
    theta = as_f64(theta)
    rho = as_f64(rho)
    n_blocks, n_cells = allele.shape
    n_states = theta.shape[0]
    log_prior = -np.log(n_states)
    posterior = np.empty((n_blocks, n_states), dtype=np.float64)
    size = np.full(n_cells, float(library_size)) if np.isscalar(library_size) else as_f64(library_size)
    baseline = np.full(n_blocks, float(mu0)) if np.isscalar(mu0) else as_f64(mu0)
    for block in range(n_blocks):
        baf = log_prior + np.sum(
            log_binom_pmf(allele[block, :, None], depth[block, :, None], theta[None, :]),
            axis=0,
        )
        if depth_model == "nb":
            mean = size[:, None] * baseline[block] * rho[None, :]
            depth_score = log_prior + np.sum(log_nb_pmf(reads[block, :, None], mean, dispersion), axis=0)
        elif depth_model == "independent_log_rho":
            depth_score = log_prior + np.sum(reads[block, :, None] * np.log(rho[None, :]), axis=0)
        else:
            raise ValueError("depth_model must be 'nb' or 'independent_log_rho'")
        baf_posterior = np.exp(baf - logsumexp(baf))
        depth_posterior = np.exp(depth_score - logsumexp(depth_score))
        product = baf_posterior * depth_posterior
        posterior[block] = product / np.sum(product)
    return posterior
