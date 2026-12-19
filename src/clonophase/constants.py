"""Numerical defaults from SPEC.md §13.

Each value is labeled the way the specification labels it. Historical values
are those printed in the diploma. Extension values are the approved defaults.
"""

# Corrected specification implemented by this package.
SPEC_VERSION = "0.1.2"

# Historical: V2 beta pseudocount in (4.11).
V2_PSEUDOCOUNT = 0.01

# Extension defaults. The diploma allows any C > 1 and any positive epsilon.
V1_C = 2.0
V1_EPSILON = 0.01

# Historical option only. The reference phasing update does not clip.
PHASING_CLIP_C = 100.0

# Extension. Bounds for the diploma's random phasing start. Algorithm 1
# says the start is random and does not print a distribution.
PHASING_RANDOM_LOW = 0.05
PHASING_RANDOM_HIGH = 0.95

# If a random draw lands this close to 1/2 in every coordinate, the first
# switch probability is moved off the stationary point.
PHASING_SYMMETRY_GUARD = 1e-8

# Extension. Relative tolerance for EM and for ELBO coordinate ascent.
RELATIVE_TOLERANCE = 1e-6

# A stored step that decreases the declared objective by more than this
# relative amount is a bug (SPEC §3.2, §5.5).
DECREASE_BUG_TOLERANCE = 1e-8

# Extension. Additive floor on amplification.
EPS_RHO = 1e-3

# Extension. Verification length of ``v1_gibbs``. The historical figure is 10**4.
V1_GIBBS_SWEEPS = 2000
V1_BURNIN_FRACTION = 0.20

# Extension. Reference initialization scale of the normal logits.
INIT_LOGIT_SCALE = 1.0

# Extension. Cell chunk for log-likelihood reductions (SPEC §10.2).
CELL_CHUNK = 32

# Float width required on the reference path.
FLOAT_WIDTH = 64

# User-supplied allele frequencies outside this interval are clipped and recorded.
THETA_CLIP = 1e-12
