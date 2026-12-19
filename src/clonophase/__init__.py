"""Quantitative analysis of genomic dosage, allelic imbalance, and transcriptional divergence.

The mathematical contract is ``SPEC.md``. This package does not claim a new
method, and it does not wrap the 2024 XClone program. The same distribution
installs ``clonophase_revision``, the regional DNA–RNA estimator. Its internal
label remains ``clonophase_revision.__version__``.
"""

from clonophase._version import __version__
from clonophase.constants import SPEC_VERSION

__all__ = ["SPEC_VERSION", "__version__"]
