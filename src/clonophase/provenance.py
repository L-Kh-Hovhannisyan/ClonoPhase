"""Provenance records required by SPEC.md §12 and Stage 1.2.

A record stores the spec version and the seed. It does not store a timestamp,
so two runs with the same seed have the same provenance payload.
"""

from __future__ import annotations

from clonophase._version import __version__
from clonophase.constants import SPEC_VERSION


def provenance(seed: int, model_name: str, **fields) -> dict:
    """Return a JSON-ready provenance dictionary.

    Extension. ``model_name`` is one of the names in SPEC §12.
    """
    record = {
        "spec_version": SPEC_VERSION,
        "package_version": __version__,
        "model_name": model_name,
        "seed": int(seed),
    }
    record.update(fields)
    return record
