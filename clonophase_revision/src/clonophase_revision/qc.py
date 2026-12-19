"""Input checks that do not alter values they accept."""

from __future__ import annotations

import numpy as np

from . import GRCH37_LENGTH


def library_of(cell) -> str:
    text = str(cell).replace('"', "")
    head = text.split("-", 1)[0]
    if "_" in head:
        return head.split("_", 1)[0]
    return head


def parse_snp_id(sid):
    text = str(sid).replace('"', "")
    if "_" not in text:
        return None, None
    chrom, pos = text.split("_", 1)
    chrom = chrom.replace("chr", "")
    try:
        pos_i = int(float(pos))
    except ValueError:
        return chrom, None
    return chrom, pos_i


def coordinate_mask(chrom, pos):
    """Autosomal GRCh37 bounds. Rejected positions are False and must be logged."""
    chrom = np.asarray(chrom)
    pos = np.asarray(pos)
    ok = np.zeros(len(pos), dtype=bool)
    for chromosome, length in GRCH37_LENGTH.items():
        match = chrom == chromosome
        ok[match] = (pos[match] >= 1) & (pos[match] <= length)
    return ok


def ref_exceeds_depth(ref, depth) -> int:
    """Count stored SNP-cell entries with REF > depth. Nothing is clipped."""
    from scipy import sparse
    if sparse.issparse(ref) or sparse.issparse(depth):
        diff = (ref - depth).tocoo()
        return int((diff.data > 0).sum())
    ref = np.asarray(ref)
    depth = np.asarray(depth)
    return int(((ref > depth) & np.isfinite(ref) & np.isfinite(depth)).sum())
