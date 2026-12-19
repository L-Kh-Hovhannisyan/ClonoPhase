"""Revision runner for the ClonoPhase regional DNA–RNA calculations.

Thresholds are the pre-specified values from the current manuscript.
They are not chosen from the results of this revision.
"""

__version__ = "0.2.0"

SEED = 15011
RANK_SEED = 181226
SUBSAMPLE_SEED = 71234
MIN_CELLS = 8
MAX_FRAC = 0.5
MIN_SNPS = 8
MIN_BLOCKS = 4
MIN_DEPTH = 20
FLOOR = 0.005
FLOOR15 = 0.015
N_RESAMPLE = 3000
SKIP = {"", "Un", "UN", "NA", "None", "nan"}

# GRCh37 / hg19 autosome lengths, used only as a coordinate bound.
GRCH37_LENGTH = {
    1: 249250621, 2: 243199373, 3: 198022430, 4: 191154276,
    5: 180915260, 6: 171115067, 7: 159138663, 8: 146364022,
    9: 141213431, 10: 135534747, 11: 135006516, 12: 133851895,
    13: 115169878, 14: 107349540, 15: 102531392, 16: 90354753,
    17: 81195210, 18: 78077248, 19: 59128983, 20: 63025520,
    21: 48129895, 22: 51304566,
}
