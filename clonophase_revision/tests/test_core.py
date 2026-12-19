import numpy as np
import pandas as pd
import pytest

from clonophase_revision.aggregate import jackknife, window_table
from clonophase_revision.allele import allele_fraction, squared_change
from clonophase_revision.clones import load_clone_table
from clonophase_revision.intervals import brute_cover, legacy_double_flag, legacy_index, unique_bins
from clonophase_revision.qc import library_of, ref_exceeds_depth


def test_unique_bins_matches_brute_force():
    rng = np.random.default_rng(42)
    for _ in range(100):
        starts = np.sort(rng.integers(0, 100, 30))
        ends = starts + rng.integers(0, 20, len(starts))
        positions = np.arange(125)
        idx, count = unique_bins(starts, ends, positions)
        expected_idx, expected_count = brute_cover(starts, ends, positions)
        assert np.array_equal(count, expected_count)
        assert np.array_equal(idx, expected_idx)


def test_nested_shared_and_empty_intervals():
    idx, count = unique_bins([0, 10], [100, 20], [5, 15, 50])
    assert list(count) == [1, 2, 1]
    assert list(idx) == [0, -1, 0]
    legacy = legacy_index([0, 10], [100, 20], [5, 15, 50])
    # The rightmost start does not cover position 50, so the original rule drops it.
    assert list(legacy) == [0, 1, -1]
    shared, shared_count = unique_bins([0, 10], [10, 20], [10])
    assert list(shared_count) == [2]
    assert list(shared) == [-1]
    empty_idx, empty_count = unique_bins([], [], [1, 2])
    assert list(empty_idx) == [-1, -1]
    assert list(empty_count) == [0, 0]
    with pytest.raises(ValueError):
        unique_bins([5, 1], [6, 2], [3])


def test_duplicate_intervals_are_rejected_by_the_corrected_rule():
    idx, count = unique_bins([0, 0], [10, 10], [4])
    assert count[0] == 2 and idx[0] == -1
    assert legacy_index([0, 0], [10, 10], [4])[0] == 1


def test_original_overlap_counter_is_structurally_zero():
    rng = np.random.default_rng(7)
    for _ in range(50):
        starts = np.sort(rng.integers(0, 200, 40))
        ends = starts + rng.integers(0, 30, len(starts))
        positions = rng.integers(0, 230, 80)
        assert not legacy_double_flag(starts, ends, positions).any()


def test_extreme_baf_depth_and_orientation():
    baf = np.array([[0.0, 0.5, 1.0], [0.25, 0.75, 0.5]])
    cn = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    kept, n_kept, _, _ = allele_fraction(baf, cn, drop01=False)
    dropped, n_drop, _, _ = allele_fraction(baf, cn, drop01=True)
    assert n_kept[0] == 3 and n_drop[0] == 1
    assert np.isnan(dropped[0]) or dropped[0] == pytest.approx(0.5)
    assert n_drop[1] == 3
    flipped = squared_change(kept, kept[::-1])
    flipped_baf, _, _, _ = allele_fraction(1 - baf, cn, drop01=False)
    assert squared_change(flipped_baf, flipped_baf[::-1]) == pytest.approx(flipped)
    heavy = np.array([[100.0, 1.0, 1.0]])
    _, _, share, _ = allele_fraction(np.array([[0.2, 0.2, 0.2]]), heavy, drop01=False)
    assert share[0] > 0.5
    missing, n_missing, _, _ = allele_fraction(np.array([[0.0, 1.0]]), np.array([[1.0, 1.0]]), True)
    assert n_missing[0] == 0 and np.isnan(missing[0])


def test_empty_window_and_jackknife_direction():
    frame = pd.DataFrame({
        "chr": [1] * 7,
        "window": [0] * 7,
        "block": [0, 0, 1, 1, 2, 2, 3],
        "w": [1] * 7,
        "delta": [0.01] * 7,
    })
    assert window_table(frame).empty
    frame = pd.concat([frame, frame.iloc[[0]].assign(block=4)], ignore_index=True)
    # still 8 rows but only if blocks and snps pass; add distinct rows
    extra = pd.DataFrame({
        "chr": [1], "window": [0], "block": [4], "w": [1.0], "delta": [0.02],
    })
    table = window_table(pd.concat([frame.iloc[:7], extra], ignore_index=True))
    assert len(table) == 1
    assert table.iloc[0]["estimate"] > 0
    low = jackknife([-0.2, -0.2, -0.2, -0.2], [1, 1, 1, 1], [1, 2, 3, 4])
    assert low["lo"] < 0 < low["hi"] or low["hi"] < 0


def test_library_parsing_and_ref_depth():
    assert library_of("SA604X6XB01979-A95722A-R04-C46") == "SA604X6XB01979"
    assert library_of("SA604X6XB01979_AAACCTGCAAGCTGTT-1") == "SA604X6XB01979"
    assert ref_exceeds_depth(np.array([3, 1]), np.array([2, 1])) == 1


def test_clone_columns_are_not_silently_chosen(tmp_path):
    path = tmp_path / "clones.csv"
    path.write_text("cell_id,clone_label,clone_id\nC1,A,None\nC2,B,None\n")
    info, mapping = load_clone_table(path)
    assert info["status"] == "ambiguous"
    assert mapping == {}
