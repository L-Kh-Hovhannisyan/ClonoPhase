"""The synthetic regional example uses the frozen gates and does not retune them."""

import importlib.util
from pathlib import Path

import pytest

from clonophase_revision import (
    FLOOR,
    FLOOR15,
    MAX_FRAC,
    MIN_BLOCKS,
    MIN_CELLS,
    MIN_DEPTH,
    MIN_SNPS,
    N_RESAMPLE,
    RANK_SEED,
    SEED,
    SUBSAMPLE_SEED,
)


def load_example(name: str):
    path = Path(__file__).resolve().parents[1] / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_frozen_regional_constants_are_unchanged():
    assert SEED == 15011
    assert RANK_SEED == 181226
    assert SUBSAMPLE_SEED == 71234
    assert MIN_CELLS == 8
    assert MAX_FRAC == 0.5
    assert MIN_SNPS == 8
    assert MIN_BLOCKS == 4
    assert MIN_DEPTH == 20
    assert FLOOR == 0.005
    assert FLOOR15 == 0.015
    assert N_RESAMPLE == 3000


def test_synthetic_regional_example_matches_the_frozen_rules():
    demo = load_example("synthetic_regional").demo
    result = demo()
    assert result["thresholds"]["MIN_CELLS"] == 8
    assert result["thresholds"]["FLOOR"] == 0.005
    assert result["p_early"][0] == pytest.approx(0.8)
    assert result["p_late"][0] == pytest.approx(0.5)
    assert result["n_early"] == [8, 7]
    assert result["squared_change"][0] == pytest.approx(0.09)
    assert result["dna_gate"] == [True, False]
    assert len(result["windows"]) == 1
    window = result["windows"][0]
    assert window["chr"] == 1
    assert window["start"] == 0
    assert window["end"] == 10
    assert window["n"] == 8
    assert window["blocks"] == 4
    assert window["estimate"] == pytest.approx(0.02)
    assert window["lo"] == pytest.approx(0.02)
    assert window["hi"] == pytest.approx(0.02)
    assert window["large"] is True
