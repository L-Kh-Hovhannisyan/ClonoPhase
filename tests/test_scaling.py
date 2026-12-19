"""SPEC §10.3. Fresh-process resident set and one sweep per grid point."""

from clonophase.scaling import run_isolated, scaling_curve_isolated


def test_scaling_curve_stays_inside_the_memory_cap():
    rows = scaling_curve_isolated()
    assert len(rows) == 9
    assert {row["n_blocks"] for row in rows} <= {20, 100, 500}
    for row in rows:
        assert row["label"] == "measured"
        assert row["hwm_mib"] < 2048.0
        assert row["delta_hwm_mib"] < 64.0
        assert row["seconds"] > 0.0
    standard = run_isolated("v3", 200, 200, seed=0)
    assert standard["hwm_mib"] < 2048.0
    assert standard["delta_hwm_mib"] < 64.0
    plugin = run_isolated("v2_plugin", 200, 200, seed=0)
    assert plugin["model"] == "v2_plugin"
    assert plugin["hwm_mib"] < 2048.0
    assert plugin["delta_hwm_mib"] < 64.0
    by_work = {row["work"]: row for row in rows}
    ratio = (
        by_work[200 * 500]["seconds_per_million_cell_blocks"]
        / by_work[100 * 100]["seconds_per_million_cell_blocks"]
    )
    assert ratio < 50.0
