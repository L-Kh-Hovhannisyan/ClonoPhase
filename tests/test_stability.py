"""SPEC §7 and §8. Numerical rules, and the switch-latent guard."""

from pathlib import Path

import numpy as np
import pytest
from scipy.special import gammaln

from clonophase.mathutil import clip_user_theta, log_binom_pmf, log_nb_pmf
from clonophase.v2 import plugin_objective


def test_gammaln_binomial_depth_zero_and_negative_binomial_zero():
    large = log_binom_pmf(5000, 10000, 0.5)
    assert np.isfinite(large)
    direct = (
        gammaln(10001.0) - gammaln(5001.0) - gammaln(5001.0) + 10000.0 * np.log(0.5)
    )
    assert abs(float(large) - float(direct)) < 1e-8
    assert float(log_binom_pmf(0, 0, 0.3)) == 0.0
    assert np.isfinite(log_nb_pmf(0, 10.0, 0.1))
    assert log_binom_pmf(5, 10, 0.5).dtype == np.float64


def test_library_beta_accepts_a_shape_below_one():
    draw = np.random.default_rng(0).beta(0.5, 0.4, size=6)
    assert draw.shape == (6,)
    assert np.all((draw > 0.0) & (draw < 1.0))


def test_user_theta_clip_is_recorded():
    clipped, record = clip_user_theta([0.0, 0.2, 1.0])
    assert record["clipped"] is True
    assert record["n_clipped"] == 2
    assert clipped[0] == record["limit"]
    assert clipped[2] == 1.0 - record["limit"]
    untouched, clean = clip_user_theta([0.2, 0.8])
    assert clean["clipped"] is False
    assert np.allclose(untouched, [0.2, 0.8])


def test_structural_zero_stops_the_plugin():
    states_theta = np.array([0.5, 0.9])
    rho = np.array([0.0, 1.0])
    fractions = np.array([0.5, 0.5])
    pi = np.array([[0.7, 0.3], [0.4, 0.6]])
    u_probabilities = np.zeros((2, 2, 2))
    u_probabilities[0, :, 0] = 1.0
    u_probabilities[1, :, 1] = 1.0
    allele = np.full((2, 2), 4.0)
    depth = np.full((2, 2), 8.0)
    reads = np.array([[5.0, 5.0], [3.0, 3.0]])
    with pytest.raises(RuntimeError, match="structural zero"):
        plugin_objective(pi, u_probabilities, allele, depth, reads, states_theta, rho, fractions)


def test_source_does_not_call_ramanujan_or_math_comb():
    root = Path(__file__).resolve().parents[1] / "src" / "clonophase"
    text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
    assert "ramanujan(" not in text.lower()
    assert "def ramanujan" not in text.lower()
    assert "math.comb" not in text
    assert "float32" not in text
    assert "astype(np.float32)" not in text


def test_switch_latent_guard_matches_the_printed_table_and_is_not_a_model():
    """SPEC §7. This does not add q(s) to V1, V2, or V3."""
    probability_loh = 0.5 * (0.95 ** 20 + 0.05 ** 20)
    probability_balanced = 2.0 ** -20
    assert abs(probability_loh - 0.17924) < 5e-6
    assert abs(probability_balanced - 9.537e-7) < 1e-9
    bayes = probability_loh / probability_balanced
    assert abs(bayes - 1.879e5) / 1.879e5 < 1e-3

    def log_bin(successes, trials, probability):
        return float(
            gammaln(trials + 1) - gammaln(successes + 1) - gammaln(trials - successes + 1)
            + (0.0 if successes == 0 else successes * np.log(probability))
            + (0.0 if trials == successes else (trials - successes) * np.log(1.0 - probability))
        )

    mean_field = 0.5 * log_bin(0, 20, 0.05) + 0.5 * log_bin(0, 20, 0.95)
    balanced = log_bin(0, 20, 0.5)
    assert abs(mean_field - (-30.470)) < 1e-3
    assert abs(balanced - (-13.863)) < 1e-3
    assert abs(np.log(probability_loh) - (-1.719)) < 1e-3
