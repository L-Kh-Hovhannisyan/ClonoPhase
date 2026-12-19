"""The §11.3 example prints values computed by the process."""

import json
import subprocess
import sys

from clonophase.example_11_3 import run
from clonophase.v3 import WGD_NOT_IDENTIFIED


def test_example_is_deterministic_and_meets_the_k1_bound():
    first = run(0)
    second = run(0)
    assert first == second
    assert first["spec_version"] == "0.1.2"
    assert first["fits"]["1"]["configuration_tv"] < 1e-6
    assert first["fits"]["1"]["cocustering_mae"] < 1e-8
    assert first["fits"]["1"]["message"] == WGD_NOT_IDENTIFIED
    assert first["fits"]["1"]["wgd_call"] is None
    assert first["fits"]["2"]["n_permutations"] == 2
    assert 0.0 <= first["fits"]["2"]["configuration_tv"] <= 1.0
    assert abs(first["proposition"]["loglik_s1_rho2_minus_s2_rho1"]) < 1e-10
    assert first["proposition"]["loglik_rho2_minus_rho1"] > 0.0
    completed = subprocess.run(
        [sys.executable, "-m", "clonophase.example_11_3"],
        check=True,
        capture_output=True,
        text=True,
    )
    printed = json.loads(completed.stdout)
    assert printed["fits"]["1"]["configuration_tv"] == first["fits"]["1"]["configuration_tv"]
    assert printed["fits"]["1"]["message"] == WGD_NOT_IDENTIFIED
