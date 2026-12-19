"""Release checks that do not read patient data."""

from pathlib import Path

import clonophase
import clonophase_revision


def test_distribution_and_runner_versions_stay_distinct():
    assert clonophase.__version__ == "0.1.0.dev2"
    assert clonophase.SPEC_VERSION == "0.1.2"
    assert clonophase_revision.__version__ == "0.2.0"


def test_installable_sources_have_no_machine_paths():
    root = Path(__file__).resolve().parents[1]
    roots = (root / "src", root / "clonophase_revision" / "src", root / "examples", root / "tests")
    offenders = []
    for base in roots:
        for path in base.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            needles = ("/" + "home/", "/" + "Users/")
            if any(needle in text for needle in needles):
                offenders.append(str(path.relative_to(root)))
    assert offenders == []
