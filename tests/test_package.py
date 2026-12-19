"""Stage 1.2. Import, provenance, and license metadata."""

import clonophase
from clonophase.provenance import provenance


def test_package_imports_and_records_the_spec_version():
    assert clonophase.__version__ == "0.1.0.dev1"
    assert clonophase.SPEC_VERSION == "0.1.2"
    record = provenance(4, "v3", init="reference")
    assert record["seed"] == 4
    assert record["model_name"] == "v3"
    assert record["spec_version"] == "0.1.2"
    assert "timestamp" not in record
    assert "xclone" not in record["model_name"]
