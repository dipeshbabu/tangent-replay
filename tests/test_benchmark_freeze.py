import hashlib
import json
from pathlib import Path
from shutil import copytree

import pytest

from benchmarks.check_cpu import fixtures
from benchmarks.freeze import HERE, SUITES, freeze


@pytest.mark.parametrize("name", SUITES)
def test_freeze_includes_inputs_once(tmp_path: Path, name: str):
    def exclude(_directory, entries):
        return [entry for entry in entries if entry != "bench"
                and not entry.endswith((".py", ".sh"))
                and entry not in {"models.json", "plan.json", "policy.json"}]

    root = copytree(HERE / name, tmp_path / name, ignore=exclude)
    manifest = root / "freeze.json"
    with pytest.raises(ValueError, match="Missing or indirect input"):
        freeze(root)
    assert not manifest.exists()
    if name == "transfer":
        assignments = root / "assignments"
        assignments.mkdir()
        for model in json.loads((root / "bench/models.json").read_bytes()):
            (assignments / (model + ".json")).write_text('{"fixture": true}')
    else:
        fixtures(root)
    before = freeze(root)
    assert before == hashlib.sha256(manifest.read_bytes()).hexdigest()
    entries = json.loads(manifest.read_bytes())
    assert any(key.startswith("assignments/") for key in entries)
    assert all(
        hashlib.sha256((root / key).read_bytes()).hexdigest() == digest
        for key, digest in entries.items()
    )
    with pytest.raises(FileExistsError):
        freeze(root)
    (root / "records").mkdir()
    with pytest.raises(FileExistsError, match="fresh directory"):
        freeze(root)
