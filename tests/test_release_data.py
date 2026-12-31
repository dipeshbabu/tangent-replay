import csv
from pathlib import Path
from shutil import copyfile

import pytest

from analyses.check_benchmarks import DATA, check
from tangent_replay.intervention_plan import Node, compile_bank


def test_measurements():
    assert check() == (384, 16)


@pytest.mark.parametrize(
    "field, replacement",
    [
        ("charged_seconds", "0"),
        ("group", "2"),
        ("measured_restoration", "nan"),
        ("measured_ablation", "1000"),
    ],
)
def test_detect_changed_inputs(tmp_path: Path, field, replacement):
    copyfile(DATA / "report_rates.csv", tmp_path / "report_rates.csv")
    with (DATA / "report_attempts.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0][field] = replacement
    with (tmp_path / "report_attempts.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        check(tmp_path)


def test_compiler_reuses_calls_and_preserves_order():
    nodes = {
        "double": Node(("x",), lambda x: x * 2, "m"),
        "out": Node(("double", "x"), lambda v, x: v + x),
    }
    plan = compile_bank(nodes, {"x"}, {"x"}, [{"m"}, set(), {"m"}], ["out"])
    assert len(plan.steps) == 3
    assert plan.execute({"x": 2}, {"x": 5}) == [(15,), (9,), (15,)]
