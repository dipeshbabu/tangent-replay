"""Run each benchmark's protocol checks with temporary, synthetic token IDs."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def examples(suite):
    if suite == "ranking":
        for phase, counts in (
            ("dev", (2, 2)),
            ("fixed", (16, 16)),
            ("budget", (12, 16)),
        ):
            for task, count in zip(("arc", "names"), counts, strict=True):
                for i in range(count):
                    yield dict(id=f"{phase}-{task}-{i:02}", task=task, phase=phase)
    elif suite == "components":
        for i in range(26):
            for task in ("arc", "agreement"):
                yield dict(id=f"{task}-{i:02}", task=task, dev=i < 2)
    elif suite == "reports":
        for i in range(28):
            yield dict(id=f"arc-{i:02}", task="arc", dev=i < 4)


def fixtures(path):
    folder = path / "assignments"
    folder.mkdir()
    groups = list(examples(path.name))
    for n, group in enumerate(groups):
        length = (8 if group["task"] == "arc" else 12) if path.name == "ranking" else 4
        rows = []
        for j in range(length + 2):
            split = "train" if group.get("dev") or j < 2 else "test"
            idx = n * 16 + j
            rows.append(
                dict(
                    id=f"{split}/fixture-{idx}",
                    question_key=str(idx),
                    x=[3, 4, idx + 10],
                    d=[3, 5, idx + 10],
                    a=1,
                    b=2,
                    answer="ABCD"[(j - 2) % 4],
                )
            )
        group.update(discovery=rows[:2], test=rows[2:])
    models = json.loads((path / "models.json").read_bytes())
    for model in models:
        (folder / (model + ".json")).write_text(json.dumps(groups), encoding="utf8")
    if path.name in {"reports", "components"}:
        (folder / "provenance.json").write_text(
            '{"earlier_arc_ids":[]}', encoding="utf8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", action="store_true", help="Also test random tiny models"
    )
    args = parser.parse_args()
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    protocols = {
        "ranking": ["test_protocol.py"],
        "components": ["test_design.py"],
        "reports": ["test_design.py", "test_campaign.py"],
    }
    models = {
        "transfer/bench": ["verify_tiny.py"],
        "ranking": ["smoke_cpu.py"],
        "components": ["test_cpu.py", "test_schedule_driver.py"],
        "reports": ["test_cpu.py"],
    }
    with tempfile.TemporaryDirectory(prefix="replay_cpu_") as tmp:
        for suite in models:
            src = HERE / suite
            path = Path(tmp) / suite
            path.mkdir(parents=True)
            for f in src.iterdir():
                if f.suffix == ".py" or f.name in {
                    "models.json",
                    "policy.json",
                    "plan.json",
                }:
                    shutil.copyfile(f, path / f.name)
            if suite in protocols:
                fixtures(path)
            checks = protocols.get(suite, []) + (models[suite] if args.models else [])
            for check in checks:
                print(f"Running {suite}/{check}", flush=True)
                subprocess.run(
                    [sys.executable, "-B", check], cwd=path, env=env, check=True
                )


if __name__ == "__main__":
    main()
