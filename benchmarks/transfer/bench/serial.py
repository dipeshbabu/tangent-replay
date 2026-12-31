"""Single-host launch gate, append-only ledger, verified per-checkpoint staging."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from weights import matches, stage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FOLDER = ROOT / "records"


def status(name, **details):
    obj = {"time": time.time(), "event": name, **details}
    with (FOLDER / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")
    print(json.dumps(obj), flush=True)


def ready():
    expected = os.environ.get("TR_INSTANCE", "")
    if not expected.isdigit() or os.getenv("CONTAINER_ID") != expected:
        raise RuntimeError("Wrong leased instance")
    workers = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).split()
    if workers:
        raise RuntimeError("A GPU worker is still active")
    card = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    name, mem, use = map(str.strip, card.split(","))
    if not name.endswith("RTX 3090") or int(mem) > 1024 or int(use) > 5:
        raise RuntimeError("Device unavailable")


def verify():
    manifest = json.loads((ROOT / "freeze.json").read_bytes())
    for rel, expected in manifest.items():
        file = ROOT / rel
        if (
            not file.resolve().is_relative_to(ROOT)
            or hashlib.sha256(file.read_bytes()).hexdigest() != expected
        ):
            raise RuntimeError("Input changed: " + rel)
    return hashlib.sha256((ROOT / "freeze.json").read_bytes()).hexdigest()


def retire(model, folder):
    parent = ROOT / "checkpoints"
    expected = parent / model
    if (
        folder != expected
        or folder.resolve() != expected
        or folder.is_symlink()
        or not (folder / ".owned-tr27").is_file()
    ):
        raise RuntimeError("No ownership proof")
    files = json.loads((HERE / "models.json").read_bytes())[model]["files"]
    if {q.name for q in folder.iterdir()} != set(files) | {".owned-tr27"}:
        raise RuntimeError("Unrecognized content")
    for name, meta in files.items():
        p = folder / name
        if p.is_symlink() or not matches(p, meta):
            raise RuntimeError("Unexpected staged weight")
    for name in [*files, ".owned-tr27"]:
        (folder / name).unlink()
    folder.rmdir()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("portion", choices=["pilot", "study"])
    args = parser.parse_args()
    FOLDER.mkdir(exist_ok=True)
    lock = (ROOT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ready()
    identity = verify()
    (ROOT / f"{args.portion}.claim").touch(exist_ok=False)
    plan = json.loads((HERE / "plan.json").read_bytes())
    status("start", section=args.portion, manifest=identity)
    active = None
    for item in plan[args.portion]:
        name, phase, dtype, minutes = item
        run = f"{phase}-{name}-{dtype}"
        result = FOLDER / run
        ready()
        if verify() != identity:
            raise RuntimeError("Manifest changed")
        if result.exists():
            raise FileExistsError(result)
        if active and name != active:
            retire(active, ROOT / "checkpoints" / active)
            active = None
        path = ROOT / "checkpoints" / name
        if not path.exists():
            path.mkdir(parents=True)
            (path / ".owned-tr27").touch(exist_ok=False)
        if not (path / ".owned-tr27").is_file():
            raise RuntimeError("Existing unowned directory")
        estimated = sum(
            v["bytes"]
            for v in json.loads((HERE / "models.json").read_bytes())[name][
                "files"
            ].values()
        )
        if (
            not (path / "config.json").exists()
            and shutil.disk_usage(ROOT).free < estimated + 3 * 2**30
        ):
            status("blocked_storage", run=run)
            if args.portion == "pilot":
                raise RuntimeError("Disk limit")
            continue
        begin = time.time()
        status("staging", run=run)
        try:
            stage(name, path)
        except (OSError, ValueError) as e:
            status(
                "staging_failed",
                run=run,
                reason=str(e)[:180],
                seconds=time.time() - begin,
            )
            raise
        active = name
        ready()
        status("launch", run=run)
        cmd = [
            sys.executable,
            "-B",
            str(HERE / "campaign.py"),
            name,
            phase,
            "--dtype",
            dtype,
            "--out",
            str(result),
            "--inputs",
            str(ROOT / "assignments" / (name + ".json")),
            "--weights",
            str(path),
        ]
        with (FOLDER / (run + ".log")).open("xb") as f:
            try:
                rc = subprocess.run(
                    cmd,
                    check=False,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    timeout=minutes * 60,
                    env=dict(
                        os.environ,
                        HF_HUB_OFFLINE="1",
                        TRANSFORMERS_OFFLINE="1",
                        TOKENIZERS_PARALLELISM="false",
                        PYTHONUNBUFFERED="1",
                        TORCHINDUCTOR_COMPILE_THREADS="1",
                    ),
                ).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        status("exit", run=run, rc=rc, seconds=time.time() - begin)
        if rc and (args.portion == "pilot" or rc != 2):
            raise RuntimeError(f"Failed {run} {rc}")
    if active and args.portion == "study":
        retire(active, ROOT / "checkpoints" / active)
    status("finished", section=args.portion)


if __name__ == "__main__":
    main()
