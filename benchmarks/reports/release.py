"""Pinned, one-shot measurement on one explicitly identified idle RTX 3090."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "records"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify():
    manifest = ROOT / "freeze.json"
    idx = json.loads(manifest.read_bytes())
    for k, v in idx.items():
        p = ROOT / k
        require(
            p.resolve().is_relative_to(ROOT) and not p.is_symlink() and digest(p) == v,
            "source drift " + k,
        )
    require(
        {p.name for p in ROOT.glob("*.py")} == {p for p in idx if p.endswith(".py")},
        "module inventory",
    )
    return digest(manifest)


def smi(*args):
    return subprocess.check_output(
        ["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True, timeout=15
    ).strip()


def owners():
    return tuple(smi("--query-compute-apps=pid").split())


def identity():
    i = os.getenv("TR_INSTANCE", "")
    require(
        i.isdigit()
        and i == os.getenv("CONTAINER_ID"),
        "instance",
    )
    require(ROOT.name in {"reports", "tr_reports_" + i}, "working directory")
    meta = smi(
        "--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version,uuid"
    ).splitlines()
    require(len(meta) == 1, "single GPU only")
    name, cap, used, load, driver, uuid = map(str.strip, meta[0].split(","))
    require(
        name.endswith("RTX 3090")
        and int(cap) >= 23500
        and not owners()
        and int(used) < 1024
        and int(load) <= 5,
        "device busy or incompatible",
    )
    return {
        "instance": i,
        "gpu": name,
        "total": int(cap),
        "driver": driver,
        "device": hashlib.sha256(uuid.encode()).hexdigest(),
    }


def load_weights(tag):
    from weights import matches

    info = json.loads((ROOT / "models.json").read_bytes())[tag]
    for k, m in info["files"].items():
        require(matches(ROOT / "weights" / tag / k, m), "model identity")
    return info


def worker(index):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    from campaign import STAGES, run
    from design import read

    claim = read(DEST / "claim.json")
    require(
        verify() == claim["freeze"] and os.getppid() == claim["controller"],
        "controller",
    )
    require(identity() == claim["host"], "host")
    require(
        torch.__version__ == "2.6.0+cu124"
        and transformers.__version__ == "4.57.3"
        and np.__version__ == "2.4.6",
        "library versions",
    )
    tag, stage = STAGES[index]
    info = read(ROOT / "models.json")[tag]
    torch.set_num_threads(1)
    torch.manual_seed(90129)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    warm = torch.zeros(1, device="cuda:0")
    torch.cuda.synchronize()
    own = owners()
    del warm
    require(len(own) == 1, "ownership")

    def guard():
        require(time.time() < claim["expires"], "deadline")
        require(owners() == own, "PID changed")

    guard()
    dtype = torch.float32 if stage in ("propose", "policy") else torch.bfloat16
    model = (
        AutoModelForCausalLM.from_pretrained(
            str(ROOT / "weights" / tag),
            dtype=dtype,
            attn_implementation="eager",
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            device_map={"": "cuda:0"},
        )
        .eval()
        .requires_grad_(False)
    )
    require(
        model.config.model_type == info["kind"]
        and sum(p.numel() for p in model.parameters()) == info["weights"],
        "wrong checkpoint",
    )
    guard()
    run(DEST, tag, stage, model, guard)


def controller():
    import fcntl

    from campaign import STAGES
    from design import save
    from plan import MAX_HOURS

    lock = (ROOT / "controller.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    version = verify()
    require(
        (ROOT / "prepared.ok").is_file() and not DEST.exists(),
        "not prepared or duplicate",
    )
    require(shutil.disk_usage(ROOT).free > 12 * 2**30, "disk space")
    host = identity()
    DEST.mkdir()
    began = time.time()
    end = began + MAX_HOURS * 3600
    save(
        DEST / "claim.json",
        {
            "host": host,
            "started": began,
            "expires": end,
            "freeze": version,
            "controller": os.getpid(),
        },
    )

    def record(event, **data):
        entry = dict(event=event, time=time.time(), **data)
        with (DEST / "events.jsonl").open("a") as f:
            print(json.dumps(entry), file=f)
        print(entry, flush=True)

    try:
        shutil.copy2(ROOT / "versions.txt", DEST / "versions.txt")
        for i, (tag, stage) in enumerate(STAGES):
            record("verify", stage=i, model=tag, name=stage)
            require(verify() == version, "source change")
            load_weights(tag)
            # A teardown from our previous phase can briefly leave a utilization sample.
            # No worker launches during this bounded idle check.
            for j in range(5):
                if owners() or j == 4:
                    break
                if int(smi("--query-gpu=utilization.gpu")) <= 5:
                    break
                time.sleep(2)
            require(identity() == host and time.time() < end, "preflight")
            record("launch", stage=i)
            with (DEST / f"{i}.log").open("xb") as log:
                rc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        str(ROOT / "release.py"),
                        "worker",
                        str(i),
                    ],
                    cwd=ROOT,
                    check=False,
                    timeout=end - time.time(),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=dict(
                        os.environ,
                        OMP_NUM_THREADS="1",
                        HF_HUB_OFFLINE="1",
                        TRANSFORMERS_OFFLINE="1",
                        TOKENIZERS_PARALLELISM="false",
                        MKL_NUM_THREADS="1",
                    ),
                ).returncode
            record("exit", stage=i, code=rc)
            require(
                rc == 0
                and json.loads(
                    (DEST / (tag + "-" + stage) / "status.json").read_bytes()
                )["state"]
                == "closed",
                "failed worker",
            )
        require(verify() == version and time.time() < end, "late or changed")
        record("closed")
    except BaseException as e:
        record("failed", reason=str(e)[:280])
        raise
    finally:
        save(
            DEST / "transfers.json",
            {
                p.relative_to(DEST).as_posix(): digest(p)
                for p in sorted(DEST.rglob("*"))
                if p.is_file()
            },
        )
        print("transfer digest", digest(DEST / "transfers.json"), flush=True)


if __name__ == "__main__":
    require(__debug__, "assertions required")
    if sys.argv[1:] == ["verify"]:
        print(verify())
    elif sys.argv[1:] == ["preflight"]:
        print(verify(), identity())
    elif sys.argv[1:] == ["run"]:
        controller()
    elif len(sys.argv) == 3 and sys.argv[1] == "worker":
        worker(int(sys.argv[2]))
    else:
        raise SystemExit("verify | preflight | run")
