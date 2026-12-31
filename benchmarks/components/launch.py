"""One-shot controller and per-model worker. No billing or lifecycle calls."""

import os
import subprocess
import sys
import time

from design import HERE, STAGES, check, choose, groups, read, save, sha
from weights import matches


def verify():
    m = read(HERE / "freeze.json")
    for n, s in m.items():
        p = HERE / n
        check(
            p.resolve().is_relative_to(HERE) and not p.is_symlink() and sha(p) == s,
            "source drift " + n,
        )
    check(
        {p.name for p in HERE.glob("*.py")} == {n for n in m if n.endswith(".py")},
        "file inventory",
    )
    return sha(HERE / "freeze.json")


def pids():
    return subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).split()


def identity(kind):
    i = os.environ.get("TR_INSTANCE", "")
    check(
        i.isdigit()
        and i == os.getenv("CONTAINER_ID"),
        "wrong rental",
    )
    meta = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .splitlines()
    )
    check(len(meta) == 1, "single device only")
    name, cap, used, load, driver = [s.strip() for s in meta[0].split(",")]
    if kind == "3090":
        check(
            name.endswith("RTX 3090") and int(cap) > 23500,
            "3090 identity",
        )
    else:
        check(
            kind == "datacenter"
            and ("A100" in name or "H100" in name)
            and int(cap) > 39000,
            "datacenter device",
        )
    check(not pids() and int(used) < 1024 and int(load) <= 5, "device occupied")
    return {
        "instance": i,
        "kind": kind,
        "gpu": name,
        "driver": driver,
        "total": int(cap),
    }


def worker(j):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    from run_cases import anchors, experiment
    from schedule import execute
    from work import release

    claim = read(HERE / "records/claim.json")
    check(
        verify() == claim["freeze"] and os.getppid() == claim["controller"],
        "invalid dispatch",
    )
    check(identity(claim["kind"])["instance"] == claim["instance"], "rental")
    tag, dtype = STAGES[j]
    folder = HERE / "records" / (tag + "-" + dtype)
    folder.mkdir()
    meta = {
        "model": tag,
        "dtype": dtype,
        "start": time.time(),
        "state": "loading",
        "stage": j,
    }

    def status(**kw):
        meta.update(kw)
        save(folder / "status.json", meta)

    status()
    try:
        check(
            torch.__version__ == "2.6.0+cu124"
            and transformers.__version__ == "4.57.3"
            and np.__version__ == "2.4.6",
            "library drift",
        )
        torch.set_num_threads(1)
        torch.manual_seed(87633)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        a = torch.zeros(1, device="cuda:0")
        torch.cuda.synchronize()
        owner = pids()
        del a
        check(len(owner) == 1, "unexpected compute process")

        def guard():
            check(
                pids() == owner and time.time() < claim["expires"],
                "ownership or deadline",
            )

        cfg = read(HERE / "models.json")[tag]
        model = (
            AutoModelForCausalLM.from_pretrained(
                str(HERE / "weights" / tag),
                dtype=getattr(torch, dtype),
                attn_implementation="eager",
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                device_map={"": "cuda:0"},
            )
            .eval()
            .requires_grad_(False)
        )
        check(
            model.config.model_type == cfg["kind"]
            and sum(p.numel() for p in model.parameters()) == cfg["weights"],
            "model mismatch",
        )
        plan = groups(tag)
        status(load_seconds=time.time() - meta["start"], state="anchors")
        save(folder / "anchors.json", anchors(model, plan[0]["discovery"][0]))
        release(True)
        dev = []
        selected = None
        for i, g in enumerate(plan):
            if not g["dev"] and selected is None:
                selected = choose(dev)
                save(folder / "selection.json", selected)
            status(state="running", current=g["id"], completed=i)
            print(tag, dtype, i + 1, g["id"], flush=True)
            result = experiment(model, tag, dtype, g, selected, folder, guard)
            if g["dev"]:
                dev.append(result["arms"])
        if dtype == "float32":
            status(state="scheduling", completed=len(plan), current="grid")
            execute(model, tag, folder, guard)
        status(state="closed", completed=len(plan), current=None)
    except BaseException as exc:
        status(state="failed", detail=str(exc)[:450], exception=type(exc).__name__)
        raise
    finally:
        status(seconds=time.time() - meta["start"])


def run(kind):
    import fcntl
    import shutil

    with (HERE / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = verify()
        args = identity(kind)
        check(shutil.disk_usage(HERE).free > 12 * 2**30, "disk capacity")
        check((HERE / "prepared.ok").is_file(), "not staged")
        r = HERE / "records"
        r.mkdir()
        start = time.time()
        end = start + 16 * 3600
        save(
            r / "claim.json",
            dict(
                **args,
                controller=os.getpid(),
                started=start,
                expires=end,
                freeze=manifest,
            ),
        )

        def event(op, **data):
            import json

            entry = dict(event=op, time=time.time(), **data)
            with (r / "events.jsonl").open("a") as s:
                print(json.dumps(entry), file=s)
            print(entry, flush=True)

        try:
            shutil.copy2(HERE / "versions.txt", r / "versions.txt")
            for i, (name, dt) in enumerate(STAGES):
                event("staging", stage=i, model=name, dtype=dt)
                check(manifest == verify(), "freeze")
                for f, spec in read(HERE / "models.json")[name]["files"].items():
                    check(
                        matches(HERE / "weights" / name / f, spec), "weight integrity"
                    )
                identity(kind)
                check(time.time() < end, "expired")
                event("launch", stage=i)
                with (r / f"{i}.log").open("xb") as log:
                    rc = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            "-u",
                            str(HERE / "launch.py"),
                            "worker",
                            str(i),
                        ],
                        cwd=HERE,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                        timeout=max(1, end - time.time()),
                        env=dict(
                            os.environ,
                            HF_HUB_OFFLINE="1",
                            TRANSFORMERS_OFFLINE="1",
                            OMP_NUM_THREADS="1",
                            TOKENIZERS_PARALLELISM="false",
                        ),
                    ).returncode
                event("exit", stage=i, rc=rc)
                check(
                    rc == 0
                    and read(r / (name + "-" + dt) / "status.json")["state"]
                    == "closed",
                    "failed worker",
                )
            check(manifest == verify(), "modified source")
            event("closed")
        except BaseException as exc:
            event("failed", reason=str(exc)[:240])
            raise
        finally:
            save(
                r / "transfers.json",
                {
                    p.relative_to(r).as_posix(): sha(p)
                    for p in sorted(r.rglob("*"))
                    if p.is_file()
                },
            )
            print("transfer digest", sha(r / "transfers.json"), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        print(verify())
    elif sys.argv[1:] == ["preflight"]:
        print(verify(), identity("3090"))
    elif sys.argv[1] == "worker":
        worker(int(sys.argv[2]))
    elif sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        raise SystemExit("verify | preflight | run {3090,datacenter}")
