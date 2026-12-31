"""One allocation, one local file lock, strictly sequential phases and no retries."""

import json
import os
import shutil
import subprocess
import sys
import time

from design import BASE, RUNS, digest, read, require, write
from weights import matches, stage

OUT = BASE / "records"


def verify():
    index = read(BASE / "freeze.json")
    for name, sha in index.items():
        p = BASE / name
        require(
            p.resolve().is_relative_to(BASE)
            and not p.is_symlink()
            and digest(p) == sha,
            "freeze mismatch: " + name,
        )
    require(
        {p.name for p in BASE.glob("*.py")} == {n for n in index if n.endswith(".py")},
        "module drift",
    )
    return digest(BASE / "freeze.json")


def device():
    pid = os.getenv("TR_INSTANCE", "")
    require(
        pid.isdigit()
        and pid == os.getenv("CONTAINER_ID"),
        "unbound device",
    )
    info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    require(len(info) == 1, "one GPU required")
    name, total, used, load = map(str.strip, info[0].split(","))
    require(
        name.endswith("RTX 3090")
        and int(total) > 23500
        and int(used) <= 1024
        and int(load) <= 5,
        "need idle 24 GB RTX 3090",
    )
    require(
        not subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip(),
        "another process is active",
    )


def event(kind, **data):
    rec = dict(utc=time.time(), kind=kind, **data)
    with (OUT / "events.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    print(rec, flush=True)


def run():
    import fcntl

    with (BASE / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sha = verify()
        device()
        require(
            shutil.disk_usage(BASE).free > 22 * 2**30, "need 22 GiB free after setup"
        )
        require((BASE / "versions.txt").is_file(), "environment not provisioned")
        OUT.mkdir(exist_ok=False)
        shutil.copyfile(BASE / "versions.txt", OUT / "versions.txt")
        begin = time.time()
        expires = begin + 24 * 3600
        write(
            OUT / "claim.json",
            {
                "controller": os.getpid(),
                "manifest": sha,
                "instance": os.environ["TR_INSTANCE"],
                "started": begin,
                "expires": expires,
            },
        )
        try:
            for num, (name, precision) in enumerate(RUNS):
                event("stage", index=num, name=name, dtype=precision)
                require(verify() == sha, "manifest changed")
                device()
                folder = BASE / "weights" / name
                stage(name, folder)
                for f, meta in read(BASE / "models.json")[name]["files"].items():
                    require(matches(folder / f, meta), "weight mismatch")
                device()
                require(
                    time.time() < expires and shutil.disk_usage(BASE).free > 8 * 2**30,
                    "insufficient resources",
                )
                event("launch", index=num)
                with (OUT / f"{num}.log").open("xb") as log:
                    rc = subprocess.run(
                        [sys.executable, "-B", "-u", str(BASE / "gpu.py"), str(num)],
                        check=False,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=max(1, expires - time.time()),
                        env=dict(
                            os.environ,
                            HF_HUB_OFFLINE="1",
                            TRANSFORMERS_OFFLINE="1",
                            TOKENIZERS_PARALLELISM="false",
                            OMP_NUM_THREADS="1",
                        ),
                    ).returncode
                event("exit", index=num, rc=rc)
                require(
                    rc == 0
                    and read(OUT / f"{name}-{precision}" / "status.json")["state"]
                    == "closed",
                    "stage did not close",
                )
            require(verify() == sha, "manifest changed")
            event("closed")
        except BaseException as e:
            event("failed", reason=str(e)[:500])
            raise
        finally:
            files = {
                f.relative_to(OUT).as_posix(): digest(f)
                for f in sorted(OUT.rglob("*"))
                if f.is_file()
            }
            write(OUT / "transfers.json", files)
            print("transfer digest", digest(OUT / "transfers.json"), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        print(verify())
    elif sys.argv[1:] == ["preflight"]:
        verify()
        device()
    elif sys.argv[1:] == ["run"]:
        run()
    else:
        raise SystemExit("choose verify, preflight or run")
