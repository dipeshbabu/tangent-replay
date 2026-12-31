"""Only invoked by the serial controller on the bound RTX 3090."""

import os
import subprocess
import sys
import time

import numpy as np
import torch

from design import (
    BASE,
    MODELS,
    RUNS,
    cases,
    digest,
    freeze_choice,
    methods,
    read,
    require,
    write,
)
from trial import trial
from work import Arm, clean, layout, native, prep, release


def owners():
    return subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).split()


@torch.no_grad()
def anchors(model, row, path):
    # Full readout checks before any development or confirmation request.
    c = prep(model, row)
    size = len(c.layers) * (c.heads + 1)
    bank = np.array(
        [
            np.ones(size, bool),
            np.zeros(size, bool),
            np.arange(size) % 2 == 0,
            np.arange(size) % (c.heads + 1) == c.heads,
        ]
    )
    a = native(model, row, bank, full=True)
    full = clean(model, row).cpu().numpy()
    np.testing.assert_allclose(a[0], full, atol=1e-4, rtol=0)
    report = {}
    for name, arm in [
        ("serial", Arm("native", 1, True)),
        ("replay", Arm("replay", 32, True)),
    ]:
        e = arm.start(c)
        try:
            b = e.run(bank, True).float().cpu().numpy()
            finite = np.isfinite(b).all() and np.isfinite(a).all()
            delta = float(np.max(abs(a - b)))
            report[name] = delta
            require(
                finite and delta <= 1e-4 and np.array_equal(a.argmax(1), b.argmax(1)),
                "anchor failed",
            )
        finally:
            e.close()
    write(path, report)


def run(num):
    import transformers
    from transformers import AutoModelForCausalLM

    from controller import device, verify

    require(
        os.environ["TR_INSTANCE"] == os.environ["CONTAINER_ID"], "instance mismatch"
    )
    root = BASE / "records"
    start = read(root / "claim.json")
    require(
        start["manifest"] == verify() and start["controller"] == os.getppid(),
        "controller",
    )
    tag, dtype = RUNS[num]
    out = root / f"{tag}-{dtype}"
    out.mkdir(exist_ok=False)
    receipt = {
        "stage": num,
        "model": tag,
        "precision": dtype,
        "started": time.time(),
        "state": "loading",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "source": start["manifest"],
    }
    write(out / "status.json", receipt)
    try:
        require(
            torch.__version__ == "2.6.0+cu124"
            and transformers.__version__ == "4.57.3"
            and np.__version__ == "2.4.6",
            "wrong build",
        )
        device()
        torch.set_num_threads(1)
        torch.manual_seed(87322)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        t = torch.zeros(1, device="cuda:0")
        torch.cuda.synchronize()
        pids = owners()
        require(
            len(pids) == 1 and pids[0].isdigit(), "unable to attribute sole GPU context"
        )
        del t

        def guard():
            require(owners() == pids, "GPU ownership changed")
            require(time.time() < start["expires"], "allocation expired")

        config = read(BASE / "models.json")[tag]
        model = (
            AutoModelForCausalLM.from_pretrained(
                str(BASE / "weights" / tag),
                dtype=getattr(torch, dtype),
                attn_implementation="eager",
                local_files_only=True,
                use_safetensors=True,
                trust_remote_code=False,
                device_map={"": "cuda:0"},
            )
            .eval()
            .requires_grad_(False)
        )
        require(
            model.config.model_type == config["kind"]
            and sum(p.numel() for p in model.parameters()) == config["weights"],
            "checkpoint mismatch",
        )
        require(layout(model)[-1] == (tag == MODELS[0]), "layout")
        todo = cases(tag, dtype)
        receipt.update(
            load_seconds=time.time() - receipt["started"],
            pid=pids[0],
            assignment=digest(BASE / "assignments" / (tag + ".json")),
            state="checking",
        )
        write(out / "status.json", receipt)
        anchors(model, todo[0]["discovery"][0], out / "anchors.json")
        release(True)
        guard()
        receipt.update(state="running", total=len(todo))
        dev = []
        chosen = None
        for i, g in enumerate(todo):
            if g["phase"] != "dev" and chosen is None:
                chosen = freeze_choice(dev)
                write(out / "selection.json", chosen)
            guard()
            receipt.update(current=g["id"], completed=i)
            write(out / "status.json", receipt)
            print(tag, dtype, g["id"], i + 1, len(todo), flush=True)
            report = trial(model, tag, g, methods(g, chosen), out / g["id"], guard)
            if g["phase"] == "dev":
                dev.append(report)
        receipt.update(state="closed", completed=len(todo))
    except BaseException as e:
        receipt.update(state="failed", error=type(e).__name__, detail=str(e)[:500])
        raise
    finally:
        receipt["seconds"] = time.time() - receipt["started"]
        write(out / "status.json", receipt)


if __name__ == "__main__":
    run(int(sys.argv[1]))
