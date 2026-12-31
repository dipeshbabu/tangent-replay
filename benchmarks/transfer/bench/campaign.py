"""One-shot, append-only stages. No invocation starts another process on a GPU."""

import argparse
import hashlib
import json
import os
import subprocess
import time
import traceback
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch
from audit import check, read_case
from engines import Schedule, layout, prep
from work import Arm, clean, native, reference, release, request, seed

BASE = Path(__file__).resolve().parent


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    os.replace(tmp, path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


_gpu_owner = []


def device_pids():
    return subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).split()


def bind_owner():
    # NVML may list a host PID for this process inside a PID namespace.
    check(not _gpu_owner and not device_pids(), "Device already occupied")
    token = torch.zeros(1, device="cuda:0")
    torch.cuda.synchronize()
    pids = device_pids()
    check(len(pids) == 1 and pids[0].isdigit(), "Could not attribute CUDA context")
    _gpu_owner.extend(pids)
    print("CUDA ownership", os.getpid(), _gpu_owner, flush=True)
    del token


def isolated():
    names = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    check(len(names) == 1 and names[0].endswith("RTX 3090"), "Expected one RTX 3090")
    pids = device_pids()
    check(pids == _gpu_owner, f"Unexpected GPU ownership: {pids}")


def candidates(cuda=True):
    out = {f"native-{n}": Arm("native", n, False) for n in (1, 8, 32, 64)}
    if cuda:
        out.update({f"graph-{n}": Arm("native", n, True) for n in (1, 8, 32)})
        out["compile-8"] = Arm("compile", 8, False)
        out.update({f"sight-graph-{n}": Arm("nnsight", n, True) for n in (1, 8, 32)})
    for n in (1, 8, 32, 64):
        out[f"sight-{n}"] = Arm("nnsight", n, False)
        out[f"sight-skip-{n}"] = Arm("nnsight_skip", n, False)
    out["replay-32"] = Arm("replay", 32, cuda)
    out["replay-128"] = Arm("replay", 128, cuda)
    return out


def variants(arm):
    switches = [f.name for f in fields(Schedule)]
    off = Schedule(**dict.fromkeys(switches, False))
    out = {"all-off": replace(arm, options=off)}
    for i, key in enumerate(switches):
        off = replace(off, **{key: True})
        out["add-" + key if i + 1 < len(switches) else "full"] = replace(
            arm, options=off
        )
    for key in switches:
        candidate = replace(arm, options=replace(Schedule(), **{key: False}))
        if candidate not in out.values():
            out["without-" + key] = candidate
    out["without-prefix-pack"] = replace(
        arm, options=replace(Schedule(), prefix=False, pack=False)
    )
    return out


def boundary(model, group, folder):
    c = prep(model, group["discovery"][0])
    dim = len(c.layers) * (c.heads + 1)
    bank = np.array(
        [
            np.ones(dim, bool),
            np.zeros(dim, bool),
            np.arange(dim) % 3 == 1,
            np.arange(dim) % (c.heads + 1) == c.heads,
        ]
    )
    origin = native(model, group["discovery"][0], bank, full=True)
    fast = Arm("replay", 8, model.device.type == "cuda").start(c)
    try:
        y = fast.run(bank, True).float().cpu().numpy()
    finally:
        fast.close()
    full = clean(model, group["discovery"][0]).cpu().numpy()
    np.savez(folder / "anchors.npz", masks=bank, clean=full, reference=origin, replay=y)
    check(
        np.isfinite(y).all() and np.allclose(full, origin[0], rtol=0, atol=1e-4),
        "All-kept mismatch",
    )
    check(np.array_equal(y.argmax(1), origin.argmax(1)), "Boundary prediction mismatch")
    for order in (2, np.inf):
        err = np.linalg.norm(
            (y - origin).astype(float), ord=order, axis=1
        ) / np.maximum(1, np.linalg.norm(origin.astype(float), ord=order, axis=1))
        check(float(err.max()) <= 1e-4, "Boundary error")
    del c, fast
    release(model.device.type == "cuda")


def evaluate(
    model,
    tracer,
    path,
    arms,
    group,
    key,
    *,
    prompts=2,
    rank_count=2,
    n=128,
    density=0.20,
    repeats=0,
    rerank=0,
    deadline=None,
    test_size=0,
    structured=False,
    donors=False,
    mode="winner",
):
    cuda = model.device.type == "cuda"
    if cuda:
        isolated()
    rows = group["discovery"][:prompts]
    if donors:
        rows = [v for r in rows for v in (r, dict(r, d=r["other"]))]
    choice = group.get("selection", [])[:rerank]
    test = group.get("test", [])[:test_size]
    path.mkdir(parents=True, exist_ok=False)
    items = list(arms.items())
    # Rotate position across requests, then alternate direction.
    offset = repeats % len(items)
    items = items[offset:] + items[:offset]
    if len(items) > 2 and (repeats // len(items)) % 2:
        items.reverse()
    log = {
        "state": "running",
        "requests": [],
        "seed": key,
        "assigned": n,
        "density": density,
        "prompts": len(rows),
        "rerank": len(choice),
        "test": len(test),
        "rank_count": rank_count,
        "structured": structured,
        "input_digest": hashlib.sha256(
            json.dumps(group, sort_keys=True).encode()
        ).hexdigest(),
    }
    save(path / "case.json", log)
    largest = None
    chosen = []
    prefixes = []
    started = time.perf_counter()
    for j, (name, arm) in enumerate(items):
        if cuda:
            isolated()
        ts = time.perf_counter()
        try:
            result, info = request(
                model,
                tracer,
                arm,
                rows,
                n,
                density,
                key,
                choice,
                deadline,
                rank_count,
                mode,
                structured,
            )
        except Exception as exc:
            log["requests"].append(
                {
                    "name": name,
                    "error": f"{type(exc).__name__}: {str(exc)[:400]}",
                    "seconds": time.perf_counter() - ts,
                }
            )
            (path / f"error-{j}.txt").write_text(
                traceback.format_exc(), encoding="utf8"
            )
            chosen.append(None)
            prefixes.append(0)
            save(path / "case.json", log)
            if "device-side assert" in str(exc) or "illegal memory" in str(exc):
                raise
            continue
        masks = result["masks"]
        if largest is not None:
            width = min(len(largest), len(masks))
            check(np.array_equal(masks[:width], largest[:width]), "Unequal proposals")
        if largest is None or len(masks) > len(largest):
            largest = masks
        chosen.append(int(result["winner"]))
        prefixes.append(len(masks))
        np.savez_compressed(path / f"arm-{j}.npz", **result)
        log["requests"].append(dict(name=name, **info))
        save(path / "case.json", log)
        del result
    if largest is None:
        log.update(state="failed", external_seconds=time.perf_counter() - started)
        save(path / "case.json", log)
        return [
            {
                "name": r["name"],
                "error": r["error"],
                "clock": r["seconds"],
                "qualified": False,
            }
            for r in log["requests"]
        ]
    truth, elapsed = reference(model, rows, largest, chosen, test, choice, prefixes)
    test_start = time.perf_counter()
    if test:
        for j, (_, arm) in enumerate(items):
            if chosen[j] is None:
                continue
            observed = []
            # Execute the returned circuit once per held-out prompt, in eager
            # mode, independently of the measured discovery clocks.
            for row in test:
                ungraphed = replace(
                    arm,
                    graph=False,
                    method="native" if arm.method == "compile" else arm.method,
                )
                executor = ungraphed.start(prep(model, row), tracer)
                try:
                    observed.append(
                        executor.run(largest[[chosen[j]]], full=True)
                        .float()
                        .cpu()
                        .numpy()
                    )
                finally:
                    executor.close()
                del executor
            truth[f"actual_test{j}"] = np.concatenate(observed)
        release(cuda)
    log["heldout_execution_seconds"] = time.perf_counter() - test_start
    np.savez_compressed(path / "reference.npz", **truth)
    if cuda:
        isolated()
    log.update(
        state="closed",
        reference_seconds=elapsed,
        external_seconds=time.perf_counter() - started,
    )
    save(path / "case.json", log)
    report = read_case(path)
    save(path / "audit.json", report)
    print(
        path.name,
        [(x["name"], round(x["clock"], 2), x["qualified"]) for x in report],
        flush=True,
    )
    return report


def pick(profiles, reports):
    winners = {}
    for family in ("native", "sight", "replay", "unrestricted"):
        means = {}
        for name, arm in profiles.items():
            category = (
                "sight"
                if name.startswith("sight")
                else "replay"
                if arm.method == "replay"
                else "native"
            )
            if family != "unrestricted" and family != category:
                continue
            cells = [z for rows in reports for z in rows if z["name"] == name]
            if len(cells) == len(reports) and all(
                (
                    item.get("qualified")
                    if family != "unrestricted"
                    else "error" not in item
                )
                for item in cells
            ):
                means[name] = sum(item["clock"] for item in cells) / len(cells)
        if means:
            winners[family] = min(means, key=means.get)
    return winners


def synthetic(s, frac):
    t = int(s)
    p = round(t * frac)
    rng = np.random.default_rng(123 + t)
    x = rng.integers(20, 480, size=t).tolist()
    d = x.copy()
    d[p] += 1
    return {"discovery": [{"x": x, "d": d, "a": 91, "b": 111}]}


def ablation(model, tracer, out, arms, groups):
    replay = next(v for v in arms.values() if v.method == "replay")
    toggles = variants(replay)
    toggles.update({name: arm for name, arm in arms.items() if arm.method != "replay"})
    for i in range(4):
        evaluate(
            model,
            tracer,
            out / f"ablation-{i}",
            toggles,
            groups["dev"][i],
            seed("ablate", i),
            n=128,
            repeats=i,
            structured=i == 3,
        )
    for i, mode in enumerate(["full", "sample", "compatibility"]):
        evaluate(
            model,
            tracer,
            out / f"validation-{mode}",
            arms,
            groups["dev"][0],
            seed("validation"),
            mode=mode,
            repeats=i,
            n=128,
        )


def grid():
    result = [
        (128, 64, d, p)
        for d in (0.01, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8)
        for p in (0, 0.25, 0.5, 0.75, 0.9)
    ]
    result += [(t, 64, 0.2, 0.5) for t in (32, 64, 256, 512, 1024)]
    result += [(128, n, 0.2, 0.5) for n in (16, 256, 1024, 4096)]
    return result


def features(model, shape):
    t, n, d, p = shape
    heads = model.config.num_attention_heads
    depth = model.config.num_hidden_layers
    w = model.config.hidden_size
    return [
        t,
        n,
        d,
        p,
        w,
        depth,
        heads,
        n * t,
        n * t * t,
        n * t * d * (1 - p),
        n * (1 - d) ** heads,
        n * (1 - d),
    ]


def policy_fit(samples):
    # Only calibration cases enter the regression. Use CPU log-time ratios.
    ok = [r for r in samples if r["qualified"]]
    if len(ok) < 12:
        return None
    x = np.log1p(np.array([r["features"] for r in ok], float))
    mean = x.mean(0)
    sd = np.maximum(x.std(0), 1e-8)
    z = (x - mean) / sd
    y = np.array([r["log_ratio"] for r in ok])
    beta = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return {
        "center": mean.tolist(),
        "scale": sd.tolist(),
        "beta": beta.tolist(),
        "offset": float(y.mean()),
    }


def predict(fit, f):
    if fit is None:
        return "native"
    score = fit["offset"] + np.dot(
        (np.log1p(f) - fit["center"]) / fit["scale"], fit["beta"]
    )
    return "replay" if score > 0 else "native"


def scaling(model, tracer, out, arms):
    from math import log

    results = []
    for phase in ("fit", "test"):
        if phase == "test":
            learned = policy_fit(results)
            save(out / "selector.json", learned)
        for i, shape in enumerate(grid()):
            if (i % 3 == 0) != (phase == "test"):
                continue
            t, n, d, p = shape
            f = features(model, shape)
            rec = {"shape": shape, "features": f, "phase": phase}
            if phase == "test":
                rec["predicted"] = predict(learned, f)
            path = out / f"grid-{i:02}"
            save(out / f"intent-{i:02}.json", rec)
            # Large shapes use bounded microbatches chosen before the measurement.
            cells = evaluate(
                model,
                tracer,
                path,
                arms,
                synthetic(t, p),
                seed("grid", i),
                n=n,
                prompts=1,
                rank_count=0,
                density=d,
                repeats=i,
            )
            rec["qualified"] = all(v["qualified"] for v in cells)
            if rec["qualified"]:
                times = {a["name"]: a["clock"] for a in cells}
                rec["log_ratio"] = log(times["native"] / times["replay"])
            results.append(rec)
            save(out / "grid.json", results)


POLICIES = {
    "search": (2, 0, False),
    "discover4": (4, 0, False),
    "discover8": (8, 0, False),
    "validate": (2, 4, False),
    "validate8": (2, 8, False),
    "two-donors": (2, 0, True),
}


def allocation(model, tracer, out, arms, groups):
    # Same candidate order across backends within each policy. Each backend may
    # tune its own allocation on development groups before any test readout.
    records = []
    for policy, (prompts, rerank, donors) in POLICIES.items():
        for i in range(3):
            report = evaluate(
                model,
                tracer,
                out / f"pilot-{policy}-{i}",
                arms,
                groups["dev"][i + 2],
                seed("pilot", i),
                prompts=prompts,
                rank_count=2,
                n=8192,
                deadline=90,
                rerank=rerank,
                test_size=24,
                repeats=i,
                donors=donors,
            )
            for r in report:
                records.append(dict(policy=policy, **r))
    winners = {}
    for name in arms:
        options = {}
        for policy in POLICIES:
            cells = [r for r in records if r["name"] == name and r["policy"] == policy]
            if len(cells) == 3 and all(r["qualified"] for r in cells):
                options[policy] = (
                    sum(r["agreement"] for r in cells),
                    -sum(r["clock"] for r in cells),
                )
        if options:
            winners[name] = max(options, key=options.get)
    save(out / "frozen_policies.json", winners)
    if set(winners) != set(arms):
        return "no eligible paired policies"
    # First compare the two frozen allocations. Same-policy requests are paired
    # in a common audit. A different policy gets its own native replay.
    for j in range(3):
        for i, g in enumerate(groups["test"]):
            key = seed("fresh-templates", i, j)
            chosen = list(dict.fromkeys(winners.values()))
            if j == 0 and "search" not in chosen:
                chosen.append("search")
            if (i + j) % 2:
                chosen.reverse()
            for pol in chosen:
                prompts, rerank, donors = POLICIES[pol]
                pair = {
                    name: arm
                    for name, arm in arms.items()
                    if j == 0 or winners[name] == pol
                }
                evaluate(
                    model,
                    tracer,
                    out / f"hold-{i:02}-{j}-{pol}",
                    pair,
                    g,
                    key,
                    prompts=prompts,
                    rank_count=2,
                    n=8192,
                    deadline=90,
                    rerank=rerank,
                    test_size=24,
                    repeats=i + j,
                    donors=donors,
                )
    for i, g in enumerate(groups["color_test"]):
        evaluate(
            model,
            tracer,
            out / f"transfer-{i}",
            arms,
            g,
            seed("color", i),
            prompts=4,
            rank_count=2,
            n=8192,
            deadline=90,
            rerank=4,
            test_size=24,
            repeats=i,
        )
    return "closed"


def ids_for(phase, prof):
    if phase == "baseline":
        return prof
    return {
        k: prof[k]
        for k in (
            "graph-1",
            "native-8",
            "graph-8",
            "sight-graph-1",
            "replay-32",
            "replay-128",
        )
    }


def run_trials(model, tracer, folder, groups, phase):
    boundary(model, groups["dev"][0], folder)
    profiles = ids_for(phase, candidates())
    if phase == "pilot":
        profiles = {
            k: a
            for k, a in profiles.items()
            if k in ["native-8", "graph-1", "sight-graph-1", "replay-32"]
        }
    dev = []
    for i in range(1 if phase == "pilot" else 2):
        dev.append(
            evaluate(
                model,
                tracer,
                folder / f"dev-{i}",
                profiles,
                groups["dev"][i],
                seed("development", i),
                n=32 if phase == "pilot" else 128,
                repeats=i,
            )
        )
    chosen = pick(profiles, dev)
    save(folder / "profiles.json", chosen)
    if phase == "pilot":
        return (
            "closed"
            if all(
                v["qualified"]
                for v in dev[0]
                if v["name"] in ("graph-1", "replay-32", "sight-graph-1")
            )
            else "pilot failure"
        )
    if "replay" not in chosen or "native" not in chosen:
        return "development gate missed"
    frozen = {v: profiles[v] for v in chosen.values()}
    pair = {"native": profiles[chosen["native"]], "replay": profiles[chosen["replay"]]}
    if phase in ("baseline", "architecture"):
        for task in ["dev", "color_dev"]:
            for j in range(2):
                g = groups[task][(6 if task == "dev" else 2) + j]
                # Natural timing groups are separate from the discovery allocation test.
                for k in range(5 if j == 0 and phase == "baseline" else 1):
                    evaluate(
                        model,
                        tracer,
                        folder / f"fixed-{task}-{j}-{k}",
                        frozen,
                        g,
                        seed("fixed", task, j),
                        n=256,
                        repeats=j + k,
                        test_size=4,
                    )
        if phase == "baseline":
            ablation(model, tracer, folder, pair, groups)
            from profile_cost import profile_once

            profile_once(folder, model, tracer, pair, groups["dev"][0])
    elif phase == "scale":
        scaling(model, tracer, folder, pair)
    elif phase == "allocate":
        if "sight" not in chosen:
            return "NNsight development gate missed"
        return allocation(
            model,
            tracer,
            folder,
            {"nnsight": profiles[chosen["sight"]], "replay": pair["replay"]},
            groups,
        )
    return "closed"


def main():
    import fcntl
    import importlib.metadata

    import transformers
    from nnsight import NNsight
    from transformers import AutoModelForCausalLM

    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument(
        "phase", choices=("pilot", "baseline", "architecture", "scale", "allocate")
    )
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--dtype", default="float32", choices=("float32", "bfloat16", "float16")
    )
    args = ap.parse_args()
    start = time.time()
    config = json.loads((BASE / "models.json").read_bytes())[args.model]
    lock = (BASE / ".gpu.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    isolated()
    bind_owner()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(88213)
    np.random.seed(3721)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    receipt = {
        "start": start,
        "model": config,
        "phase": args.phase,
        "dtype": args.dtype,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "nnsight": importlib.metadata.version("nnsight"),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_owner": _gpu_owner,
        "worker_pid": os.getpid(),
        "input_sha256": digest(args.inputs),
        "source": {p.name: digest(p) for p in sorted(BASE.glob("*.py"))},
        "state": "loading",
    }
    save(out / "status.json", receipt)
    try:
        groups = json.loads(args.inputs.read_bytes())
        model = (
            AutoModelForCausalLM.from_pretrained(
                str(args.weights),
                dtype=getattr(torch, args.dtype),
                attn_implementation="eager",
                local_files_only=True,
                device_map={"": "cuda:0"},
                use_safetensors=True,
                trust_remote_code=False,
            )
            .eval()
            .requires_grad_(False)
        )
        check(model.config.model_type == config["kind"], "Architecture mismatch")
        check(
            sum(p.numel() for p in model.parameters()) == config["weights"],
            "Parameter count mismatch",
        )
        tracer = NNsight(layout(model)[0])
        receipt.update(load_seconds=time.time() - start, state="running")
        save(out / "status.json", receipt)
        with torch.no_grad():
            result = run_trials(model, tracer, out, groups, args.phase)
        receipt.update(state=result)
    except BaseException as exc:
        receipt.update(state="failed", error=f"{type(exc).__name__}: {str(exc)[:500]}")
        raise
    finally:
        save(out / "status.json", dict(receipt, seconds=time.time() - start))
    if receipt["state"] != "closed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
