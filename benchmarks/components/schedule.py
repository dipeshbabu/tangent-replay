"""Hardware-calibrated scheduler and paired held-out comparison."""

import math

import numpy as np

from design import LAYOUT, check, grid, read, save, seed, sha

GIB = 2**30
POLICIES = ["single", "length", "batch-policy", "learned"]


def calibration():
    for i, t in enumerate([64, 128, 256, 512]):
        for j, (rho, q) in enumerate([(0.1, 0.75), (0.65, 0.0)]):
            tag = f"cal-{i}-{j}"
            x = np.random.default_rng(seed(tag)).integers(200, 5000, size=t).tolist()
            donor = x.copy()
            donor[round(q * t)] += 1
            yield tag, {"x": x, "d": donor, "a": 212, "b": 120}, rho, q


def candidates(t):
    return ["native", "replay32"] + (
        ["eager8", "graph8", "eager32"] if t <= 256 else []
    )


def features(t, d, p):
    return [1.0, math.log2(t / 128), d, p, d * p, d * math.log2(t / 128)]


def fit(rows):
    models = {}
    for name in candidates(64):
        usable = [v for v in rows if v["method"] == name]
        if not usable or any(not r["ok"] for r in usable):
            continue
        x = np.array([features(*r["shape"]) for r in usable])
        y = np.log([r["seconds"] for r in usable])
        coef = np.linalg.solve(x.T @ x + np.diag([0] + [0.2] * 5), x.T @ y)
        limits = []
        for t in sorted({r["shape"][0] for r in usable}):
            peak = max(r["peak"] for r in usable if r["shape"][0] <= t)
            limits.append([t, math.ceil(1.15 * peak)])
        models[name] = {"coef": coef.tolist(), "limits": limits}
    check("native" in models, "native did not qualify in calibration")
    return models


def decide(rule, model, t, d, q, capacity):
    if rule == "single" or t > 512:
        return "native"
    admitted = {}
    for name, m in model.items():
        if rule == "batch-policy" and name.startswith("replay"):
            continue
        estimate = next((b for length, b in m["limits"] if t <= length), None)
        if estimate is not None and estimate <= capacity:
            admitted[name] = sum(
                a * b for a, b in zip(features(t, d, q), m["coef"], strict=True)
            )
    check("native" in admitted, "insufficient native headroom")
    if rule == "length":
        return "replay32" if t <= 256 and "replay32" in admitted else "native"
    return min(admitted, key=lambda tag: (admitted[tag], tag))


def audit_grid(p, tag, t, d, q, methods, model, bank):
    from audit import load, scorecheck

    x = read(p / "case.json")
    check(
        x["id"] == tag and x["order"] == methods and x["shape"] == [t, d, q],
        "grid mismatch",
    )
    ref = load(p / "reference.npz")
    check(np.array_equal(ref["masks"], bank), "grid masks changed")
    ans = []
    for i, rule in enumerate(methods):
        a = load(p / f"arm-{i}.npz")
        meta = read(p / f"arm-{i}.json")
        c = meta["clock"]
        expected = (
            decide(rule, model, t, d, q, meta["capacity"])
            if tag.startswith("grid")
            else rule
        )
        check(meta["selected"] == expected and meta["rule"] == rule, "routing")
        check(
            c["seconds"] > 0
            and c["checked"] == 1
            and c["masks"] == 64
            and c["peak_reserved"] >= c["peak_allocated"] > 0,
            "timing",
        )
        _, row = scorecheck(a, ref, expected, 0.0)
        ans.append(
            {
                "rule": rule,
                "method": expected,
                "shape": [t, d, q],
                "seconds": c["seconds"],
                "peak": c["peak_reserved"],
                "ok": row["bank_ok"]
                and row["top10"]
                and c["restoration"] <= 16 * 2**20,
            }
        )
    return ans


def uniform(width, d, tag):
    rng = np.random.default_rng(seed(tag, "random"))
    out = np.zeros((64, width), bool)
    for v in out:
        v[rng.choice(width, max(1, round(width * d)), replace=False)] = True
    check(len(np.unique(out, axis=0)) == 64, "uniform collision")
    return out


def execute(model, model_name, folder, guard):
    import torch

    from run_cases import timed
    from work import native, release, target

    fitted = {}  # Unused in calibration. Fit only after all eight measurements.
    cal = []
    L, H = LAYOUT[model_name]
    for j, (tag, row, d, q) in enumerate([*calibration(), *grid()]):
        guard()
        t = len(row["x"])
        if j == 8:
            fitted = fit(cal)
            save(folder / "calibration.json", fitted)
        testing = tag.startswith("grid")
        what = list(POLICIES) if testing else candidates(t)
        shift = j % len(what)
        what = what[shift:] + what[:shift]
        path = folder / tag
        path.mkdir()
        bank = uniform(L * (H + 1), d, tag)
        save(path / "case.json", {"id": tag, "shape": [t, d, q], "order": what})
        arrays = []
        for i, rule in enumerate(what):
            guard()
            capture = {}

            def route(
                rule=rule,
                t=t,
                d=d,
                q=q,
                capture=capture,
                testing=testing,
                fitted=fitted,
            ):
                free, total = torch.cuda.mem_get_info()
                cap = min(
                    total - 2 * GIB, free + torch.cuda.memory_reserved() - 2 * GIB
                )
                capture["capacity"] = cap
                return decide(rule, fitted, t, d, q, cap) if testing else rule

            picked, a, clock = timed(model, rule, None, [row], bank, route)
            save(
                path / f"arm-{i}.json",
                {
                    "selected": picked,
                    "rule": rule,
                    "clock": clock,
                    "capacity": capture["capacity"],
                },
            )
            np.savez_compressed(path / f"arm-{i}.npz", **a)
            arrays.append(a)
        with torch.no_grad():
            truth = native(model, row, bank, graph=True)[None, :]
            refs = {
                f"v{w}": native(model, row, bank[[w]], full=True)
                for w in {int(a["winner"]) for a in arrays}
            }
            np.savez_compressed(
                path / "reference.npz",
                masks=bank,
                targets=np.array([target(model, row)]),
                truth=truth,
                **refs,
            )
        release(True)
        result = audit_grid(path, tag, t, d, q, what, fitted if testing else {}, bank)
        if not testing:
            cal.extend(result)
        save(path / "seal.json", {p.name: sha(p) for p in path.iterdir()})
        save(path / "review.json", result)
        print("schedule", tag, flush=True)
