"""Reported denominators are all attempts. No partial-group estimates."""

import numpy as np

from design import TOL, check, seed
from plan import CYCLE, DRAWS, METHODS, POLICY, REPEATS


def effects_study(rows, config, tag):
    check(
        len(rows) == 24 and all(set(g) == set(METHODS) for g in rows), "missing report"
    )
    ix = np.random.default_rng(seed("report-bootstrap", tag)).integers(
        0, 24, (DRAWS, 24)
    )

    def interval(x):
        x = np.array(x, float)
        v = x[ix].mean(1)
        return {
            "mean": float(x.mean()),
            "lo95": float(np.quantile(v, 0.05)),
            "ci": np.quantile(v, [0.025, 0.975]).tolist(),
        }

    result = {
        "n": 24,
        "fixed32": config["fix32"],
        "budget": config["budget"],
        "methods": {},
        "comparisons": {},
    }
    ok = {}
    clocks = {}
    for m in METHODS:
        r = [g[m] for g in rows]
        valid = np.array([x["compatible"] for x in r], int)
        costs = np.array([x["total"] for x in r])
        check(np.isfinite(costs).all() and min(costs) > 0, "time")
        ok[m] = valid
        clocks[m] = costs
        out = {
            f: sum(int(x[f]) for x in r)
            for f in (
                "top10",
                "same_winner",
                "bank_ok",
                "same_sites",
                "checked_effects",
                "direction",
                "compatible",
                "resources",
                "bound_exceeded",
                "changed_tokens",
            )
        }
        out.update(
            {
                k: float(np.mean([x[k] for x in r]))
                for k in (
                    "k",
                    "search",
                    "production",
                    "reference",
                    "intervention",
                    "verification",
                    "total",
                )
            }
        )
        out.update(
            count_by_budget=int(valid[costs.cumsum() <= config["budget"]].sum()),
            rate_per_hour=float(3600 * valid.sum() / costs.sum()),
            peak=int(max(x["peak"] for x in r)),
        )
        out["sensitivity"] = {
            str(v): sum(
                bool(
                    x["resources"]
                    and x["checked_effects"]
                    and max(map(abs, x["gap"])) <= v
                )
                for x in r
            )
            for v in [TOL, 0.01, 0.05]
        }
        for key in ("estimate", "gap", "gold"):
            out[key] = [interval([x[key][j] for x in r]) for j in [0, 1]]
        out["mean_abs_gap"] = [
            float(np.mean([abs(x["gap"][j]) for x in r])) for j in [0, 1]
        ]
        out["max_prompt_error"] = float(max(x["max_prompt_error"] for x in r))
        result["methods"][m] = out

    def rate(method):
        return 3600 * ok[method][ix].sum(1) / clocks[method][ix].sum(1)

    base = rate("replay")
    for m in METHODS:
        if m == "replay":
            continue
        z = base - rate(m)
        result["comparisons"][m] = {
            "extra_per_hour": result["methods"]["replay"]["rate_per_hour"]
            - result["methods"][m]["rate_per_hour"],
            "lo95": float(np.quantile(z, 0.05)),
            "ci": np.quantile(z, [0.025, 0.975]).tolist(),
            "time_saved": interval(clocks[m] - clocks["replay"]),
            "production_saved": interval(
                [r[m]["production"] - r["replay"]["production"] for r in rows]
            ),
            "search_saved": interval(
                [r[m]["search"] - r["replay"]["search"] for r in rows]
            ),
        }
    result["positive"] = sum(g["native"]["positive"] for g in rows)
    result["coverage"] = all(
        v["resources"] == v["checked_effects"] == 24 for v in result["methods"].values()
    )
    r = result["methods"]["replay"]
    result["joint"] = bool(
        result["coverage"]
        and result["positive"] >= 58
        and r["compatible"] == r["top10"] == r["bank_ok"] == 24
        and all(
            result["comparisons"][m]["lo95"] > 0 for m in [config["fix32"], "native"]
        )
    )
    result["beats_all"] = bool(
        result["joint"] and all(v["lo95"] > 0 for v in result["comparisons"].values())
    )
    return result


def factor_study(cells):
    check(len(cells) == 18 * REPEATS, "factor missing")
    out = []
    for t in (32, 96, 192):
        for p in (0.0, 0.5, 0.875):
            for d in (0.2, 0.6):
                cases = [a for s, a in cells if s["shape"] == [t, d, p]]
                check(len(cases) == REPEATS, "repeats")
                metrics = {}
                for m in ("native", "raw", "fix32", "replay"):
                    costs = [c[m]["production"] for c in cases]
                    metrics[m] = {
                        "seconds": float(np.mean(costs)),
                        "spread": [float(min(costs)), float(max(costs))],
                        "repeat_abs_gap": float(
                            np.abs(np.diff(np.reshape(costs, (-1, 2)), axis=1)).mean()
                        ),
                        "top10": sum(c[m]["top10"] for c in cases),
                        "bank": sum(c[m]["bank_ok"] for c in cases),
                        "resources": sum(c[m]["resources"] for c in cases),
                    }
                out.append({"length": t, "prefix": p, "density": d, "methods": metrics})

    def gap(t, p, d, m):
        return np.asarray(
            [
                v[m]["production"] - v["replay"]["production"]
                for spec, v in cells
                if spec["shape"] == [t, d, p]
            ]
        )

    contrasts = []
    for m in ("native", "raw", "fix32"):
        for d in (0.2, 0.6):
            for t in (32, 96, 192):
                shifts = gap(t, 0.875, d, m) - gap(t, 0.0, d, m)
                contrasts.append(
                    {
                        "method": m,
                        "contrast": "prefix",
                        "fixed_length": t,
                        "density": d,
                        "extra_seconds_saved": float(shifts.mean()),
                        "by_content": shifts.reshape(-1, 2).mean(1).tolist(),
                    }
                )
            for p in (0.0, 0.5, 0.875):
                shifts = gap(192, p, d, m) - gap(32, p, d, m)
                contrasts.append(
                    {
                        "method": m,
                        "contrast": "length",
                        "fixed_prefix": p,
                        "density": d,
                        "extra_seconds_saved": float(shifts.mean()),
                        "by_content": shifts.reshape(-1, 2).mean(1).tolist(),
                    }
                )
    return {"cells": out, "paired_contrasts": contrasts}


def policy_study(cells, cal, setup):
    check(len(cells) == CYCLE * 12 and len(cal) == 34, "missing grid")
    out = {}
    for method in POLICY:
        cfg = method in ("learned", "batch-policy")
        tune = [
            q
            for q in cal
            if cfg and (method == "learned" or not q["method"].startswith("replay"))
        ]
        # Each calibrated policy pays for its own calibration and the entire independent
        # check on every calibration bank. Fixed rules do not train a model.
        overhead = sum(q["seconds"] for q in tune) + setup[method] if cfg else 0.0
        out[method] = {
            "calibration": overhead,
            "calibration_failures": sum(not q["ok"] for q in tune),
            "total": overhead,
            "passed": 0,
            "route_counts": {},
            "sweeps": [],
        }
        obj = out[method]
        for rep in range(CYCLE):
            records = [r[method] for spec, r in cells if spec["rep"] == rep]
            check(len(records) == 12, "incomplete sweep")
            for x in records:
                obj["total"] += x["production"]
                obj["passed"] += int(x["ok"])
                routes = obj["route_counts"]
                routes[x["method"]] = routes.get(x["method"], 0) + 1
            obj["sweeps"].append({"passed": obj["passed"], "spent": obj["total"]})
    for learned in ("learned", "batch-policy"):
        r = out[learned]
        r["qualified_crossover"] = {}
        for other in POLICY:
            if other == learned:
                continue
            x = out[other]
            good = [
                a["passed"] == b["passed"] == 12 * i and a["spent"] < b["spent"]
                for i, (a, b) in enumerate(
                    zip(r["sweeps"], x["sweeps"], strict=True), 1
                )
            ]
            r["qualified_crossover"][other] = next(
                (i + 1 for i in range(len(good)) if all(good[i:])), None
            )
    return out
