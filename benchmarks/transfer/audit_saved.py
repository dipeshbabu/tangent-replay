"""Retrospective checks of the saved Phi-2 studies. No model loads or new prompts.

Run with Python 3.11+, NumPy and SciPy. Redirect stdout to a new JSON file.
Requires local Phi-2 evaluation archives under artifacts/.
"""

import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

DATA = Path(__file__).resolve().parents[2] / "artifacts"
EPS = [1e-5, 1e-4, 1e-3, 1e-2]
STUDIES = {
    "D": "phi2_budget_rtx_v1",
    "G": "phi2_fidelity_superiority_v1",
    "H": "phi2_selection_rerank_v1",
    "K": "phi2_arc_fidelity_v1",
}
ARM = ["NNsight", "Replay"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def arrays(root, audit, wanted):
    (archive,) = root.glob("*.tar.gz")
    with archive.open("rb") as stream:
        require(
            hashlib.file_digest(stream, "sha256").hexdigest()
            == audit["transfer_sha256"],
            "Archive does not match audit",
        )
    found = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.name not in wanted:
                continue
            require(member.isfile() and member.name not in found, member.name)
            with np.load(
                io.BytesIO(tar.extractfile(member).read()), allow_pickle=False
            ) as z:
                found[member.name] = {
                    k: z[k]
                    for k in ("masks", "targets", "canonical", "values", "discovery")
                    if k in z
                }
    require(found.keys() == wanted, "Missing comparison files")
    return found


def order(loss):
    return np.argsort(loss, kind="stable")


def compare(x, y):
    a, b = order(x), order(y)
    require(len(a) == len(b) >= 100, "Unequal banks or fewer than 100 proposals")
    rho = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    require(np.isfinite(rho), "Degenerate scores")
    return {
        "same": bool(a[0] == b[0]),
        "rho": rho,
        "top10": len(set(a[:10]) & set(b[:10])),
        "top100": len(set(a[:100]) & set(b[:100])),
    }


def inspect(ref, a, b, counts):
    masks = ref["masks"]
    target = ref["targets"].astype(np.float64)[:, None]
    canonical = ref["canonical"].astype(np.float64)
    n = min(counts)
    require(
        canonical.shape == (2, max(counts)) and masks.shape == (max(counts), 1056),
        "Unexpected dimensions",
    )
    require(
        np.unique(np.packbits(masks, axis=1), axis=0).shape[0] == len(masks),
        "Duplicate mask",
    )
    residual = canonical - target
    squared = residual[:, :n] ** 2
    selection = squared.mean(axis=0)
    i, j = np.argmin(squared, axis=1)
    union = np.count_nonzero(masks[i] | masks[j])
    record = {
        "common_masks": n,
        "prompt": compare(*squared),
        "mask_jaccard": float(np.count_nonzero(masks[i] & masks[j]) / union),
        "native_prompt_winners": [int(i), int(j)],
        "common_winner": int(selection.argmin()),
    }
    actual = []
    for arm, bank, count in zip(ARM, [a, b], counts, strict=True):
        value = bank["values" if "values" in bank else "discovery"].astype(np.float64)
        require(np.array_equal(bank["masks"], masks[:count]), "Mask order mismatch")
        require(np.array_equal(bank["targets"], target[:, 0]), "Targets differ")
        require(
            value.shape == (2, count) and np.isfinite(value).all(), "Bad observations"
        )
        max_error = float(np.max(abs(value - canonical[:, :count])))
        require(max_error <= 1e-4, "Numerical qualification failed")
        loss = ((value - target) ** 2).mean(axis=0)
        native_loss = (residual[:, :count] ** 2).mean(axis=0)
        record[arm] = {
            "masks": count,
            "error": max_error,
            "versus_native": compare(loss, native_loss),
            "winner": int(loss.argmin()),
        }
        actual.append(loss[:n])
    record["backends_common"] = compare(*actual)
    record["common_winners"] = [int(x.argmin()) for x in actual]
    # Sensitivity only. Every contrast varies by at most eps, targets are fixed.
    # A candidate whose lower loss exceeds another's upper loss cannot be optimal.
    # These are hypothetical perturbations of native reference contrasts, not a
    # claim that an unseen FP32 implementation obeys any uniform error bound.
    mag = abs(residual[:, :n])
    record["possible"] = {}
    for eps in EPS:
        low = (np.maximum(mag - eps, 0) ** 2).mean(axis=0)
        high = ((mag + eps) ** 2).mean(axis=0)
        record["possible"][str(eps)] = int(np.count_nonzero(low <= high.min()))
    return record


def summarize(rows):
    result = {
        "groups": len(rows),
        "shared_masks": sum(x["common_masks"] for x in rows),
        "median_jaccard": float(np.median([x["mask_jaccard"] for x in rows])),
    }
    for k in ("prompt", "backends_common"):
        result[k] = dict(
            same=sum(x[k]["same"] for x in rows),
            **{
                f"median_{m}": float(np.median([x[k][m] for x in rows]))
                for m in ("rho", "top10", "top100")
            },
        )
    for arm in ARM:
        result[arm] = {
            "max_error": max(x[arm]["error"] for x in rows),
            "own_prefix_winner_matches": sum(
                x[arm]["versus_native"]["same"] for x in rows
            ),
            "min_top100": min(x[arm]["versus_native"]["top100"] for x in rows),
        }
    result["unique_under_hypothetical_error"] = {
        str(e): sum(x["possible"][str(e)] == 1 for x in rows) for e in EPS
    }
    return result


def rank_audits():
    results = {}
    p = DATA / "phi2_rtx_independent_v1"
    audit = read(p / "run03_audit.json")
    require(audit["state"] == "complete", "Incomplete fixed work")
    for key in ("C-ioi", "C-colors", "D", "G"):
        fixed = key.startswith("C")
        if fixed:
            groups = audit["cases"][key[2:]]["groups"]
            prefix = f"run03/{key[2:]}-"
            suffix = ("-reference", "-0-0", "-0-1")
        else:
            p = DATA / STUDIES[key]
            audit = read(p / "audit.json")
            groups = audit["groups"]
            prefix = "results/group-"
            suffix = ("-reference", "-arm-0", "-arm-1")
        require(
            sorted(g["group"] for g in groups) == list(range(8 if fixed else 18)), key
        )
        names = [
            [
                prefix
                + (str(g["group"]) if fixed else f"{g['group']:02d}")
                + s
                + ".npz"
                for s in suffix
            ]
            for g in groups
        ]
        banks = arrays(p, audit, {k for files in names for k in files})
        rows = []
        for g, files in zip(groups, names, strict=True):
            arms = g["cells" if fixed else "arms"]
            require(
                len(arms) == 2 and all(a["qualified"] for a in arms),
                "Unqualified group",
            )
            counts = [1024, 1024] if fixed else [a["count"] for a in arms]
            r = inspect(*(banks[f] for f in files), counts)
            if "same_selected_mask" in g:
                require(
                    (r["NNsight"]["winner"] == r["Replay"]["winner"])
                    == g["same_selected_mask"],
                    "Winner mismatch",
                )
            rows.append(dict(group=g["group"], **r))
        results[key] = {
            "summary": summarize(rows),
            "data": rows,
            "source_sha256": audit["transfer_sha256"],
        }
    return results


def deadline_summary():
    rng = np.random.default_rng(2027127)
    out = {}
    for label, study in STUDIES.items():
        path = (
            DATA / study / ("independent_audit.json" if label == "K" else "audit.json")
        )
        audit = read(path)
        gs = audit["groups"]
        require(
            len(gs) == (18 if label in ("D", "G") else 20)
            and sorted(g["group"] for g in gs) == list(range(len(gs))),
            "Incomplete groups",
        )
        require(
            all(
                len(g["arms"]) == 2 and all(r["qualified"] for r in g["arms"])
                for g in gs
            ),
            "Failed request",
        )

        def matrix(field, groups=gs):
            return np.array(
                [[r[field] for r in g["arms"]] for g in groups], dtype=float
            )

        times = matrix("seconds")
        counts = matrix("count")
        fidelity = (
            matrix("fidelity") if label in ("D", "G") else matrix("agreement") / 12
        )
        # Preserve both members of each template cluster and length balance on ARC.
        if label == "K":
            strata = [
                np.where(np.array([g["stratum"] for g in gs]) == s)[0]
                for s in ["short", "long"]
            ]
            require(
                [len(ix) for ix in strata] == [10, 10], "ARC stratification mismatch"
            )
            draw = np.concatenate(
                [rng.choice(ix, (50000, len(ix))) for ix in strata], axis=1
            )
        else:
            tpl = np.array([g["template"] for g in gs])
            ids = np.array([np.flatnonzero(tpl == k) for k in np.unique(tpl)])
            require(ids.shape == (len(gs) // 2, 2), "Template sizes differ")
            draw = ids[rng.integers(len(ids), size=(50000, len(ids)))].reshape(
                50000, -1
            )
        sample = fidelity[draw].mean(axis=1)
        reported = audit["paired_inference" if label == "D" else "inference"]
        lower = reported[
            {
                "D": "fidelity_difference_lower_95",
                "G": "one_sided_lower_95",
                "H": "one_sided_lower_95",
                "K": "fidelity_one_sided_lower_95",
            }[label]
        ]
        ratio = counts[:, 1].sum() / counts[:, 0].sum()
        expected_counts = reported[
            {
                "D": "qualified_counts",
                "G": "qualified_counts",
                "H": "qualified_mask_counts",
                "K": "qualified_masks",
            }[label]
        ]
        require(
            np.array_equal(counts.sum(axis=0), expected_counts),
            "Count disagrees with audit",
        )
        if label == "D":
            expected_fidelity = reported["fidelity"]
        elif label == "G":
            expected_fidelity = reported["heldout_agreement"]
        else:
            expected_fidelity = (
                np.array(
                    reported[
                        "agreement_counts" if label == "H" else "agreed_with_full_model"
                    ]
                )
                / reported["heldout_prompts"]
            )
        require(
            np.allclose(fidelity.mean(axis=0), expected_fidelity, atol=1e-12, rtol=0),
            "Agreement mismatch",
        )
        out[label] = {
            "groups": len(gs),
            "units": draw.shape[1] // 2 if label != "K" else len(gs),
            "masks": counts.sum(axis=0).astype(int).tolist(),
            "ratio": ratio,
            "throughput_ratio": ratio * times[:, 0].sum() / times[:, 1].sum(),
            "agreement": fidelity.mean(axis=0).tolist(),
            "agreement_percentile_interval_95": np.quantile(
                sample, [0.025, 0.975], axis=0
            ).T.tolist(),
            "reported_difference_lower_95": lower,
            "margin_only": {str(x): lower >= -x / 100 for x in [1, 2, 5, 10]},
            "combined_request_seconds": float(times.sum()),
            "shared_audit_seconds": sum(g["audit_seconds"] for g in gs),
            "median_request": np.median(times, axis=0).tolist(),
            "p95_request": np.quantile(times, 0.95, axis=0).tolist(),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            {"ranks": rank_audits(), "deadlines": deadline_summary()},
            indent=2,
            allow_nan=False,
        )
    )
