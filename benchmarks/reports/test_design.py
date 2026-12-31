"""CPU tests for the frozen plan. Synthetic records are never benchmark observations."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from audit import scorecheck
from campaign import STAGES, model_fit
from design import LAYOUT, save
from plan import (
    FACTOR,
    METHODS,
    POLICY,
    REPEATS,
    bank_for,
    cases,
    estimate,
    groups,
    interventions,
    route,
    selection,
)
from statistics_cpu import effects_study, factor_study, policy_study
from verify import effects, sealed


class Test(unittest.TestCase):
    def test_no_reuse(self):
        q, s = map(groups, LAYOUT)
        self.assertEqual(len(q), 28)
        for a, b in zip(q, s, strict=True):
            for role in ("discovery", "test"):
                self.assertEqual([r["id"] for r in a[role]], [r["id"] for r in b[role]])
        self.assertEqual(
            len({x["question_key"] for g in q for x in g["test"] + g["discovery"]}), 168
        )

    def test_rotation(self):
        for tag in LAYOUT:
            rows = list(cases("reports", tag))[4:]
            for j in range(8):
                self.assertEqual(
                    Counter(c["order"][j] for c in rows), {k: 3 for k in METHODS}
                )
            self.assertEqual(len([s for m, s in STAGES if m == tag]), 4)

    def test_factor(self):
        rows = list(cases("factor", next(iter(LAYOUT))))
        self.assertEqual(len(rows), 18 * REPEATS)
        blocks = {}
        for c in rows:
            t, d, p = c["shape"]
            x = c["row"]["x"]
            a = c["row"]["d"]
            key = c["rep"] // 2
            self.assertEqual([i for i in range(t) if x[i] != a[i]], [int(t * p)])
            self.assertEqual(blocks.setdefault((key, t), x), x)
            self.assertEqual(blocks.setdefault(key, x[-32:]), x[-32:])
            self.assertEqual(blocks.setdefault((key, d), c["bank"]), c["bank"])
        for v in {tuple(c["shape"]) for c in rows}:
            group = [c for c in rows if tuple(c["shape"]) == v]
            for i in range(4):
                self.assertEqual(len({c["order"][i] for c in group}), 4)
        toy = lambda n: {
            "production": n,
            "bank_ok": True,
            "top10": True,
            "resources": True,
        }
        table = factor_study(
            [
                (
                    c,
                    {
                        m: toy(1 if m == "replay" else c["shape"][0] + c["shape"][2])
                        for m in FACTOR
                    },
                )
                for c in rows
            ]
        )
        for z in table["paired_contrasts"]:
            self.assertAlmostEqual(
                z["extra_seconds_saved"], 0.875 if z["contrast"] == "prefix" else 160
            )

    def test_unique_shapes(self):
        for tag, dims in LAYOUT.items():
            for stage in ("policy", "factor"):
                rows = list(cases(stage, tag))
                self.assertEqual(len({c["name"] for c in rows}), len(rows))
                for c in rows:
                    b = bank_for(c, dims)
                    self.assertEqual(len(np.unique(b, axis=0)), 64)
                    self.assertEqual(len(c["row"]["x"]), c["shape"][0])

    def test_choose(self):
        z = {
            "resources": True,
            "verified_error": 0,
            "vector_ok": True,
            "maxerr": 0.25,
            "search": 3,
            "total": 5,
        }
        d = [{m: z.copy() for m in METHODS} for _ in range(4)]
        d[1]["fix32g"]["search"] = 1
        s = selection(d)
        self.assertEqual(s["fix32"], "fix32g")
        self.assertAlmostEqual(s["budget"], 96)
        d[1]["fix32g"]["resources"] = False
        self.assertEqual(selection(d)["fix32"], "fix32e")
        with self.assertRaises(ValueError):
            selection(d[:3])

    def test_shortlist(self):
        # A genuine second-place candidate at position 29 drops out at width 16.
        n = 64
        t = np.zeros(2)
        x = np.tile(np.arange(n, dtype=float), (2, 1))
        r = x.copy()
        r[:, 1] = 28.5
        masks = np.eye(n, dtype=bool)
        a = {
            "masks": masks,
            "values": r,
            "targets": t,
            "winner": np.asarray(0),
            "chosen_vectors": np.zeros((2, 3)),
        }
        ref = {"masks": masks, "truth": x, "targets": t, "v0": a["chosen_vectors"]}
        for m, k in [("fix16", 16), ("fix32e", 32), ("fix32g", 32), ("fix64", 64)]:
            ids = np.sort(np.argsort(r[0])[:k])
            a.update(shortlist=ids, rescored=x[:, ids])
            _order, v = scorecheck(a, ref, m, 0.0)
            self.assertEqual(v["top10"], k >= 32)
            self.assertFalse(v["bank_ok"])
        a["shortlist"] = a["shortlist"][::-1]
        with self.assertRaises(ValueError):
            scorecheck(a, ref, "fix64", 0.0)

    def test_adaptive_ties(self):
        b = np.eye(64, dtype=bool)
        x = np.ones((2, 64))
        r = {"masks": b, "truth": x, "targets": np.zeros(2), "v0": np.ones((2, 4))}
        a = {
            "masks": b,
            "values": x,
            "targets": r["targets"],
            "winner": 0,
            "chosen_vectors": r["v0"],
            "shortlist": np.arange(64),
            "rescored": x,
        }
        self.assertTrue(scorecheck(a, r, "adaptive", 0.0)[1]["top10"])
        with self.assertRaises(ValueError):
            scorecheck(
                dict(a, shortlist=np.arange(16), rescored=x[:, :16]), r, "adaptive", 0.0
            )

    def test_heldout(self):
        b = np.zeros((10, 48), bool)
        b[:8, 2] = True
        o = np.arange(10)
        g = {"test": [{}] * 4, "id": "fixture"}
        site = interventions(b, o, (8, 5), "fixture")
        z = np.zeros((4, 12, 2))
        z[:, 0, 0] = 4
        z[:, 1, 0] = 1
        z[:, 2, 0] = 1
        z[:, 3, 0] = 3
        z[:, 4::2, 0] = 3
        z[:, 5::2, 0] = 1
        a = {
            "sites": site,
            "tokens": np.zeros((4, 12)),
            "answers": z,
            "net": estimate(z),
        }
        self.assertTrue(np.all(effects(a, b, o, (8, 5), g) == 2))
        a["sites"][4, 0] ^= True
        with self.assertRaises(ValueError):
            effects(a, b, o, (8, 5), g)

    def test_route(self):
        cal = []
        for c in list(cases("policy", next(iter(LAYOUT))))[:8]:
            for m in c["order"]:
                cal.append(
                    {
                        "method": m,
                        "seconds": 1
                        if m == "replay32"
                        else 2
                        if m == "native"
                        else 0.1,
                        "peak": 100,
                        "ok": m in ("native", "replay32"),
                        "shape": c["shape"],
                    }
                )
        fit, _overhead = model_fit(cal, 1.0)
        self.assertEqual(set(fit), {"native", "replay32"})
        c = {"shape": [384, 0.2, 0.75]}
        self.assertEqual(
            [route(k, c, None, fit, 1000) for k in POLICY],
            ["native", "native", "native", "replay32"],
        )
        with self.assertRaises(ValueError):
            route("learned", c, None, fit, 1)

    def test_crossover(self):
        rows = list(cases("policy", next(iter(LAYOUT))))[8:]
        data = [
            (
                s,
                {
                    k: {
                        "production": 1 if k == "learned" else 2,
                        "ok": True,
                        "method": "native",
                    }
                    for k in POLICY
                },
            )
            for s in rows
        ]
        cal = [{"method": "native", "seconds": 1, "ok": True} for _ in range(34)]

        def run():
            return policy_study(data, cal, dict(learned=1.0, **{"batch-policy": 1.0}))[
                "learned"
            ]["qualified_crossover"]["length"]

        self.assertEqual(run(), 3)
        data[-1][1]["learned"]["ok"] = False
        self.assertIsNone(run())

    def test_primary(self):
        def build(m):
            a = {
                "top10": True,
                "same_winner": True,
                "bank_ok": True,
                "same_sites": True,
                "checked_effects": True,
                "direction": True,
                "compatible": True,
                "resources": True,
                "bound_exceeded": False,
                "changed_tokens": 0,
                "k": 0,
                "search": 1.0,
                "production": 1 if m == "replay" else 2,
                "reference": 1.0,
                "total": 2 if m == "replay" else 3,
                "intervention": 1.0,
                "verification": 1.0,
                "peak": 1,
                "estimate": [1, 1],
                "gap": [0, 0],
                "gold": [1, 1],
                "positive": 4,
                "max_prompt_error": 0,
            }
            return a

        rows = [{m: build(m) for m in METHODS} for _ in range(24)]
        cfg = {"budget": 25, "fix32": "fix32e"}
        self.assertTrue(effects_study(rows, cfg, "test")["joint"])
        rows[2]["replay"]["compatible"] = False
        r = effects_study(rows, cfg, "test")
        self.assertFalse(r["joint"])
        self.assertEqual(r["methods"]["replay"]["count_by_budget"], 11)
        with self.assertRaises(ValueError):
            effects_study(rows[:-1], cfg, "test")

    def test_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            save(p / "seal.json", {})
            sealed(p)
            (p / "extra").write_bytes(b"x")
            with self.assertRaises(ValueError):
                sealed(p)


if __name__ == "__main__":
    unittest.main()
