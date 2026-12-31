"""Model-free preflight tests for selection, interventions, controls and scheduling."""

import unittest

import numpy as np

from audit import bank_regen, scorecheck
from design import (
    DEV,
    LAYOUT,
    ORDER,
    choose,
    effects,
    groups,
    interventions,
    methods,
    rank,
)
from report import interval
from schedule import GIB, calibration, candidates, decide, fit, grid, uniform


class Checks(unittest.TestCase):
    def test_alignment(self):
        g, h = map(groups, LAYOUT)
        for a, b in zip(g, h, strict=True):
            for role in ["discovery", "test"]:
                self.assertEqual([r["id"] for r in a[role]], [r["id"] for r in b[role]])
        self.assertEqual(sum(len(v["test"]) for v in g if not v["dev"]), 192)

    def test_counterbalance(self):
        for task in ("arc", "agreement"):
            rows = [
                g
                for g in groups(next(iter(LAYOUT)))
                if not g["dev"] and g["task"] == task
            ]
            self.assertEqual(len(rows), 24)
            for m in ORDER:
                self.assertIn(sum(methods(g)[0] == m for g in rows), [4, 5])

    def test_controls(self):
        for dims in LAYOUT.values():
            l, h = dims
            m = bank_regen(np.arange(l * (h + 1)), 256, 0.2, 9991)
            bank, s = interventions(
                m,
                {"reference": np.arange(256), "raw": np.arange(256)[::-1]},
                dims,
                "test",
            )
            self.assertTrue(bank[s["full"]].all())
            self.assertFalse(bank[s["donor"]].any())
            for entry in list(s["sets"].values()) + list(s["units"].values()):
                a, b = entry["real"]
                self.assertTrue(np.all(bank[a] == ~bank[b]))
                for x, y in entry["matched"]:
                    self.assertTrue(np.all(bank[x] == ~bank[y]))
                    for band in np.array_split(np.arange(l), 4):
                        keep = bank[b].reshape(l, h + 1)[band]
                        other = bank[y].reshape(l, h + 1)[band]
                        self.assertEqual(keep[:, :-1].sum(), other[:, :-1].sum())
                        self.assertEqual(keep[:, -1].sum(), other[:, -1].sum())

    def test_directions(self):
        order = {"reference": np.arange(10)}
        masks = np.zeros((10, 24), bool)
        masks[:, 1] = 1
        b, s = interventions(masks, order, (4, 5), "demo")
        values = (3 * b[:, 1].astype(float))[None, :]
        q = effects(values, s)["units"]["1"]
        self.assertEqual(q["net"], [3.0, 3.0])

    def test_selection(self):
        dev = {
            k: {
                "resources": True,
                "bank_ok": True,
                "top10": True,
                "maxerr": 0.01,
                "seconds": 4.0,
            }
            for k in DEV
        }
        dev["eager64"]["seconds"] = 1.0
        dev["replay128"]["seconds"] = 2.0
        selected = choose([dev] * 4)
        self.assertEqual(selected["batch"], "eager64")
        self.assertEqual(selected["replay"], "replay128")
        self.assertRaises(ValueError, choose, [dev] * 3)

    def test_grid(self):
        self.assertEqual(len(list(grid())), 24)
        rows = []
        for _tag, row, d, p in calibration():
            for m in candidates(len(row["x"])):
                rows.append(
                    {
                        "shape": [len(row["x"]), d, p],
                        "method": m,
                        "ok": True,
                        "peak": 11 * GIB,
                        "seconds": 1.0 if m == "replay32" else 2.0,
                    }
                )
        model = fit(rows)
        self.assertEqual(decide("learned", model, 128, 0.2, 0.25, 20 * GIB), "replay32")
        self.assertEqual(decide("learned", model, 1024, 0.2, 0.25, 20 * GIB), "native")
        self.assertNotEqual(
            decide("batch-policy", model, 128, 0.2, 0.25, 20 * GIB), "replay32"
        )
        self.assertRaises(
            ValueError, decide, "learned", model, 128, 0.2, 0.25, 10 * GIB
        )
        self.assertTrue(
            np.array_equal(uniform(476, 0.2, "grid"), uniform(476, 0.2, "grid"))
        )

    def test_adaptive(self):
        rng = np.random.default_rng(86419)
        q = np.arange(128)[None, :] * 0.01
        z = q + rng.uniform(-0.1, 0.1, q.shape)
        t = np.zeros(1)
        first = np.sort(rank(z, t)[:16])
        last = np.sort((q[:, first] ** 2).mean(0))[9]
        candidates = np.union1d(
            first, np.flatnonzero(np.maximum(abs(z) - 0.1, 0).ravel() ** 2 <= last)
        )
        b = uniform(476, 0.2, "adaptive")
        ref = {
            "masks": np.repeat(b, 2, axis=0),
            "targets": t,
            "truth": q,
            "v0": np.ones((1, 4)),
        }
        a = {
            "masks": ref["masks"],
            "targets": t,
            "values": z,
            "winner": 0,
            "chosen_vectors": ref["v0"],
            "shortlist": candidates,
            "rescored": q[:, candidates],
        }
        _, score = scorecheck(a, ref, "adaptive", 0.1)
        self.assertTrue(score["top10"])
        self.assertFalse(score["bank_ok"])
        a.update(shortlist=candidates[:-1], rescored=q[:, candidates[:-1]])
        self.assertRaises(ValueError, scorecheck, a, ref, "adaptive", 0.1)

    def test_unconditional_ties(self):
        v = interval(np.zeros(24), np.tile(np.arange(24), (32, 1)))
        self.assertEqual(v["ties"], 24)
        self.assertEqual(v["lo95"], 0.0)


if __name__ == "__main__":
    unittest.main()
