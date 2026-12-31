"""Fast CPU-only checks. No weights, network or accelerator."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from audit import audit_arm, audit_case
from design import BASE, MODELS, RESTORE, RUNS, cases, freeze_choice, methods, read
from policy import GIB, decide, grid_cases
from report import paired_decisions, panel
from retrospective import compare


class Protocol(unittest.TestCase):
    def setUp(self):
        self.p = read(BASE / "policy.json")
        self.model = MODELS[0]
        self.g = {"phase": "dev", "test": [], "discovery": [1]}
        self.masks = np.array(
            [np.random.default_rng(i).permutation(40) < 8 for i in range(128)]
        )
        self.values = np.arange(128, dtype=float)[None, :]
        self.ref = {
            "masks": self.masks,
            "targets": np.zeros(1),
            "canonical": self.values,
            "v0": np.ones((1, 4)),
        }
        self.raw = {
            "masks": self.masks,
            "targets": np.zeros(1),
            "values": self.values.copy(),
            "winner": 0,
            "chosen_vectors": np.ones((1, 4)),
        }
        self.item = {
            "profile": "single",
            "decision": None,
            "seconds": 3.0,
            "outer_seconds": 4.0,
            "clock": {
                "masks": 128,
                "checked": 1,
                "setup": 0.5,
                "validation": 0.2,
                "cleanup": 0.2,
                "selection_seconds": 0.1,
                "seconds": 3.0,
                "chunks": [1],
                "overrun": False,
                "reached_cap": False,
                "restoration": 0,
                "peak_allocated": 2,
                "peak_reserved": 3,
                "resident": 1,
                "arm": {"method": "native", "batch": 1, "graph": True},
                "deadline": None,
                "verify_k": 0,
            },
        }

    def review(self):
        return audit_arm(
            self.item, self.raw, self.ref, self.g, self.p, self.model, True
        )

    def test_all_plans(self):
        units = [cases(*r) for r in RUNS]
        self.assertEqual(list(map(len, units)), [64, 88, 60])
        for group, partner in zip(units[0], units[1]):
            self.assertEqual(group["id"], partner["id"])
            for role in ["discovery", "test"]:
                self.assertEqual(
                    [r["id"] for r in group[role]], [r["id"] for r in partner[role]]
                )

    def test_rotations(self):
        settings = {"checked": "check-graph8", "batch": "batch8", "replay": "replay32"}
        fixed = [g for g in cases(*RUNS[0]) if g["phase"] == "fixed"]
        for m in ("single", "check-graph8", "batch8", "replay32"):
            self.assertEqual(sum(methods(g, settings)[0] == m for g in fixed), 8)

    def test_calibration(self):
        for name, cut in zip(MODELS, [512, 256], strict=True):
            for g in grid_cases():
                record = decide(name, g["shape"], 24 * GIB, 0, self.p)
                if g["shape"][0] > cut:
                    self.assertEqual(record["route"], "native")
                self.assertTrue(record["admitted"]["native"])

    def test_abstain(self):
        self.assertEqual(
            decide(self.model, [256, 64, 0.2, 0.25], 0, GIB, self.p)["route"], "abstain"
        )

    def test_shape(self):
        with self.assertRaises(ValueError):
            decide(self.model, [256, 256, 0.2, 0.25], 24 * GIB, 0, self.p)

    def test_frozen_gate(self):
        with self.assertRaises(ValueError):
            freeze_choice([{}] * 3)

    def test_shortlist_can_fail(self):
        self.raw["values"][0, 9] = 60.0
        r = compare(self.raw["values"], self.values, self.ref["targets"], self.masks)
        self.assertFalse(r["verified16"])
        self.assertTrue(r["verified64"])

    def test_raw_not_repaired(self):
        self.item["profile"] = "check-batch8"
        self.item["clock"].update(
            verify_k=16, arm={"method": "native", "batch": 8, "graph": False}
        )
        self.raw["values"][0, 9] = 10.5
        self.raw.update(shortlist=np.arange(16), rescored=self.values[:, :16])
        r = self.review()
        self.assertTrue(r["top10"] and r["screen_recall"] and r["verified_ok"])
        self.assertFalse(r["raw_top10"] or r["bank_ok"])
        self.raw["shortlist"][0] = 17
        with self.assertRaises(ValueError):
            self.review()

    def test_interrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "seal.json").write_text("{}")
            with self.assertRaises(ValueError):
                audit_case(p, self.model, self.g, ["single"])

    def test_corrupt_mask(self):
        self.raw["masks"] = self.masks[::-1]
        with self.assertRaises(ValueError):
            self.review()

    def test_deadline(self):
        self.g["phase"] = "budget"
        self.item.update(seconds=91.0, outer_seconds=91.5)
        self.item["clock"].update(seconds=91.0, overrun=True, deadline=90)
        self.assertFalse(self.review()["resource_ok"])

    def test_incomplete_panel(self):
        with self.assertRaises(ValueError):
            panel([], {}, "fixed", "arc", "x")

    def test_restoration(self):
        self.item["clock"]["restoration"] = RESTORE + 1
        self.assertFalse(self.review()["bank_ok"])

    def test_top_logits(self):
        self.raw["chosen_vectors"][0, 2] += 1e-6
        self.assertFalse(self.review()["bank_ok"])

    def test_time_fabrication(self):
        self.item["clock"]["chunks"] = [9]
        with self.assertRaises(ValueError):
            self.review()

    def test_nonfinite(self):
        self.raw["values"][0, 4] = np.nan
        with self.assertRaises(ValueError):
            self.review()

    def test_paired_decisions(self):
        self.assertEqual(
            paired_decisions([True] * 12, [True] * 12)["exact_two_sided"], 1
        )
        self.assertEqual(
            paired_decisions([True] * 6, [False] * 6)["exact_two_sided"], 0.03125
        )

    def test_primary_and_withholding(self):
        g = {"phase": "fixed", "task": "arc"}
        h = {"phase": "fixed", "task": "names"}
        good = {
            "resource_ok": True,
            "winner_ok": True,
            "bank_ok": True,
            "top10": True,
            "verified_ok": True,
            "seconds": 1.0,
            "peak": 100,
            "count": 256,
            "component_flips": 0,
            "fidelity": 0.8,
            "accuracy": 0.7,
            "full_accuracy": 0.9,
        }
        bad = dict(good, top10=False, bank_ok=False)
        data = [
            (case, {"replay": good, "batch": bad}) for _ in range(16) for case in [g, h]
        ]
        r = panel(data, {"replay": "replay"}, "fixed", "combined", "unit")
        self.assertEqual(
            r["contrasts"]["replay minus batch"]["top10_decision"]["wins"], 32
        )
        bad["resource_ok"] = False
        self.assertNotIn(
            "contrasts", panel(data, {"replay": "replay"}, "fixed", "combined", "unit")
        )

    def test_grid_coverage(self):
        data = []
        for g in grid_cases():
            arms = {}
            for name in ["single", "policy"]:
                arms[name] = {
                    "resource_ok": True,
                    "winner_ok": True,
                    "bank_ok": True,
                    "top10": True,
                    "verified_ok": True,
                    "seconds": 2.0 if name == "single" else 1.0,
                    "peak": 200,
                    "count": 64,
                    "component_flips": 0,
                    "route": "native",
                    "forecast_ratio": 1.5,
                    "admitted_replay": False,
                }
            data.append((g, arms))
        r = panel(data, {}, "grid", "scaling", "unit")
        self.assertEqual(r["time_only_overrides"], 24)
        self.assertEqual(r["fully_charged_seconds_saved"], 24)

    def test_assignment_drift(self):
        from unittest.mock import patch

        groups = read(BASE / "assignments" / (self.model + ".json"))
        groups[2]["test"][0] = groups[0]["discovery"][0]
        with (
            patch("design.read", return_value=groups),
            self.assertRaisesRegex(ValueError, "overlap"),
        ):
            cases(*RUNS[0])

    def test_development_choice(self):
        from design import DEV

        row = {
            name: {
                "resource_ok": True,
                "seconds": 10,
                "bank_ok": True,
                "top10": True,
                "winner_ok": True,
                "verified_ok": True,
            }
            for name in DEV
        }
        row["check-batch8"].update(seconds=1, top10=False)
        row["check-graph8"].update(seconds=2)
        row["graph32"].update(seconds=0.5, bank_ok=False)
        row["replay32"].update(seconds=0.1, bank_ok=False)
        c = freeze_choice([row] * 4)
        self.assertEqual(
            c, {"batch": "graph32", "checked": "check-graph8", "replay": "replay128"}
        )


if __name__ == "__main__":
    unittest.main()
