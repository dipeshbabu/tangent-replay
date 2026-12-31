"""Drive every scheduling, development and audit transition using stubs, without a model."""

import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import campaign
from design import save
from plan import METHODS, route


class Harness(unittest.TestCase):
    def test_program(self):
        calls = []

        def mock_run(net, spec, box, dims, guard, chosen, fit, source):
            if "group" in spec:
                self.assertEqual(chosen is None, spec["group"]["dev"])
            methods = spec["order"]
            if "rep" in spec and spec["name"].startswith("s-"):
                self.assertIsNotNone(fit)
            if spec["name"].startswith("f-"):
                self.assertEqual(chosen["fix32"], "fix32g")
            record = {}
            for method in methods:
                selected = route(method, spec, chosen, fit, 20 * 2**30)
                calls.append((spec["name"], method))
                t = (
                    2
                    if selected in ("replay", "replay32")
                    else (3 if selected == "fix32g" else 4)
                )
                record[method] = {
                    "resources": True,
                    "verified_error": 0.0,
                    "maxerr": 0.0,
                    "vector_ok": True,
                    "intervention": 0.2,
                    "search": t - 1,
                    "production": t,
                    "total": t + 1,
                    "reference": 1.0,
                    "ok": True,
                    "peak": 100,
                    "method": selected,
                    "checked_effects": True,
                    "direction": True,
                    "compatible": True,
                    "verification": 0.3,
                    "k": 0,
                    "top10": True,
                    "bank_ok": True,
                    "same_sites": True,
                    "same_winner": True,
                    "bound_exceeded": False,
                    "changed_tokens": 0,
                    "estimate": [1.0, 1.0],
                    "gold": [1.0, 1.0],
                    "gap": [0.0, 0.0],
                    "positive": 4,
                    "max_prompt_error": 0.0,
                }
            self.assertEqual(len(record), len(methods))
            return record

        stubs = types.ModuleType("execute")
        stubs.propose_once = lambda *a: None
        stubs.execute = mock_run

        def mock_check(c, p, d, f, policy, source):
            return cache[(p.parent.name, c["name"])]

        cache = {}

        def measure(*a):
            record = mock_run(*a)
            _, spec, box, *_ = a
            cache[box.parent.name, spec["name"]] = record
            return record

        stubs.execute = measure
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(sys.modules, {"execute": stubs}),
            patch.object(campaign, "proposal"),
            patch.object(campaign, "inspect", mock_check),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(temp)
            for model, stage in campaign.STAGES:
                campaign.run(root, model, stage, object())
            for model, stage in campaign.STAGES:
                folder = campaign.folder(root, model, stage)
                if stage != "propose":
                    for (parent, name), v in cache.items():
                        if parent == folder.name:
                            save(folder / name / "review.json", v)
                outcome = campaign.run(root, model, stage)
                if stage == "reports":
                    self.assertEqual(len(outcome["methods"]), len(METHODS))
                    self.assertTrue(outcome["joint"])
                if stage == "factor":
                    self.assertEqual(len(outcome["cells"]), 18)
                if stage == "policy":
                    self.assertEqual(len(outcome["learned"]["sweeps"]), 12)
            self.assertEqual(len(calls), 2 * (28 * 8 + 144 * 4 + 34 + 144 * 4))
            # No overwriting previously sealed work.
            with self.assertRaises(FileExistsError):
                campaign.run(root, *campaign.STAGES[0], object())


if __name__ == "__main__":
    unittest.main()
