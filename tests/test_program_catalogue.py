"""Cold requests must not depend on a compiler, report or existing cache."""
from pathlib import Path
import copy
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from engine_catalogue import ProgramSelection
from program_catalogue import DwRequest, OptimizerRequest, ProgramRequest, WindowRequest, ResourceConflict, catalogue


class ProgramRequestTest(unittest.TestCase):
    def setUp(self):
        self.conv = WindowRequest(ProgramSelection(("conv",), ()))
        self.request = ProgramRequest((self.conv, DwRequest(), OptimizerRequest()))

    def test_round_trip_and_cold_contract_cover_every_family(self):
        request = ProgramRequest.from_dict(json.loads(json.dumps(self.request.to_dict())))
        self.assertEqual(request, self.request)
        self.assertEqual(request.identity, self.request.identity)
        for family, expected in (("conv3x3w", "window"), ("conv3x3w_dw", "dw"), ("adam", "state")):
            self.assertEqual(request.engine_for(family).name, expected)
        contract = request.stream_contract
        self.assertEqual(contract["arguments"], 5)
        self.assertEqual(contract["completion"], {"argument": 4, "region_bytes": 1 << 28, "bytes": 128})
        contract["completion"]["bytes"] = 1
        self.assertEqual(request.stream_contract["completion"]["bytes"], 128)

    def test_program_variants_and_dispatch_order_have_separate_caches(self):
        base = self.request.identity
        for engines in ((DwRequest(), self.conv, OptimizerRequest()), (self.conv, DwRequest()),
                        (WindowRequest(ProgramSelection(("conv",), ("stats",))), DwRequest(), OptimizerRequest())):
            with self.subTest(engines=engines):
                self.assertNotEqual(base, ProgramRequest(engines).identity)
        self.assertEqual(catalogue()["engines"]["state"]["family"], "adam")

    def test_missing_engine_is_not_silently_enabled(self):
        request = ProgramRequest((DwRequest(),))
        for family in ("conv3x3w", "adam", "unknown"):
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "does not include"):
                request.engine_for(family)
        with self.assertRaisesRegex(ValueError, "unique"):
            ProgramRequest((DwRequest(), DwRequest()))

    def test_cached_resource_conflicts_cannot_claim_a_fit_or_an_unknown_resource(self):
        conflict = ResourceConflict("code", 18048, 16384, {"linked_code": "fixture"})
        self.assertEqual(ResourceConflict.from_dict(conflict.to_dict()), conflict)
        for fields in ({"required": 16384}, {"required": True}, {"capacity": 0}, {"resource": "compiler_error"}, {"evidence": {}}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                ResourceConflict.from_dict({**conflict.to_dict(), **fields})

    def test_malformed_external_requests_fail_at_the_boundary(self):
        good = self.request.to_dict()
        bad = [[], {}, {**good, "extra": 1}, {**good, "schema": True}, {**good, "target": "npu1"},
               {**good, "profile": "unknown"}, {**good, "engines": []}, {**good, "engines": {}},
               {**good, "engines": [{"engine": "missing"}]},
               {**good, "engines": [{"engine": "dw", "engines": ["conv"]}]}]
        for value in ({"engine": "window", "engines": ["conv"], "fragments": ["bad"]},
                      {"engine": "window", "engines": "conv", "fragments": []},
                      {"engine": "window", "engines": ["sum"], "fragments": ["stats"]}):
            bad.append({**good, "engines": [value]})
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                ProgramRequest.from_dict(copy.deepcopy(value))


if __name__ == "__main__":
    unittest.main()
