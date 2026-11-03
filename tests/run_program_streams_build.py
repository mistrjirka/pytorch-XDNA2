"""Compile catalogue streams with real MLIR and mocked linking, no NPU."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "xdna_train/_designs")]
from engine_catalogue import ProgramSelection
from program_catalogue import DwRequest, OptimizerRequest, ProgramRequest, WindowRequest
from program_streams import bind_stream_options, build_catalogue_image, build_catalogue_stream, create_program_stream
from run_shared_program_build import compile_fixture, observations


class CatalogueStreamTest(unittest.TestCase):
    def setUp(self):
        self.request = ProgramRequest((WindowRequest(ProgramSelection(("conv",), ())), DwRequest(), OptimizerRequest()))

    def test_all_families_share_the_cold_request_and_final_static_abi(self):
        cases = [("conv3x3w", dict(groups=1, wp=18, chunks=2, in_cin=128)),
                 ("conv3x3w_dw", dict(groups=1, wp=18, chunks=2, cochunks=2, ci_pass=0, co_pass=0, g_state=1)),
                 ("adam", dict(chunks=160, cin=128, cout=128, f_obs=21, d_obs=21))]
        with tempfile.TemporaryDirectory() as directory, \
                patch("aie.utils.compile.utils.compile_external_kernel"), \
                patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture), \
                patch("program_resources.collect_resource_facts", side_effect=observations):
            results = [build_catalogue_stream(directory, self.request, family, settings) for family, settings in cases]
            self.assertEqual(len({str(out) for out, _, _ in results}), 1)
            self.assertEqual(len({placement.identity for _, _, placement in results}), 1)
            out = results[0][0]
            self.assertEqual(out.name, self.request.identity)
            report = json.loads((out / "program.resources.json").read_text())
            self.assertEqual(report["stream_contract"], self.request.stream_contract)
            self.assertEqual((out / "program.outcome").read_bytes()[:8], b"XDNAOUT2")
            for _, key, _ in results:
                self.assertEqual((out / (key + ".bin")).read_bytes(), b"complete stream")

    def test_request_only_outcome_needs_no_stream_options_or_seed(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("aie.utils.compile.utils.compile_external_kernel"), \
                patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture) as lower, \
                patch("program_resources.collect_resource_facts", side_effect=observations):
            with patch("program_streams.create_program_stream", side_effect=AssertionError("no seed allowed")):
                out, image = build_catalogue_image(directory, self.request)
                self.assertTrue((out / "program.outcome").is_file())
                self.assertEqual(list(out.glob("*.bin")), [])
                _, warm = build_catalogue_image(directory, self.request)
                self.assertEqual(lower.call_count, 2)
            _, key, stream = build_catalogue_stream(directory, self.request, "conv3x3w_dw",
                dict(groups=1, wp=18, chunks=2, cochunks=2, ci_pass=0, co_pass=0))
            self.assertEqual(lower.call_count, 3)
            self.assertEqual(image.identity, warm.identity)
            self.assertEqual(image.identity, stream.identity)
            self.assertEqual([path.name for path in out.glob("*.bin")], [key + ".bin"])

    def test_request_only_conflict_publishes_no_stream_and_is_reused(self):
        from program_resources import ResourceOverflow

        with tempfile.TemporaryDirectory() as directory, \
                patch("aie.utils.compile.utils.compile_external_kernel"), \
                patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture) as lower, \
                patch("program_resources.collect_resource_facts", side_effect=lambda *args: observations(*args, code=16385)):
            with self.assertRaises(ResourceOverflow):
                build_catalogue_image(directory, self.request)
            outcomes = list(Path(directory).glob("*/*/program.outcome"))
            self.assertEqual(len(outcomes), 1)
            out = outcomes[0].parent
            self.assertFalse((out / "program.xclbin").exists())
            self.assertEqual(list(out.glob("*.bin")), [])
            calls = lower.call_count
            with self.assertRaises(ResourceOverflow):
                build_catalogue_image(directory, self.request)
            self.assertEqual(lower.call_count, calls)

    def test_other_requests_cannot_reuse_a_programs_streams(self):
        settings = dict(groups=1, wp=18, chunks=2, cochunks=2, ci_pass=0, co_pass=0)
        with tempfile.TemporaryDirectory() as directory, \
                patch("aie.utils.compile.utils.compile_external_kernel"), \
                patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture), \
                patch("program_resources.collect_resource_facts", side_effect=observations):
            a, key, _ = build_catalogue_stream(directory, self.request, "conv3x3w_dw", settings)
            other = ProgramRequest((DwRequest(),))
            b, other_key, _ = build_catalogue_stream(directory, other, "conv3x3w_dw", settings)
            self.assertEqual(key, other_key)
            self.assertNotEqual(a, b)
            self.assertNotEqual(json.loads((a / "program.resources.json").read_text())["stream_contract"],
                                json.loads((b / "program.resources.json").read_text())["stream_contract"])

    def test_unrequested_engine_is_rejected_before_lowering(self):
        with patch("aie.utils.compile.utils.compile_mlir_module") as lower, self.assertRaisesRegex(ValueError, "does not include"):
            create_program_stream(ProgramRequest((DwRequest(),)), "adam", {})
        lower.assert_not_called()

    def test_stream_options_cannot_replace_the_program_request(self):
        for options in ({"program": "base"}, {"engines": "sum"}, {"groups": True}, {"groups": "1"}, {"extra": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                create_program_stream(self.request, "conv3x3w", options)
        import weight_update as wu
        for options in ({}, {"chunks": 160, "cin": 128, "cout": 128, "f_obs": 21, "d_obs": 21, "f_s2": False}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                bind_stream_options(wu.adam_program, options)


if __name__ == "__main__":
    unittest.main()
