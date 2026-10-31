"""The planner catalogue must name only fragments and stage kinds the
compiler side and the C++ planner implement."""
from pathlib import Path
import copy
import json
import tempfile
import re
import sys
import unittest
import unittest.mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xdna_train import planner_catalogue as pc
import window_program


class PlannerCatalogueTest(unittest.TestCase):
    def test_fragments_match_the_compiled_programs(self):
        self.assertEqual(pc.FRAGMENTS, window_program.FRAGMENTS)

    def test_every_check_and_source_is_one_the_planner_dispatches(self):
        # The loader rejects names outside kChecks / kGradientSources; each of
        # those must have its dispatch branch, so no listed name is dead.
        d = Path(__file__).resolve().parents[1] / "xdna_train/_native"
        native = "".join(f.read_text() for f in [d / "torch_xdna_device.cpp", *sorted(d.glob("*.inc"))])
        listed = {name: set(re.findall(r'"(\w+)"', re.search(name + r" = \{(.*?)\};", native, re.S)[1]))
                  for name in ("kChecks", "kGradientSources")}
        for entry in pc.LOWERINGS:
            self.assertIn(entry["check"], listed["kChecks"])
            self.assertLessEqual({f["source"] for f in entry.get("gradient_forms", ())}, listed["kGradientSources"])
        for check in listed["kChecks"]:
            self.assertIn(f'check == "{check}"', native)
        for source in listed["kGradientSources"]:
            self.assertIn(f'source == "{source}"', native)

    def test_an_op_with_two_lowerings_is_rejected(self):
        twice = (*pc.LOWERINGS, dict(pc.LOWERINGS[0], name="again"))
        with unittest.mock.patch.object(pc, "LOWERINGS", twice), self.assertRaisesRegex(ValueError, "two lowerings"):
            pc.catalogue()

    def test_unknown_fragment_or_stage_kind_is_rejected(self):
        for field, value, reason in (("needs", ("missing",), "fragments"), ("stages", ("missing",), "stage kinds")):
            bad = (dict(pc.LOWERINGS[0], **{field: value}), *pc.LOWERINGS[1:])
            with self.subTest(field=field), unittest.mock.patch.object(pc, "LOWERINGS", bad), \
                    self.assertRaisesRegex(ValueError, reason):
                pc.catalogue()

    def test_executor_of_an_unknown_profile_is_rejected(self):
        bad = dict(pc.EXECUTORS, fwd={"profile": "missing"})
        with unittest.mock.patch.object(pc, "EXECUTORS", bad), self.assertRaisesRegex(ValueError, "unknown profile"):
            pc.catalogue()

    def test_compiler_feedback_is_pending_until_verified_and_atomically_published(self):
        from xdna_train._designs.program_catalogue import ProgramRequest

        value = {"schema": 1, "target": "npu2", "profile": pc.catalogue()["programs"]["profile"],
                 "engines": [{"engine": "dw"}]}
        request = ProgramRequest.from_dict(value)
        source = "0123456789abcdef"
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(pc.load_program_candidate(folder, source, value)["outcome"], {"status": "unbuilt"})
            directory = Path(folder) / source / request.identity
            directory.mkdir(parents=True)
            report = {"schema": 2, "program": "shared_program", "source_identity": source, "stream_contract": request.stream_contract,
                      "target": "npu2", "code_limit": 16384, "code_verified": True, "stack_verified": True,
                      "data_placement_verified": True, "static_identity": "fedcba9876543210", "stack_budget": 128,
                      "cores": [{"column": c, "row": r, "code_end": 32, "data": {"end": 512},
                                 "stack": {"worst_case": 128, "reserved": 128}} for c in range(8) for r in range(2, 6)]}
            path = directory / "program.resources.json"
            path.write_text(json.dumps(report))
            self.assertEqual(pc.load_program_candidate(folder, source, value)["outcome"], {"status": "unbuilt"})
            (directory / "program.xclbin").write_bytes(b"not executed fixture")
            self.assertEqual(pc.load_program_candidate(folder, source, value)["outcome"], {"status": "verified"})
            for patch in ({"source_identity": "other"}, {"program": "other"}, {"stack_verified": False}, {"stack_budget": True},
                          {"cores": report["cores"][:-1]}, {"static_identity": "bad"}, {"stack_budget": 65537}):
                path.write_text(json.dumps({**report, **patch}))
                with self.subTest(patch=patch), self.assertRaisesRegex(RuntimeError, "unreadable program outcome"):
                    pc.load_program_candidate(folder, source, value)
            duplicate = copy.deepcopy(report)
            duplicate["cores"][0] = duplicate["cores"][1]
            path.write_text(json.dumps(duplicate))
            with self.assertRaisesRegex(RuntimeError, "unreadable program outcome"):
                pc.load_program_candidate(folder, source, value)

    def test_verified_resource_failure_is_not_an_unknown_build_error(self):
        from xdna_train._designs.program_catalogue import ProgramRequest

        value = {"schema": 1, "target": "npu2", "profile": pc.catalogue()["programs"]["profile"],
                 "engines": [{"engine": "dw"}]}
        request = ProgramRequest.from_dict(value)
        source = "0123456789abcdef"
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / source / request.identity
            directory.mkdir(parents=True)
            failure = {"schema": 1, "source_identity": source, "stream_contract": request.stream_contract,
                       "request": [["dw", "dw"]], "proposal_identity": "fedcba9876543210", "message": "linked code exceeds capacity",
                       "conflict": {"resource": "code", "required": 18048, "capacity": 16384, "evidence": {"linked": "fixture"}}}
            path = directory / "program.conflict.json"
            path.write_text(json.dumps(failure))
            self.assertEqual(pc.load_program_candidate(folder, source, value)["outcome"],
                             {"status": "conflict", "resource": "code", "required": 18048, "capacity": 16384})
            failure["conflict"]["capacity"] = 1024
            path.write_text(json.dumps(failure))
            with self.assertRaisesRegex(RuntimeError, "unreadable program outcome"):
                pc.load_program_candidate(folder, source, value)
            failure["conflict"]["capacity"] = 16384
            failure["conflict"]["resource"] = "compiler_error"
            path.write_text(json.dumps(failure))
            with self.assertRaisesRegex(RuntimeError, "unreadable program outcome"):
                pc.load_program_candidate(folder, source, value)
            with self.assertRaises(ValueError):
                pc.load_program_candidate(folder, "../outside", value)

    def test_engine_and_fragment_unions_follow_catalogue_order(self):
        base = {"schema": 1, "target": "npu2", "profile": pc.catalogue()["programs"]["profile"]}
        window = {"engine": "window", "engines": ["conv"], "fragments": []}
        # A new lowering can use an existing engine without another native
        # planner case. Union order and shared attachments remain catalogue data.
        coef = {**base, "engines": [{"engine": "window", "engines": ["coef"], "fragments": []}]}
        conv = {**base, "engines": [dict(window, fragments=["prologue", "stats"])]}
        merged = pc.merge_program_requests([coef, conv])
        self.assertEqual(merged["engines"], [{"engine": "window", "engines": ["conv", "coef"], "fragments": ["prologue", "stats"]}])

    def test_shared_families_name_their_image(self):
        # device.py configures these families from shared_image: a family
        # missing from the profiles would get its own program silently.
        self.assertEqual(pc.shared_image("conv3x3w_dw"), ("weight_update", "dw"))
        self.assertEqual(pc.shared_image("adam"), ("weight_update", "adam"))
        self.assertEqual(pc.shared_image("conv3x3w"), ("", ""))


if __name__ == "__main__":
    unittest.main()
