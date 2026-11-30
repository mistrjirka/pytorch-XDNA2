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
            self.assertRegex(native, rf'\bcheck\s*==\s*"{re.escape(check)}"')
        for source in listed["kGradientSources"]:
            self.assertRegex(native, rf'\bsource\s*==\s*"{re.escape(source)}"')

    def test_completed_value_roles_are_catalogue_data(self):
        entry=next(e for e in pc.LOWERINGS if e['name']=='activation')
        renamed=dict(entry,name='new_loss',ops=('test::new_loss.',))
        entries=tuple(renamed if e is entry else e for e in pc.LOWERINGS)
        with unittest.mock.patch.object(pc,'LOWERINGS',entries):
            actual=next(e for e in pc.catalogue()['lowerings'] if e['name']=='new_loss')
            self.assertEqual(actual['completed_inputs'],(0,))
            self.assertEqual(actual['value_dependencies'],(0,))
        for field in ('completed_inputs','value_dependencies'):
            for bad in ((True,),(-1,),(0,0),('0',),None):
                entries=(dict(pc.LOWERINGS[0],**{field:bad}),*pc.LOWERINGS[1:])
                with self.subTest(field=field,bad=bad), unittest.mock.patch.object(pc,'LOWERINGS',entries), self.assertRaises(ValueError):
                    pc.catalogue()
        entries=(dict(pc.LOWERINGS[0],completed_predicate='invented'),*pc.LOWERINGS[1:])
        with unittest.mock.patch.object(pc,'LOWERINGS',entries),self.assertRaises(ValueError):
            pc.catalogue()
        with unittest.mock.patch.object(pc,'VALUE_DEPENDENCIES',{'renamed_clone':(0,)}):
            self.assertEqual(pc.catalogue()['value_dependencies'],{'renamed_clone':[0]})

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

    def test_actual_native_executor_inventory_accepts_every_configured_executor(self):
        import subprocess
        root=Path(__file__).resolve().parents[1]
        native=(root/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        start=native.index('TORCH_CHECK((l.executor ==')+len('TORCH_CHECK(')
        end=native.index(',\n                  "XDNA planner catalogue:',start)
        expression=native[start:end]
        # Compile the REAL registration predicate, not a second Python list.
        # Missing profiles and invented executors must still be rejected.
        names=','.join(json.dumps(name) for name in pc.EXECUTORS)
        code='''
#include <cassert>
#include <map>
#include <string>
bool accepts(const std::string& name,bool configured){
 struct {std::string executor;}l{name};
 struct {std::map<std::string,std::string>profile_of;}c;
 if(configured)c.profile_of.emplace(name,"shared");
 return '''+expression+''';
}
int main(){for(const std::string name:{'''+names+'''}){
 assert(accepts(name,true));assert(!accepts(name,false));
 }assert(!accepts("unimplemented_executor",true));}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'executor.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
            built=subprocess.run(['c++','-std=c++17',str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True)
            self.assertEqual(ran.returncode,0,ran.stderr)

    def test_executor_of_an_unknown_profile_is_rejected(self):
        bad = dict(pc.EXECUTORS, fwd={"profile": "missing"})
        with unittest.mock.patch.object(pc, "EXECUTORS", bad), self.assertRaisesRegex(ValueError, "unknown profile"):
            pc.catalogue()

    def test_optimizer_node_handler_is_required_only_for_optimizer_executors(self):
        for replacement in (None, "", True, []):
            executors = copy.deepcopy(pc.EXECUTORS)
            if replacement is None:
                executors["weight_update"].pop("node_handler")
            else:
                executors["weight_update"]["node_handler"] = replacement
            with self.subTest(replacement=replacement), unittest.mock.patch.object(pc, "EXECUTORS", executors), \
                    self.assertRaisesRegex(ValueError, "optimizer node handler"):
                pc.catalogue()
        executors = copy.deepcopy(pc.EXECUTORS)
        executors["fwd"]["node_handler"] = "optimizer.adam"
        with unittest.mock.patch.object(pc, "EXECUTORS", executors), \
                self.assertRaisesRegex(ValueError, "unexpected optimizer node handler"):
            pc.catalogue()

    def test_stage_handlers_require_complete_kinds_and_names(self):
        for executor, kind in (("fwd", "pool"), ("bwd", "epi")):
            for replacement in (None, "", 1):
                handlers = copy.deepcopy(pc.STAGE_HANDLERS)
                if replacement is None:
                    handlers[executor].pop(kind)
                else:
                    handlers[executor][kind] = replacement
                with self.subTest(executor=executor, replacement=replacement), \
                        unittest.mock.patch.object(pc, "STAGE_HANDLERS", handlers), \
                        self.assertRaisesRegex(ValueError, "stage handler"):
                    pc.catalogue()
            handlers = copy.deepcopy(pc.STAGE_HANDLERS)
            handlers[executor]["other"] = "window.sum"
            with unittest.mock.patch.object(pc, "STAGE_HANDLERS", handlers), \
                    self.assertRaisesRegex(ValueError, "stage handler"):
                pc.catalogue()
        with unittest.mock.patch.object(pc, "STAGE_HANDLERS", {"fwd": pc.STAGE_HANDLERS["fwd"]}), \
                self.assertRaisesRegex(ValueError, "stage handler"):
            pc.catalogue()

    def test_stage_read_rules_validate_indices_links_and_own_their_data(self):
        for rules in (({"argument": True},), ({"argument": -1},), ({"argument": 2**31},),
                      ({"argument": 0, "link": True},), ({"argument": 0, "link": 2},),
                      ({"argument": 0}, {"argument": 0}), ({"other": 0},)):
            with self.subTest(rules=rules), unittest.mock.patch.object(pc, "STAGE_READS", dict(pc.STAGE_READS, conv=rules)), \
                    self.assertRaisesRegex(ValueError, "stage read"):
                pc.catalogue()
        for kinds in ({k: v for k, v in pc.STAGE_READS.items() if k != "conv"}, dict(pc.STAGE_READS, other=())):
            with unittest.mock.patch.object(pc, "STAGE_READS", kinds), self.assertRaisesRegex(ValueError, "stage read"):
                pc.catalogue()
        exported = pc.catalogue()["stage_reads"]
        exported["conv"][0]["argument"] = 99
        self.assertEqual(pc.STAGE_READS["conv"][0]["argument"], 0)

    def test_value_view_rules_reject_malformed_arguments_and_copy_arrays(self):
        rules = ({"kind": "missing", "input": 0}, {"kind": "concat", "input": 0, "dimension": 0},
                 {"kind": "concat", "input": True, "dimension": 1},
                 {"kind": "concat", "input": -1, "dimension": 1},
                 {"kind": "nearest2x", "input": 0, "size": 1, "scales": [2]},
                 {"kind": "nearest2x", "input": 0, "size": 1, "scales": [2, 1]})
        for rule in rules:
            with self.subTest(rule=rule), unittest.mock.patch.object(pc, "VALUE_VIEWS", {"test::view": rule}), \
                    self.assertRaisesRegex(ValueError, "value view"):
                pc.catalogue()
        exported = pc.catalogue()
        exported["value_views"]["aten::upsample_nearest2d."]["scales"].append(99)
        self.assertEqual(pc.VALUE_VIEWS["aten::upsample_nearest2d."]["scales"], [2, 3])

    def test_value_writes_validate_arguments_and_own_exported_rules(self):
        malformed = (None, [], {"": {"kind": "zero", "target": 0}},
                     {"test::write": {"kind": "missing", "target": 0}},
                     {"test::write": {"kind": "zero", "target": True}},
                     {"test::write": {"kind": "zero", "target": -1}},
                     {"test::write": {"kind": "zero", "target": 2**31}},
                     {"test::write": {"kind": "copy", "source": 0, "target": 0}},
                     {"test::write": {"kind": "copy", "source": 0}},
                     {"test::write": {"kind": "fill", "target": 0}},
                     {"test::write": {"kind": "fill", "target": 0, "scalar": 0}},
                     {"test::write": {"kind": "fill", "target": 0, "scalar": True}},
                     {"test::write": {"kind": "fill", "target": 0, "scalar": 2**31}},
                     {"test::write": {"kind": "zero", "target": 0, "extra": 1}})
        for rules in malformed:
            with self.subTest(rules=rules), unittest.mock.patch.object(pc, "VALUE_WRITES", rules), \
                    self.assertRaisesRegex(ValueError, "value write"):
                pc.catalogue()
        exported = pc.catalogue()["value_writes"]
        exported["aten::zero_."]["target"] = 7
        self.assertEqual(pc.VALUE_WRITES["aten::zero_."]["target"], 0)
        with unittest.mock.patch.object(pc, "VALUE_WRITES", {"test::new-copy": {"kind": "copy", "source": 2, "target": 4}}):
            self.assertEqual(pc.catalogue()["value_writes"]["test::new-copy"]["target"], 4)
        with unittest.mock.patch.object(pc, "VALUE_WRITES", {"test::new-fill": {"kind": "fill", "target": 2, "scalar": 4}}):
            exported = pc.catalogue()["value_writes"]
            exported["test::new-fill"]["scalar"] = 9
            self.assertEqual(pc.VALUE_WRITES["test::new-fill"]["scalar"], 4)

    def test_deferred_output_needs_a_batch_and_valid_index(self):
        for output in (None, True, -1, 2**31, "1"):
            lowerings = copy.deepcopy(pc.LOWERINGS)
            entry = next(entry for entry in lowerings if entry["check"] == "convolution_backward")
            if output is None:
                entry.pop("deferred_output")
            else:
                entry["deferred_output"] = output
            with self.subTest(output=output), unittest.mock.patch.object(pc, "LOWERINGS", lowerings), \
                    self.assertRaisesRegex(ValueError, "deferred output"):
                pc.catalogue()
        lowerings = copy.deepcopy(pc.LOWERINGS)
        lowerings[0]["deferred_output"] = 0
        with unittest.mock.patch.object(pc, "LOWERINGS", lowerings), self.assertRaisesRegex(ValueError, "requires a deferred batch"):
            pc.catalogue()

    def test_batch_metadata_rejects_unknown_or_malformed_engines(self):
        for batch in ("unknown", "", ["dw"]):
            bad = (dict(pc.LOWERINGS[0], deferred_batch=batch), *pc.LOWERINGS[1:])
            with self.subTest(batch=batch), unittest.mock.patch.object(pc, "LOWERINGS", bad), \
                    self.assertRaisesRegex(ValueError, "deferred batch"):
                pc.catalogue()
        for batches in (("unknown",), ("dw", "dw"), "dw", (["dw"],)):
            bad = {**pc.EXECUTORS, "fwd": {"profile": "window", "consumes_batches": batches}}
            with self.subTest(batches=batches), unittest.mock.patch.object(pc, "EXECUTORS", bad), \
                    self.assertRaisesRegex(ValueError, "consumed batch"):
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

    def test_lowered_streams_keep_preruns_and_ignore_old_program_labels(self):
        from xdna_train._designs.engine_catalogue import WINDOW_STREAM_FIELDS
        from xdna_train._designs.program_catalogue import PROFILE

        base = {"schema": 1, "target": "npu2", "profile": PROFILE}
        copy_request = {**base, "engines": [{"engine": "window", "engines": ["copy"], "fragments": []}]}
        state_request = {**base, "engines": [{"engine": "state"}]}
        copy_stream = {"family": "conv3x3w", "key": "copy", "arguments": "--split 16", "selectors":
                       dict.fromkeys(WINDOW_STREAM_FIELDS, 0), "request": copy_request}
        copy_stream["selectors"]["split"] = 16
        update_stream = {"family": "adam", "key": "adam:step", "arguments": "--chunks 32", "selectors": {},
                         "request": state_request}
        submissions = [{"program": "old-family", "phase": "old-phase", "streams": [copy_stream]},
                       {"program": "different", "phase": "host-flush", "streams": [update_stream, copy_stream]}]
        stages, locations = pc.lowered_program_stages(submissions)
        self.assertEqual(stages, [{"request": request, "cut_before": True}
                                  for request in (copy_request, state_request, copy_request)])
        self.assertEqual([(s["submission"], s["stream"]) for s in locations], [(0, 0), (1, 0), (1, 1)])
        with tempfile.TemporaryDirectory() as cache:
            def choose(needs, candidates):
                self.assertEqual([n["capabilities"] for n in needs], [["window/engine/copy"], ["state"], ["window/engine/copy"]])
                self.assertEqual(len(candidates), 1)
                return {"status": "needs_build", "programs": [candidates[0]["identity"]]}
            result = pc.partition_lowered_streams(submissions, cache, "0123456789abcdef", choose)
        self.assertEqual(result["streams"], locations)
        self.assertEqual(result["requests"][0]["request"]["engines"], [*copy_request["engines"], {"engine": "state"}])
        for bad_stream in (dict(copy_stream, family="missing"), dict(copy_stream, selectors={}),
                           dict(copy_stream, request=state_request), dict(update_stream, selectors={"split": 16}),
                           dict(copy_stream, arguments="")):
            with self.subTest(stream=bad_stream), self.assertRaises(ValueError):
                pc.lowered_program_stages([{**submissions[0], "streams": [bad_stream]}])
        for bad in (None, [{"streams": []}], [{**submissions[0], "streams": []}]):
            with self.subTest(submissions=bad), self.assertRaises(ValueError):
                pc.lowered_program_stages(bad)

    def test_shared_families_name_their_image(self):
        # device.py configures these families from shared_image: a family
        # missing from the profiles would get its own program silently.
        self.assertEqual(pc.shared_image("conv3x3w_dw"), ("weight_update", "dw"))
        self.assertEqual(pc.shared_image("adam"), ("weight_update", "adam"))
        self.assertEqual(pc.shared_image("conv3x3w"), ("", ""))


if __name__ == "__main__":
    unittest.main()
