"""Native cold proposals use real stream requirements, not graph-region labels."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from program_catalogue import DwRequest, OptimizerRequest, ProgramRequest, WindowRequest, catalogue
from engine_catalogue import ProgramSelection
from cpp_program_catalogue import catalogue_setup, cpp_string


class ProgramCoordinationTest(unittest.TestCase):
    def test_native_proposals_build_the_whole_union_and_reuse_verified_candidates(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        window = WindowRequest(ProgramSelection(("conv",), ()))
        encode = lambda engines: json.dumps(ProgramRequest(tuple(engines)).to_dict(), sort_keys=True, separators=(",", ":"))
        source = r'''
#include "program_coordination.h"
#include <cassert>
using namespace program_coordination;
int main() {
  program_stream::Catalogue c;
SETUP
  c.validate();
  program_stream::StreamList streams{{"conv3x3w", "window", "--groups 1", program_stream::WindowSelectors{}},
                                      {"conv3x3w_dw", "gradient", "--groups 1", {}},
                                      {"adam", "optimizer", "--chunks 160", {}}};
  auto proposals = propose(streams, c);
  assert(proposals.stages.size() == 3 && proposals.requests.size() == 7);
  std::vector<pp::Requirement> requirements;
  for(const auto& stream:streams)requirements.push_back(c.select(stream).needs);
  const auto declared=propose_requirements(requirements,c);
  assert(declared.stages.size()==proposals.stages.size() && declared.requests.size()==proposals.requests.size());
  for(const auto& [key,request]:proposals.requests){
    const auto& from_metadata=declared.requests.at(key);
    assert(request.needs.profile==from_metadata.needs.profile && request.needs.capabilities==from_metadata.needs.capabilities && request.seed==from_metadata.seed);
  }
  bool bad_requirement=false;
  try{propose_requirements({{"foreign",{"dw"}}},c);}catch(const std::invalid_argument&){bad_requirement=true;}assert(bad_requirement);

  const std::string all = ALL, window = WINDOW, update = UPDATE;
  auto cold = choose(proposals, {});
  const auto& pending = std::get<pp::NeedsBuild>(cold.result);
  assert(pending.programs.size() == 1 && cold.candidates[pending.programs[0]].identity == all);
  for (const auto& [canonical, request] : proposals.requests) {
    assert(request.seed < streams.size());
    const pp::Candidate candidate{canonical, request.needs, pp::Unbuilt{}};
    assert(pp::covers(candidate, proposals.stages[request.seed]));
  }
  // A rejected union rejects its unbuilt supersets: the whole union is not
  // compiled after the window + dW union overflowed.
  Facts overflow{{PAIR, pp::Rejected{pp::Resource::CoreData, 65664, 65536}}};
  auto pruned = choose(proposals, overflow);
  for (const auto& candidate : pruned.candidates)
    if (candidate.identity == all) {
      const auto& inferred = std::get<pp::Rejected>(candidate.outcome);
      assert(inferred.resource == pp::Resource::CoreData && inferred.required == 65664);
    }
  for (auto i : std::get<pp::NeedsBuild>(pruned.result).programs) assert(pruned.candidates[i].identity != all);
  Facts facts;
  for (const auto& [canonical, request] : proposals.requests)
    facts[canonical] = pp::Rejected{pp::Resource::Code, 17000, 16384};
  facts[window] = pp::Verified{};
  facts[update] = pp::Verified{};
  auto split = choose(proposals, facts);
  const auto& ready = std::get<pp::Ready>(split.result);
  assert(ready.programs.size() == 3 && ready.switches == std::vector<size_t>({0, 1}));
  assert(split.candidates[ready.programs[0]].identity == window);
  assert(split.candidates[ready.programs[1]].identity == update && ready.programs[1] == ready.programs[2]);
  auto illegal = propose(streams, c, {true, false, true});
  assert(std::holds_alternative<pp::Infeasible>(choose(illegal, facts).result));
  facts[all] = pp::Verified{};
  auto joined = choose(proposals, facts);
  const auto& full = std::get<pp::Ready>(joined.result);
  assert(full.switches.empty());
  assert(std::get<pp::Ready>(choose(propose({}, c), {}).result).programs.empty());
  bool invalid = false;
  try { propose(streams, c, {true}); } catch (const std::invalid_argument&) { invalid = true; }
  assert(invalid);
  auto foreign = proposals.stages[0].needs;
  foreign.profile = "foreign";
  invalid = false;
  try { c.request_json(foreign); } catch (const std::invalid_argument&) { invalid = true; }
  assert(invalid);
  foreign = proposals.stages[0].needs;
  foreign.capabilities.insert("unknown");
  invalid = false;
  try { c.request_json(foreign); } catch (const std::invalid_argument&) { invalid = true; }
  assert(invalid);
QUOTES
}
'''
        source = source.replace("SETUP", catalogue_setup(catalogue()))
        source = source.replace("ALL", cpp_string(encode([window, DwRequest(), OptimizerRequest()])))
        source = source.replace("WINDOW", cpp_string(encode([window])))
        source = source.replace("PAIR", cpp_string(encode([window, DwRequest()])))
        source = source.replace("UPDATE", cpp_string(encode([DwRequest(), OptimizerRequest()])))
        quotes = ["plain", 'quote"\\', "\b\f\n\r\t\x00\x1f\x7f", "ž😀"]
        source = source.replace("QUOTES", "\n".join(f'assert(program_stream::quote_json({cpp_string(value)}) == {cpp_string(json.dumps(value))});'
                                                   for value in quotes))
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "coordination.cpp", Path(folder) / "coordination"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
