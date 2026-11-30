"""Exercise the native partition core without PyTorch or NPU contexts."""
from pathlib import Path
import os
import subprocess
import shutil
import tempfile
import unittest


class ProgramPartitionTest(unittest.TestCase):
    def test_whole_step_partition_waits_for_facts_and_counts_the_wrap(self):
        root = Path(__file__).resolve().parents[1]
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "program_partition.h"
#include <cassert>
using namespace program_partition;
int main() {
  std::vector<Stage> step{{{"shared", {"window"}}}, {{"shared", {"dw"}}}, {{"shared", {"state"}}}};
  std::vector<Candidate> images{
    {"all", {"shared", {"window", "dw", "state"}}, Unbuilt{}},
    {"window", {"shared", {"window"}}, Verified{}},
    {"update", {"shared", {"dw", "state"}}, Verified{}}};
  auto pending = std::get<NeedsBuild>(choose_programs(step, images));
  assert(pending.programs == std::vector<size_t>{0});
  images[0].outcome = Rejected{Resource::Code, 18048, 16384};
  auto split = std::get<Ready>(choose_programs(step, images));
  assert((split.programs == std::vector<size_t>{1, 2, 2}));
  assert((split.switches == std::vector<size_t>{0, 1}));
  assert(split.conflicts.size() == 2 && split.conflicts[0].required == 18048);
  // A rejected joint image is not a host placement. Use a measured/verified
  // capacity fact here; the compiler's reporting of that fact is separate.
  const std::string epi = "window/fragment/epilogue", stripe = "max_pool_stripe";
  std::vector<Stage> pool_step{{{"shared", {epi}}}, {{"shared", {stripe}}}};
  std::vector<Candidate> pool_images{
    {"combined", {"shared", {epi, stripe}}, Rejected{Resource::MemoryTileData, 554752, 524288}},
    {"epilogue", {"shared", {epi}}, Verified{}},
    {"stripe", {"shared", {stripe}}, Verified{}}};
  auto pool_split=std::get<Ready>(choose_programs(pool_step, pool_images));
  assert((pool_split.programs == std::vector<size_t>{1,2}));
  assert((pool_split.switches == std::vector<size_t>{0,1}));
  assert(pool_split.conflicts.size()==2 && pool_split.conflicts.front().resource==Resource::MemoryTileData);
  auto absent_proof = images;
  absent_proof.erase(absent_proof.begin());
  assert(std::holds_alternative<NeedsComposition>(choose_programs(step, absent_proof)));
  images[0].outcome = Verified{};
  auto joined = std::get<Ready>(choose_programs(step, images));
  assert((joined.programs == std::vector<size_t>{0, 0, 0}));
  assert(joined.switches.empty());
  // A host flush does not appear as a program constraint. Non-adjacent
  // submissions can reuse the same candidate without loading another image.
  step = {{{"shared", {"window"}}}, {{"shared", {"dw"}}}, {{"shared", {"window"}}}};
  images[0].outcome = Rejected{Resource::CoreData, 66000, 65536};
  auto reuse = std::get<Ready>(choose_programs(step, images));
  assert((reuse.programs == std::vector<size_t>{1, 2, 1}));
  assert((reuse.switches == std::vector<size_t>{1, 2}));
  step[1].cut_before = false;
  assert(std::holds_alternative<Infeasible>(choose_programs(step, images)));
  step[1].cut_before = true;
  images[2].provides.profile = "other";
  assert(std::holds_alternative<Infeasible>(choose_programs(step, images)));
  // Do not build an unknown image when a verified one has the same switch
  // cost, but do build one when it can remove a switch.
  images = {{"unknown", {"shared", {"window", "dw"}}, Unbuilt{}},
            {"known", {"shared", {"window", "dw"}}, Verified{}}};
  auto known = std::get<Ready>(choose_programs(step, images));
  assert((known.programs == std::vector<size_t>{1, 1, 1}));
  assert(std::get<Ready>(choose_programs({}, {})).programs.empty());
  images[0].outcome = Rejected{Resource::Code, 1, 16384};
  bool invalid = false;
  try { choose_programs(step, images); } catch (const std::invalid_argument&) { invalid = true; }
  assert(invalid);
  // Compare the dynamic program with exhaustive assignments. This catches
  // a wrap-around or illegal-cut error even when a local greedy cut fits.
  std::vector<Candidate> pool;
  for (int mask = 1; mask < 8; ++mask) {
    std::set<std::string> caps;
    for (int bit = 0; bit < 3; ++bit) if (mask & (1 << bit)) caps.insert(std::to_string(bit));
    pool.push_back({std::to_string(mask), {"shared", caps}, Verified{}});
  }
  for (int trial = 0; trial < 32; ++trial) {
    for (size_t j = 0; j < pool.size(); ++j) {
      if ((trial >> (j % 5)) & 1) pool[j].outcome = Rejected{Resource::Code, 17000, 16384};
      else pool[j].outcome = Verified{};
    }
    std::vector<Stage> schedule;
    for (int i = 0; i < 4; ++i) schedule.push_back({{"shared", {std::to_string((trial + i) % 3)}}, bool((trial + i) % 3)});
    size_t best = 100;
    for (size_t code = 0; code < 2401; ++code) {
      size_t rest = code;
      std::vector<size_t> selected(4);
      bool legal = true;
      for (size_t i = 0; i < 4; ++i) {
        selected[i] = rest % 7;
        rest /= 7;
        legal = legal && covers(pool[selected[i]], schedule[i]) && !std::holds_alternative<Rejected>(pool[selected[i]].outcome);
      }
      size_t switches = 0;
      for (size_t i = 0; i < 4; ++i) {
        bool change = selected[i] != selected[(i + 3) % 4];
        legal = legal && (!change || schedule[i].cut_before);
        switches += size_t(change);
      }
      if (legal) best = std::min(best, switches);
    }
    auto result = choose_programs(schedule, pool);
    if (best == 100) assert(std::holds_alternative<Infeasible>(result));
    else assert(std::get<Ready>(result).switches.size() == best);
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "check.cpp").write_text(source)
            compiled = subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                                       "-I", str(root / "xdna_train/_native"), str(path / "check.cpp"), "-o", str(path / "check")],
                                      text=True, capture_output=True, timeout=60)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            checked = subprocess.run([str(path / "check")], text=True, capture_output=True, timeout=10)
            self.assertEqual(checked.returncode, 0, checked.stderr)


if __name__ == "__main__":
    unittest.main()
