"""Defuse exports only for drain capacity or exact compiler resource evidence."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class UnaryFusionTest(unittest.TestCase):
    def test_verified_resources_and_indivisible_output_groups(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "unary_fusion.h"
#include <cassert>
#include <stdexcept>
using namespace unary_fusion;
namespace pp = program_partition;
template<class F> void rejects(F fn) {
  bool caught=false;
  try { fn(); } catch(const std::logic_error&) { caught=true; }
  assert(caught);
}
int main() {
  program_stream::Catalogue catalogue;
  catalogue.target="npu2"; catalogue.profile="test";
  catalogue.image_order={"window"}; catalogue.window_order={"conv"};
  catalogue.compatible["conv"]={"tanh","sigmoid","log_sigmoid"};
  catalogue.attachments={{"tanh","tanh"},{"sigmoid","sigmoid"},{"log_sigmoid","log_sigmoid"}};
  const pp::Requirement needs{"npu2/test",{"window/engine/conv","window/fragment/log_sigmoid"}};
  const auto key=catalogue.request_json(needs);
  program_coordination::Plan plan;
  plan.choice.result=pp::Ready{};
  assert(!resource_rejection(plan,catalogue,needs));
  plan.choice.result=pp::NeedsBuild{};
  rejects([&]{resource_rejection(plan,catalogue,needs);});
  plan.choice.result=pp::NeedsComposition{};
  rejects([&]{resource_rejection(plan,catalogue,needs);});
  plan.choice.result=pp::Infeasible{};
  rejects([&]{resource_rejection(plan,catalogue,needs);});
  const pp::Rejected code{pp::Resource::Code,16704,16384};
  program_coordination::Cached cached;
  cached.outcome.result=code;
  plan.cached["a different or larger request"]=cached;
  rejects([&]{resource_rejection(plan,catalogue,needs);});
  plan.cached[key]=cached;
  auto rejected=resource_rejection(plan,catalogue,needs);
  assert(rejected && std::get<pp::Rejected>(*rejected).required==16704);
  plan.cached[key].outcome.result=pp::Rejected{pp::Resource::Code,16384,16384};
  rejects([&]{resource_rejection(plan,catalogue,needs);});
  plan.cached[key]=cached;
  // A compatible verified superset may fit despite an exact-request rejection.
  plan.choice.result=pp::Ready{};
  assert(!resource_rejection(plan,catalogue,needs));

  size_t checks=0;
  auto fits=[&](const auto&) -> std::optional<Rejection> {++checks;return std::nullopt;};
  auto result=partition({},fits);
  assert(!checks && result.fused.empty() && result.separate.empty());
  const std::vector<Group> input{{10,1},{20,1},{30,2}};
  result=partition(input,fits);
  assert(checks==1 && input.size()==3 && result.fused.size()==2 && result.separate.size()==1);
  assert(result.separate[0].group.stage==30 && result.separate[0].group.outputs==2);
  const auto queue=std::get<QueueOverflow>(result.separate[0].reason);
  assert(queue.required==5 && queue.capacity==4);
  result=partition(std::vector<Group>{{10,2},{20,1}},[&](const auto& groups) -> std::optional<Rejection> {
    return groups.size()==2 ? std::optional<Rejection>{code} : std::nullopt;
  });
  assert(result.fused.size()==1 && result.fused[0].stage==10 && result.fused[0].outputs==2);
  assert(result.separate.size()==1 && result.separate[0].group.stage==20);
  assert(std::get<pp::Rejected>(result.separate[0].reason).capacity==16384);
  result=partition(std::vector<Group>{{10,1},{20,1}},[&](const auto&) -> std::optional<Rejection> {return code;});
  assert(result.fused.empty() && result.separate.size()==2);
  assert(result.separate[0].group.stage==10 && result.separate[1].group.stage==20);
  rejects([&]{partition(std::vector<Group>{{10,0}},fits);});
  rejects([&]{partition(std::vector<Group>{{10,4}},fits);});
  rejects([&]{partition(std::vector<Group>{{10,1},{10,1}},fits);});
  bool failed=false;
  try { partition(input,[](const auto&) -> std::optional<Rejection> {throw std::runtime_error("compiler failure");}); }
  catch(const std::runtime_error&) {failed=true;}
  assert(failed && input.size()==3 && input[2].outputs==2);
}
'''
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            cpp, binary = directory / "fusion.cc", directory / "fusion"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined",
                                    "-fno-omit-frame-pointer", "-fno-pie", "-no-pie", "-I",
                                    str(root / "xdna_train/_native"), str(cpp), "-o", str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
