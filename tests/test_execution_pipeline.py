"""Submission phases abort before dispatch/publication when preparation fails."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ExecutionPipelineTest(unittest.TestCase):
    def test_phase_order_abort_and_dispatch_exception(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "execution_pipeline.h"
#include <cassert>
#include <stdexcept>
#include <vector>
#include <memory>
#include <algorithm>
struct Execution {
  struct Contract { const char* what = "test contract"; } contract;
  std::vector<int> stream;
  std::vector<int> events;
  int failure = -1;
  bool throw_dispatch = false;
  bool step(int event) { events.push_back(event); return failure != event; }
  bool prepare_data() { return step(0); }
  void lower() { step(1); stream.push_back(42); }
  bool load_programs() { return step(2); }
  bool run_prerequisites() { return step(3); }
  bool host_objects() { return step(4); }
  bool bind() { return step(5); }
  void dispatch() { step(6); if (throw_dispatch) throw std::runtime_error("dispatch failed"); }
  void results() { step(7); }
};
struct OwnedBase {
  virtual ~OwnedBase() = default;
  virtual int id() const = 0;
};
struct Owned : OwnedBase {
  int value;
  std::vector<int>& events;
  Owned(int n, std::vector<int>& out) : value(n), events(out) {}
  ~Owned() override { events.push_back(100 + value); }
  int id() const override { return value; }
};
int main() {
  {
    using namespace execution_pipeline;
    const auto events = timeline(4, {2,0,2}, {{2,"state"},{1,"dw"},{2,"dw"}});
    assert(events.size() == 9);
    assert(std::get<Prepared>(events[0]).node == 0 && std::get<Node>(events[1]).node == 0);
    assert(std::get<Node>(events[2]).node == 1 && std::get<Batch>(events[3]).engine == "dw");
    assert(std::get<Prepared>(events[4]).node == 2 && std::get<Node>(events[5]).node == 2);
    assert(std::get<Batch>(events[6]).engine == "state" && std::get<Batch>(events[7]).engine == "dw");
    assert(std::get<Node>(events[8]).node == 3 && timeline(0,{},{}).empty());
    bool rejected = false;
    try { timeline(1,{1},{}); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { timeline(1,{},{{1,"dw"}}); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { timeline(1,{},{{0,""}}); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    std::vector<int> completed;
    try {
      for (const auto& event : events) {
        if (const auto* node = std::get_if<Node>(&event)) {
          completed.push_back(int(node->node));
          if (node->node == 1) throw std::runtime_error("node failed");
        } else if (std::holds_alternative<Batch>(event)) completed.push_back(99);
      }
    } catch (const std::runtime_error&) {}
    assert((completed == std::vector<int>{0,1}));
  }
  Execution good;
  assert(execution_pipeline::run(good));
  assert((good.events == std::vector<int>{0,1,2,3,4,5,6,7}));
  for (int failure : {0,2,3,4,5}) {
    Execution bad;
    bad.failure = failure;
    assert(!execution_pipeline::run(bad));
    assert(bad.events.size() == size_t(failure + 1));
    assert(bad.events.back() == failure);
    for (int event : bad.events) assert(event < 6);
  }
  Execution bad;
  bad.throw_dispatch = true;
  bool caught = false;
  try { execution_pipeline::run(bad); } catch (const std::runtime_error&) { caught = true; }
  assert(caught && bad.events.back() == 6 && bad.events.size() == 7);

  std::vector<int> events;
  std::multimap<size_t, std::unique_ptr<OwnedBase>> prepared;
  prepared.emplace(3, std::make_unique<Owned>(1, events));
  prepared.emplace(3, nullptr);
  prepared.emplace(3, std::make_unique<Owned>(2, events));
  prepared.emplace(5, std::make_unique<Owned>(3, events));
  auto disabled = [&](auto& owner) { events.push_back(owner->id()); return false; };
  execution_pipeline::run_submissions_at(prepared, 2, disabled);
  assert(events.empty() && prepared.size() == 4);
  execution_pipeline::run_submissions_at(prepared, 3, disabled);
  assert((events == std::vector<int>{1,101,2,102}));
  assert(prepared.size() == 1);
  execution_pipeline::run_submissions_at(prepared, 5, [&](auto& owner) {
    auto local = std::move(owner);
    events.push_back(local->id());
  });
  assert(prepared.empty() && (events == std::vector<int>{1,101,2,102,3,103}));
  // A regular chain and a node-owned fallback may share the event key.
  prepared.emplace(9, std::make_unique<Owned>(7, events));
  auto reserved=prepared.emplace(9, std::make_unique<Owned>(8, events));
  const auto is_reserved=[&](const auto& owner) { return owner.get()==reserved->second.get(); };
  assert(execution_pipeline::find_submission_at(prepared,9,is_reserved)==reserved);
  execution_pipeline::run_submissions_at(prepared,9,disabled,is_reserved);
  assert(prepared.size()==1 && prepared.find(9)==reserved && events.back()==107);
  int callbacks=0;
  auto callback=[&] {
    auto found=execution_pipeline::find_submission_at(prepared,9,is_reserved);
    if(found==prepared.end()) return;
    ++callbacks;
    disabled(found->second);
    prepared.erase(found);
  };
  callback(); callback();
  assert(callbacks==1 && prepared.empty() && events.back()==108);
  events.resize(6);
  prepared.emplace(6, std::make_unique<Owned>(4, events));
  prepared.emplace(6, std::make_unique<Owned>(5, events));
  caught = false;
  try {
    execution_pipeline::run_submissions_at(prepared, 6, [&](auto&) { throw std::runtime_error("prepare failed"); });
  } catch (const std::runtime_error&) { caught = true; }
  assert(caught && prepared.size() == 2 && events.back() == 103);
  prepared.clear();
  assert(events.size() == 8);
  std::sort(events.begin() + 6, events.end());
  assert(events[6] == 104 && events[7] == 105);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "pipeline.cpp", Path(folder) / "pipeline"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            env = dict(os.environ)
            env.pop('XDNA_LAZY_GRAPH_DEBUG', None)
            run = subprocess.run([str(binary)], capture_output=True, text=True, env=env)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertNotIn('RssAnon=', run.stderr)
            env['XDNA_LAZY_GRAPH_DEBUG'] = '1'
            run = subprocess.run([str(binary)], capture_output=True, text=True, env=env)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertRegex(run.stderr, r'executor test contract before prepare_data streams=0 RssAnon=\d+ kB RssShmem=\d+ kB')
            self.assertRegex(run.stderr, r'executor test contract enter load_programs streams=1 RssAnon=\d+ kB RssShmem=\d+ kB')


if __name__ == "__main__":
    unittest.main()
