"""Host-only checks for executor cost attribution and resettable counters."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''
#include "execution_pipeline.h"
#include <cassert>
#include <cstring>
#include <thread>
#include <vector>
using namespace execution_pipeline;
int main() {
  {
    CostScope outer("outer");
    cost_submission(cost_label, 3, false);
    cost_upload(cost_label, 128);
    cost_dispatch(cost_label);
    cost_replay_miss(cost_label, "empty_record", 2);
    cost_replay_miss(cost_label, "pressure_eviction", 1);
    {
      CostScope inner("inner");
      cost_submission(cost_label, 2, false);
      cost_replay(cost_label);
      cost_replay_pieces(cost_label, 1);
      cost_dispatch(cost_label);
    }
    assert(std::strcmp(cost_label, "outer") == 0);
    cost_submission(cost_label, 1, false);
    cost_replay_pieces(cost_label, 2);
    cost_replay_miss(cost_label, "rolling", 1);
    cost_replay_miss(cost_label, "image", 1);
    cost_replay_miss(cost_label, "binding_mismatch", 1);
  }
  assert(cost_label == nullptr);
  cost_submission("optimizer", 5, true);
  std::vector<std::thread> threads;
  for (int i = 0; i < 4; ++i) threads.emplace_back([] {
    CostScope scope("parallel");
    for (int j = 0; j < 1000; ++j) cost_dispatch(cost_label);
  });
  for (auto& thread : threads) thread.join();
  assert(costs.at("outer").executions == 1 && costs.at("outer").submissions == 2);
  assert(costs.at("outer").actions == 4 && costs.at("outer").instruction_bytes == 128);
  assert(costs.at("outer").dispatch_pieces == 1 && costs.at("outer").replays == 0);
  assert(costs.at("inner").executions == 1 && costs.at("inner").actions == 2);
  assert(costs.at("inner").replays == 1 && costs.at("inner").instruction_bytes == 0);
  assert(costs.at("inner").replayed_pieces == 1 && costs.at("inner").replay_misses.empty());
  assert(costs.at("outer").replayed_pieces == 2 && costs.at("outer").replay_misses.size() == 5);
  assert(costs.at("outer").replay_misses.at("empty_record") == 2);
  for (const auto* reason : {"rolling", "pressure_eviction", "image", "binding_mismatch"})
    assert(costs.at("outer").replay_misses.at(reason) == 1);
  assert(costs.at("optimizer").executions == 1 && costs.at("optimizer").actions == 5);
  assert(costs.at("parallel").executions == 4 && costs.at("parallel").dispatch_pieces == 4000);
  { std::lock_guard<std::mutex> lock(cost_mutex); costs.clear(); }
  assert(costs.empty());
}
'''


class ExecutorCost(unittest.TestCase):
    def test_counters(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'cost.cpp'
            binary = Path(directory) / 'cost'
            source.write_text(SOURCE)
            subprocess.run(['g++', '-std=c++20', '-pthread', '-I', str(ROOT / 'xdna_train/_native'),
                            str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    unittest.main()
