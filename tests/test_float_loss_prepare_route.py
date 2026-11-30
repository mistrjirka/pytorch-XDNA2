"""Exercise the native Float executor's direct/folded frame admission on host."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class FloatLossPrepareRoute(unittest.TestCase):
    def test_matrix_widen_requests_compact_egress_only_for_exact_fresh_writer(self):
        native = Path(__file__).resolve().parents[1] / 'xdna_train/_native'
        source = (native / 'float_loss_execution.inc').read_text()
        method = source[source.index('  void declare_input_formats('):source.index('  void declare_values(')]
        cpp = r'''
#include <cassert>
#include <memory>
#include "float_loss_plan.h"
#include "float_device_layout.h"
#include "row_declarations.h"
struct Base { virtual void declare_input_formats(row_declarations::Table&) const=0; };
struct Exec: Base {
  float_loss_plan::Operation operation{float_loss_plan::Mode::Widen, float_loss_plan::Reduction::None,
      800, {}, std::nullopt, true};
  const step_graph::Dataflow* provenance;
  std::vector<step_graph::Read> reads;
  size_t node=1;
METHOD
};
int main() {
  using namespace step_graph;
  using row_declarations::Formats;
  Tensor matrix;
  matrix.sid=1;matrix.dtype="BFloat16";matrix.xdna=true;matrix.sizes={8,100};matrix.strides={100,1};
  Dataflow flow;
  flow.writes={{Write{matrix, Output{0}}},{}};
  flow.reads={{},{Read{matrix, {0,{}}, 0}}};
  const auto requested=[&]() {
    Exec exec;exec.provenance=&flow;exec.reads=flow.reads[1];
    row_declarations::Table table;
    exec.declare_input_formats(table);table.resolve_consumers(flow);
    return table.accepted_output({0,0});
  };
  assert(requested()==Formats::Planar);
  flow.writes[0][0].view.sizes={8,100,1,1};
  flow.writes[0][0].view.strides={100,1,1,1};
  assert(requested()==Formats::Raster);
  flow.writes[0][0]={matrix,AliasedOutput{0,{0,{}}}};
  assert(requested()==Formats::Raster);
}
'''.replace('METHOD', method)
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / 'matrix_widen'
            subprocess.run(['c++', '-std=c++20', '-I', str(native), '-x', 'c++', '-', '-o', str(binary)],
                           input=cpp, text=True, check=True)
            subprocess.run([str(binary)], check=True)

    def test_direct_stream_skips_frames_and_folded_snapshot_keeps_batches(self):
        native = Path(__file__).resolve().parents[1] / 'xdna_train/_native'
        source = (native / 'float_loss_execution.inc').read_text()
        tail = source.split('    // One frame pair for the single batch covering all chunks.\n', 1)[1]
        tail = tail.split('\n  void lower()', 1)[0]
        snapshot = source.split('  RowRecipe snapshot_row_recipe() override {', 1)[1].split('\n  }', 1)[0]
        chain = (native / 'chain_executor.inc').read_text()
        row_recipe = chain.split('  using RowRecipe = ', 1)[1].split('  virtual RowRecipe snapshot_row_recipe()', 1)[0]
        row_recipe = 'using RowRecipe = ' + row_recipe.replace('ExecBase', 'Base')
        cpp = r'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <tuple>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>
#define TORCH_CHECK(ok, msg) if (!(ok)) throw std::runtime_error(msg)
namespace float_loss_plan { constexpr size_t input_bytes=16, output_bytes=8; }
struct Bo { size_t bytes; void* ptr; };
struct Base {
  std::vector<int> program_stages;
  ROW_RECIPE
};
struct Exec : Base {
  int operation=0, row_parent=0, row_layout=0, row_source=0;
  struct Chunk { std::vector<char> controls; };
  struct Batch { size_t count, first; };
  std::vector<Chunk> chunks;
  std::vector<Batch> batches;
  std::optional<int> mean_stream,mse_stream,direct_cast;
  bool direct_div_out() const { return false; }
  bool compact_producer=false;
  struct Frame { std::shared_ptr<Bo> input, output; };
  std::vector<Frame> frames;
  char memory[32]{};
  int allocations=0, syncs=0;
  auto acquire_npu_out(size_t bytes) { ++allocations; return std::make_shared<Bo>(Bo{bytes,memory}); }
  void sync(const std::shared_ptr<Bo>&) { ++syncs; }
  RowRecipe snapshot_row_recipe() { SNAPSHOT }
  bool prepare_frames() {
TAIL
};
int main() {
  Exec mean; mean.mean_stream=1;
  assert(mean.prepare_frames() && mean.allocations==0 && mean.frames.empty());
  Exec mse; mse.mse_stream=1;
  assert(mse.prepare_frames() && mse.allocations==0 && mse.frames.empty());
  mse.batches.push_back({1,0});
  try { mse.prepare_frames(); assert(false); } catch (const std::runtime_error&) {}
  assert(mse.allocations==0);
  Exec cast, replay_cast; cast.direct_cast=7; cast.compact_producer=true; cast.row_source=3;
  cast.snapshot_row_recipe()(replay_cast);
  assert(replay_cast.direct_cast==7 && replay_cast.row_source==3 && replay_cast.compact_producer && replay_cast.prepare_frames() && replay_cast.allocations==0);
  Exec folded; folded.chunks.push_back({std::vector<char>(16, 42)});
  try { folded.prepare_frames(); assert(false); } catch (const std::runtime_error&) {}
  folded.batches.push_back({1,0});
  folded.program_stages = {1, 2, 3};
  Exec replay;
  folded.snapshot_row_recipe()(replay);
  assert(replay.program_stages==folded.program_stages && replay.batches.size()==1);
  assert(replay.prepare_frames() && replay.allocations==2 && replay.syncs==1 && replay.frames.size()==1);
  assert(std::all_of(replay.memory,replay.memory+16,[](char x){return x==42;}));
}
'''.replace('TAIL', tail).replace('SNAPSHOT', snapshot).replace('ROW_RECIPE', row_recipe)
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / 'prepare_route'
            subprocess.run(['c++', '-std=c++20', '-x', 'c++', '-', '-o', str(binary)],
                           input=cpp, text=True, check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    unittest.main()
