"""A window source list fixes the stream, weight slots and binding order."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class WindowInputsTest(unittest.TestCase):
    def test_layout_preserves_dense_identity_phases_and_padding_contracts(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "window_inputs.h"
#include <cassert>
#include <type_traits>
#include <limits>
using namespace window_inputs;
int main() {
  assert(rows_bytes(4, 128) == 1024);
  assert(!rows_bytes(0, 128) && !rows_bytes(4, 0) && !rows_bytes(-1, 128));
  assert(!rows_bytes(std::numeric_limits<int64_t>::max(), 2));
  assert(!rows_bytes(std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max()));
  if (sizeof(size_t) == 8)
    assert(rows_bytes(std::numeric_limits<int64_t>::max(), 1) == std::numeric_limits<size_t>::max() - 1);

  std::shared_ptr<int> slot;
  const auto declared = value_slot(slot);
  auto unbound = [&] {
    bool rejected = false;
    try { bound_value(declared); } catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);
  };
  unbound();
  slot = std::make_shared<int>(42);
  assert(*bound_value(declared) == 42 && slot.use_count() == 1);
  std::weak_ptr<int> previous = slot;
  slot = std::make_shared<int>(19);
  assert(previous.expired() && *bound_value(declared) == 19);
  const std::vector<ValueSlot<int>> table{declared};
  assert(&bound_value(table[0]) == &slot);
  slot.reset();
  unbound();
  static_assert(std::is_invocable_v<decltype(&value_slot<int>), std::shared_ptr<int>&>);
  static_assert(!std::is_invocable_v<decltype(&value_slot<int>), std::shared_ptr<int>&&>);
  const auto produced = output_rows(18, 324, 128, 51200, 2 * 51200 * 2);
  assert(produced && produced->base == 19 * 128 && produced->margin == 19);
  auto storage = *produced;
  const auto narrow_output = output_rows(18, 324, 64, 25600, 25600 * 2);
  assert(narrow_output && narrow_output->base == 19 * 64 && narrow_output->row_stride == 64);
  const auto pool_output = output_rows(18, 324, 256, 51200, 2 * 51200 * 2);
  assert(pool_output && pool_output->base == 19 * 256 && pool_output->block_stride == 51200);
  assert(!output_rows(18, 324, 128, 51200, 324 * 128 * 2 - 2));
  assert(!output_rows(std::numeric_limits<int64_t>::max(), 1, 128, 51200, 2 * 51200 * 2));
  assert(!output_rows(18, 1, std::numeric_limits<int64_t>::max(), 51200, 2 * 51200 * 2));
  const auto allocation = output_buffer(storage, 2, 51200 * 2, 19 * 128 * 2, (19 + 324) * 128 * 2);
  assert(allocation);
  const auto [head0, tail0] = allocation->clear_ranges(0);
  const auto [head1, tail1] = allocation->clear_ranges(1);
  assert(head0.offset == 0 && head0.bytes == 19 * 128 * 2);
  assert(tail0.offset == (19 + 324) * 128 * 2 && tail0.offset + tail0.bytes == 51200 * 2);
  assert(head1.offset == 51200 * 2 && tail1.offset == head1.offset + tail0.offset);
  assert(tail1.offset + tail1.bytes == storage.bytes);
  assert(!output_buffer(storage, 0, 51200 * 2, 0, 0));
  assert(!output_buffer(storage, 2, 51200 * 2, 20, 19));
  assert(!output_buffer(storage, 2, 51200 * 2, 0, 51200 * 2 + 1));
  assert(!output_buffer(storage, 3, 51200 * 2, 0, 0));
  bool invalid_block = false;
  try { allocation->clear_ranges(2); } catch (const std::out_of_range&) { invalid_block = true; }
  assert(invalid_block);
  RowRead read{18, 324, 128, 384, 0};
  assert(read_offset(storage, read) == 0);
  auto slice = storage;
  slice.base += 64;
  read.channels = 64;
  assert(read_offset(slice, read) == 128);
  read.channels = 256;
  read.block = 1;
  assert(read_offset(storage, read) == 51200 * 2);
  read.block = 0;
  auto short_buffer = storage;
  short_buffer.bytes = (384 * 128 - 1) * 2;
  assert(!read_offset(short_buffer, read));
  auto invalid_rows = storage;
  invalid_rows.base = -1;
  assert(!read_offset(invalid_rows, read));
  invalid_rows = storage;
  invalid_rows.margin = 20;
  assert(!read_offset(invalid_rows, read));
  invalid_rows = storage;
  invalid_rows.row_stride = 64;
  assert(!read_offset(invalid_rows, read));
  invalid_rows = storage;
  invalid_rows.strips = 2;
  assert(!read_offset(invalid_rows, read));
  read.wp = 20;
  assert(!read_offset(storage, read));
  read.wp = 18;
  read.read_rows = std::numeric_limits<int64_t>::max();
  assert(!read_offset(storage, read));
  read.read_rows = 384;
  read.block = std::numeric_limits<int64_t>::max();
  assert(!read_offset(storage, read));
  read.block = -1;
  assert(!read_offset(storage, read));
  Inputs inputs{{StageRows{3, 0, false}, 2, 128, Weights::Dense, false}};
  auto normal = layout(inputs);
  assert(normal.chunks == 2 && normal.dense_objects == 18 && normal.direct_dense);
  assert(normal.identity_objects == 0 && normal.prologue_mask == 0);
  inputs.push_back({BufferRows{0}, 2, 128, Weights::Identity, false});
  inputs.push_back({TensorRows{0}, 2, 256, Weights::Identity, false});
  const auto sum = layout(inputs);
  assert(sum.chunks == 6 && sum.dense_chunks == 2 && sum.identity_chunks == 4);
  assert(sum.dense_objects == 18 && sum.identity_objects == 4 && !sum.direct_dense);
  assert((sum.sources == std::vector<std::pair<int64_t, int64_t>>{{2, 128}, {2, 128}, {2, 256}}));
  assert(std::get<StageRows>(inputs[0].source).stage == 3);
  assert(std::get<TensorRows>(inputs[2].source).value == 0);
  assert(std::get<BufferRows>(inputs[1].source).value == 0);
  for (auto& input : inputs) input.prologue = true;
  const auto masked = layout(inputs);
  assert(masked.prologue_mask == 3 && masked.dense_objects == 20 && masked.identity_objects == 8);
  const auto up = layout({{BufferRows{0}, 8, 512, Weights::Identity, true},
                          {StageRows{4, 1, true}, 2, 128, Weights::Identity, true}});
  assert(up.chunks == 10 && up.dense_chunks == 0 && up.identity_objects == 20);
  assert(up.prologue_mask == 2 && !up.direct_dense && up.sources[0].second == 512);
  const auto narrow = layout({{BufferRows{0}, 1, 64, Weights::Identity, false}});
  assert(narrow.chunks == 1 && narrow.identity_objects == 1 && !narrow.direct_dense);
  const auto blocks = layout({{StageRows{3, 0, false}, 2, 128, Weights::Dense, false},
                              {StageRows{3, 1, false}, 2, 128, Weights::Dense, false}});
  assert(blocks.dense_chunks == 4 && blocks.dense_objects == 36 && !blocks.direct_dense);
  auto invalid = [](Inputs values) {
    bool rejected = false;
    try { layout(values); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  };
  invalid({});
  invalid({{BufferRows{0}, 0, 128, Weights::Identity, false}});
  invalid({{BufferRows{0}, 2, 0, Weights::Identity, false}});
  invalid({{BufferRows{0}, 2, 128, Weights::Identity, false}, {StageRows{3, 0, false}, 2, 128, Weights::Dense, false}});
  inputs[2].prologue = false;
  invalid(inputs);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "inputs.cpp", Path(folder) / "inputs"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
