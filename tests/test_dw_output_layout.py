"""Actual dW output adapter against logical-coordinate oracle. CPU only."""
import ast
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DwOutputLayoutTests(unittest.TestCase):
    def test_actual_adapter_and_partial_tiles(self):
        native = (ROOT / 'xdna_train/_native/torch_xdna_device.cpp').read_text()
        begin = native.index('  static dw_output_layout::Pass describe_output_pass(')
        end = native.index('  static void unpack_pass(', begin)
        adapter = native[begin:end]
        native_columns = re.search(r'constexpr int kDwStride2Cols\[6\]\[2\] = .*?;', native).group()
        compiler = ast.parse((ROOT / 'xdna_train/_designs/conv3x3w_dw.py').read_text())
        columns = next(ast.literal_eval(node.value) for node in compiler.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == 'S2_COLS' for target in node.targets))
        expected_columns = ','.join('{' + str(phase) + ',' + str(row) + '}' for phase, row in columns)
        cpp = r'''
#include "dw_output_layout.h"
#include "dw_stream.h"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <type_traits>
#include <vector>
using Conv3x3wDwPlan = dw_stream::Plan;
NATIVE_COLUMNS
struct Runtime {
  static constexpr int64_t kMaxChunks = dw_stream::kMaxChunks;
  static constexpr int64_t kCols = dw_output_layout::columns;
  static int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }
ADAPTER
};
constexpr int expected_columns[6][2] = {EXPECTED_COLUMNS};

void check(int64_t cin, int64_t cout, bool stride2) {
  Conv3x3wDwPlan plan;
  plan.cin = cin; plan.cout = cout; plan.stride2 = stride2;
  plan.chunks = (cin + 63) / 64; plan.cochunks = (cout + 63) / 64;
  const int64_t in_passes = stride2 ? plan.chunks / 4 : (plan.chunks + 1) / 2;
  const int64_t out_passes = (plan.cochunks + 1) / 2;
  std::vector<int64_t> expected(size_t(cin * cout * 9), -1), actual(expected);
  for (int64_t ip = 0; ip < in_passes; ++ip)
    for (int64_t op = 0; op < out_passes; ++op) {
      const size_t pass = size_t(ip * out_passes + op);
      const auto layout = Runtime::describe_output_pass(plan, pass);
      assert(layout.output_values() == cin * cout * 9);
      int64_t previous = -1;
      layout.for_each_value([&](int64_t source, int64_t destination) {
        assert(source > previous && source < dw_output_layout::pass_values);
        previous = source;
        assert(destination >= 0 && destination < layout.output_values());
        assert(actual[size_t(destination)] == -1);
        actual[size_t(destination)] = int64_t(pass) * dw_output_layout::pass_values + source;
      });
      // Inverse oracle starts in logical [co,ci,dy,dx] order. Decode the
      // producing worker and its independent lane/stride contributions.
      for (int64_t co = op * 128; co < std::min(cout, op * 128 + 128); ++co)
        for (int64_t ci = 0; ci < cin; ++ci)
          for (int64_t dy = 0; dy < 3; ++dy)
            for (int64_t dx = 0; dx < 3; ++dx)
              for (int col = 0; col < 6; ++col) {
                const int64_t start = stride2 ? (expected_columns[col][0] * (plan.chunks / 4) + ip) * 64
                                             : (2 * ip + col / 3) * 64;
                const int64_t kernel_row = stride2 ? expected_columns[col][1] : col % 3;
                if (ci < start || ci - start >= 64 || dy != kernel_row) continue;
                const int64_t local_ci = ci - start, local_co = co - op * 128;
                const int64_t source = int64_t(col) * 24576 + (local_co / 32) * 6144 + dx * 2048 +
                    (local_ci / 8) * 256 + ((local_co % 32) / 8) * 64 + (local_ci % 8) * 8 + local_co % 8;
                const size_t destination = size_t(((co * cin + ci) * 3 + dy) * 3 + dx);
                assert(expected[destination] == -1);
                expected[destination] = int64_t(pass) * dw_output_layout::pass_values + source;
              }
    }
  assert(actual == expected);
  std::cout << cin << ' ' << cout << ' ' << stride2 << " exact output coordinates\n";
}

int main() {
  static_assert(!std::is_default_constructible_v<dw_output_layout::Pass>);
  check(3, 64, false); check(64, 4, false); check(65, 35, false);
  check(195, 129, false); check(256, 256, true);
  std::array<dw_output_layout::Column, 6> columns{{{0,0},{0,1},{0,2},{64,0},{64,1},{64,2}}};
  int calls = 0;
  auto reject = [&](auto create) {
    bool rejected = false;
    try { create().for_each_value([&](auto, auto) { ++calls; }); }
    catch (const std::invalid_argument&) { rejected = true; }
    catch (const std::out_of_range&) { rejected = true; }
    assert(rejected && calls == 0);
  };
  reject([&] { return dw_output_layout::Pass{0,64,0,columns}; });
  reject([&] { return dw_output_layout::Pass{64,-1,0,columns}; });
  reject([&] { return dw_output_layout::Pass{64,64,-1,columns}; });
  reject([&] { return dw_output_layout::Pass{64,256,32,columns}; });
  reject([&] { return dw_output_layout::Pass{64,64,64,columns}; });
  reject([&] { return dw_output_layout::Pass{INT64_MAX,64,0,columns}; });
  auto invalid = columns; invalid[0].kernel_row = 3;
  reject([&] { return dw_output_layout::Pass{64,64,0,invalid}; });
  invalid = columns; invalid[0].input_first = 1;
  reject([&] { return dw_output_layout::Pass{64,64,0,invalid}; });
  invalid = columns; invalid[1] = invalid[0];
  reject([&] { return dw_output_layout::Pass{64,64,0,invalid}; });
  for (auto& column : invalid) column.input_first = 128;
  reject([&] { return dw_output_layout::Pass{64,64,0,invalid}; });
  Conv3x3wDwPlan empty;
  reject([&] { return Runtime::describe_output_pass(empty, 0); });
  empty.cin = 64; empty.cout = 64; empty.chunks = 1; empty.cochunks = 1;
  reject([&] { return Runtime::describe_output_pass(empty, 1); });
  empty.stride2 = true;
  reject([&] { return Runtime::describe_output_pass(empty, 0); });
  // The description owns its column metadata and no data-buffer lifetime.
  const dw_output_layout::Pass retained{3,4,0,columns};
  columns[0].kernel_row = 2;
  std::vector<int64_t> destinations;
  retained.for_each_value([&](auto, auto destination) { destinations.push_back(destination); });
  assert(destinations.size() == 3 * 4 * 9);
  std::sort(destinations.begin(), destinations.end());
  for (size_t i = 0; i < destinations.size(); ++i) assert(destinations[i] == int64_t(i));
}
'''.replace('NATIVE_COLUMNS', native_columns).replace('ADAPTER', adapter).replace('EXPECTED_COLUMNS', expected_columns)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'layout.cpp'
            binary = Path(directory) / 'layout'
            source.write_text(cpp)
            subprocess.run(['c++', '-std=c++20', '-O0', '-g', '-fsanitize=address,undefined',
                            '-fno-omit-frame-pointer', '-I', str(ROOT / 'xdna_train/_native'),
                            str(source), '-o', str(binary)], check=True, timeout=60)
            subprocess.run([str(binary)], check=True, timeout=30,
                           env={**os.environ, 'ASAN_OPTIONS': 'detect_leaks=0'})


if __name__ == '__main__':
    unittest.main()
