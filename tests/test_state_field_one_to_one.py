"""check_one_to_one gives inverse()'s verdict for random and edge-case strided views."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

SOURCE = r'''
#include "state_field_view.h"
#include <cassert>
#include <cstdio>
#include <random>
using state_field_view::View;
static int verdict(void (*f)(const View&), const View& v) {
  try { f(v); return 1; } catch (const std::invalid_argument&) { return 0; }
}
int main() {
  auto exact = [](const View& v) { (void)v.inverse(); };
  auto fast = [](const View& v) { v.check_one_to_one(); };
  // Overlap, zero stride, interleaved (injective but not stride-sorted), transpose, slices.
  const View cases[] = {View{8,0,{2,2},{1,1}}, View{8,0,{2,3},{0,1}}, View{12,0,{2,3},{3,2}},
                        View{12,0,{3,2},{2,3}}, View{24,0,{2,3,4},{1,8,2}}, View{96,3,{2,3},{20,2}},
                        View{20,0,{2,2,2},{1,2,4}}, View{20,1,{4},{5}}, View{10,0,{2,2},{4,5}}};
  int accepted = 0;
  for (const auto& v : cases) {
    assert(verdict(exact, v) == verdict(fast, v));
    accepted += verdict(fast, v);
  }
  assert(accepted > 0 && accepted < int(sizeof(cases) / sizeof(cases[0])));
  std::mt19937 rng(7);
  int checked = 0, injective = 0;
  for (int i = 0; i < 20000; ++i) {
    const int rank = 1 + rng() % 3;
    std::vector<int64_t> sizes(rank), strides(rank);
    int64_t last = 0;
    for (int a = 0; a < rank; ++a) {
      sizes[a] = 1 + rng() % 4;
      strides[a] = rng() % 7;
      last += (sizes[a] - 1) * strides[a];
    }
    const int64_t offset = rng() % 3, root = offset + last + 1 + rng() % 3;
    const View v{root, offset, sizes, strides};
    const int e = verdict(exact, v);
    assert(e == verdict(fast, v));
    injective += e;
    ++checked;
  }
  assert(injective > 1000 && injective < checked - 1000);
  std::printf("ok %d %d\n", checked, injective);
}
'''


class StateFieldOneToOneTest(unittest.TestCase):
    def test_fast_check_matches_exact_inverse(self):
        with tempfile.TemporaryDirectory() as directory:
            cpp = Path(directory) / 'one_to_one.cpp'
            binary = cpp.with_suffix('')
            cpp.write_text(SOURCE)
            built = subprocess.run(['c++', '-std=c++17', '-O1', '-fsanitize=address,undefined',
                                    '-I' + str(ROOT / 'xdna_train/_native'), str(cpp), '-o', str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertTrue(run.stdout.startswith('ok '), run.stdout)


if __name__ == '__main__':
    unittest.main()
