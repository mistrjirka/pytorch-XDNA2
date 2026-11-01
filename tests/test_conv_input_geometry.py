"""Convolution boundary transforms have shape-only plans, before data work."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ConvInputGeometryTest(unittest.TestCase):
    def test_stem_and_im2col_geometry_without_tensor_materialization(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "conv_input_geometry.h"
#include <cassert>
using namespace conv_input_geometry;
int main() {
  const Shape x{16, 3, 224, 224}, w{64, 3, 7, 7};
  const auto resnet = plan(x, w, {2, 2}, {3, 3}, true);
  assert((resnet.input == Shape{16, 64, 112, 112}));
  assert((resnet.weight == Shape{64, 64, 3, 3}));
  const auto& shift = std::get<StemShift>(resnet.transform);
  assert(shift.first == -2 && shift.groups == 2 && shift.channels == 48);
  const auto style = plan({40, 3, 144, 144}, {32, 3, 9, 9}, {1, 1}, {4, 4}, true);
  assert((style.input == Shape{40, 64, 144, 144}));
  assert(std::get<StemShift>(style.transform).channels == 27);
  const auto wide = plan({16, 8, 224, 224}, {64, 8, 7, 7}, {2, 2}, {3, 3}, true);
  assert(std::holds_alternative<Im2col>(wide.transform));
  assert((wide.input == Shape{16, 392, 112, 112}));
  assert((wide.weight == Shape{64, 392, 1, 1}));
  const auto axes = plan(x, w, {2, 1}, {3, 3}, true);
  assert(std::holds_alternative<Im2col>(axes.transform));
  assert((axes.input == Shape{16, 147, 112, 224}));
  const auto host = plan(x, w, {2, 2}, {3, 3}, false);
  assert(std::holds_alternative<Im2col>(host.transform));
  assert((host.weight == Shape{64, 147, 1, 1}));
  assert(floor_div(-3, 2) == -2 && floor_div(3, 2) == 1);
  bool rejected = false;
  try { plan(x, w, {0, 1}, {3, 3}, true); } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  rejected = false;
  try { plan(x, {64, 4, 7, 7}, {1, 1}, {3, 3}, true); } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  rejected = false;
  try { output_axis(1, 7, 1, 0); } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  rejected = false;
  try { channel_product(std::numeric_limits<int64_t>::max(), 2); } catch (const std::overflow_error&) { rejected = true; }
  assert(rejected);
  rejected = false;
  try { output_axis(224, 7, 2, std::numeric_limits<int64_t>::max()); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "geometry.cpp", Path(folder) / "geometry"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
