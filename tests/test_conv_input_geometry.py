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

    def test_effective_weight_gradient_operands(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "dw_operand_geometry.h"
#include <cassert>
using namespace dw_operand_geometry;
int main() {
  auto direct = plan({2, 96, 12, 10}, {2, 32, 12, 10}, {32, 96, 1, 1}, 1, 0, false);
  assert(direct && std::holds_alternative<Center>(direct->primary.transform) && !direct->stem);
  assert((direct->primary.weight == Shape{32, 96, 3, 3}));
  assert(same_request(direct->request, direct->request));
  auto nested = direct->request;
  nested.weight = direct->primary.weight;
  assert(!same_request(direct->request, nested));
  nested = direct->request; nested.transposed = true;
  assert(!same_request(direct->request, nested));
  nested = direct->request; nested.padding = 1;
  assert(!same_request(direct->request, nested));
  auto odd = plan({2, 96, 17, 11}, {2, 32, 9, 6}, {32, 96, 1, 1}, 2, 0, false);
  assert(odd && std::holds_alternative<Phase00>(odd->primary.transform));
  assert((odd->primary.input == Shape{2, 96, 9, 6}));
  auto four = plan({2, 64, 12, 10}, {2, 128, 6, 5}, {128, 64, 4, 4}, 2, 1, false);
  assert(four && std::holds_alternative<Phases>(four->primary.transform));
  assert((four->primary.input == Shape{2, 256, 6, 5}));
  assert((four->primary.weight == Shape{128, 256, 3, 3}));
  auto transposed = plan({2, 128, 6, 5}, {2, 64, 12, 10}, {128, 64, 4, 4}, 2, 1, true);
  assert(transposed && std::holds_alternative<TransposedPhases>(transposed->primary.transform));
  assert((transposed->primary.input == Shape{2, 256, 6, 5}));
  assert((transposed->primary.gradient == Shape{2, 128, 6, 5}));
  assert((transposed->primary.weight == Shape{128, 256, 3, 3}));
  // Whole 64-channel phases need no padded alternative; narrow ones read the
  // phase run's rows of 64 channels per phase (PaddedPhases, stride 64).
  assert(!four->padded && !transposed->padded);
  auto narrow4 = plan({2, 32, 12, 10}, {2, 64, 6, 5}, {64, 32, 4, 4}, 2, 1, false);
  assert(narrow4 && narrow4->padded && std::get<PaddedPhases>(narrow4->padded->transform).stride == 64);
  assert((narrow4->padded->input == Shape{2, 256, 6, 5}) && (narrow4->padded->gradient == Shape{2, 64, 6, 5}));
  assert((narrow4->padded->weight == Shape{64, 256, 3, 3}));
  for (int64_t c : {3, 32}) {
    auto decoder = plan({2, 64, 6, 5}, {2, c, 12, 10}, {64, c, 4, 4}, 2, 1, true);
    assert(decoder && std::holds_alternative<TransposedPhases>(decoder->primary.transform));
    assert((decoder->primary.input == Shape{2, 4 * c, 6, 5}));
    assert(decoder->padded && std::get<PaddedPhases>(decoder->padded->transform).stride == 64);
    assert((decoder->padded->input == Shape{2, 256, 6, 5}) && (decoder->padded->gradient == Shape{2, 64, 6, 5}));
    assert((decoder->padded->weight == Shape{64, 256, 3, 3}));
  }
  auto resnet = plan({16, 3, 224, 224}, {16, 64, 112, 112}, {64, 3, 7, 7}, 2, 3, false);
  assert(resnet && std::holds_alternative<Columns>(resnet->primary.transform));
  assert((resnet->primary.input == Shape{16, 147, 112, 112}));
  assert(resnet->stem && std::holds_alternative<StemRows>(resnet->stem->transform));
  assert((resnet->stem->input == Shape{16, 64, 112, 112}));
  assert((resnet->stem->weight == Shape{64, 64, 3, 3}));
  auto style = plan({40, 3, 144, 144}, {40, 32, 144, 144}, {32, 3, 9, 9}, 1, 4, false);
  assert(style && style->stem);
  assert((style->primary.input == Shape{40, 243, 144, 144}));
  auto wide = plan({2, 8, 32, 32}, {2, 64, 16, 16}, {64, 8, 7, 7}, 2, 3, false);
  assert(wide && !wide->stem && wide->primary.input[1] == 392);
  assert(!plan({2, 64, 13, 10}, {2, 128, 6, 5}, {128, 64, 4, 4}, 2, 1, false));
  assert(!plan({2, 128, 6, 5}, {2, 64, 13, 10}, {128, 64, 4, 4}, 2, 1, true));
  assert(!plan({2, 96, 17, 11}, {2, 32, 8, 6}, {32, 96, 1, 1}, 2, 0, false));
  assert(!plan({2, 96, 17, 11}, {2, 32, 9, 6}, {32, 95, 1, 1}, 2, 0, false));
  assert(!plan({2, 96, 17, 11}, {3, 32, 9, 6}, {32, 96, 1, 1}, 2, 0, false));
  assert(!plan({2, 64, 12, 10}, {2, 128, 12, 10}, {128, 64, 3, 3}, 1, 1, false));
  assert(!plan({2, 64, 12, 10}, {2, 128, 12, 10}, {128, 64, 1, 1}, 0, 0, false));
  assert(!plan({1, 1, 12, 10}, {1, 1, 12, 10}, {1, 1, 1, 1}, 1,
               std::numeric_limits<int64_t>::max(), false));
  assert(!valid_shape({std::numeric_limits<int64_t>::max(), 2, 1, 1}));
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "dw_geometry.cpp", Path(folder) / "dw_geometry"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
