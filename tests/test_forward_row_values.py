"""Forward aliases retain producer layouts without resolving a device buffer."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ForwardRowValuesTest(unittest.TestCase):
    def test_producer_and_affine_aliases_without_buffers(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "forward_row_values.h"
#include <cassert>
using namespace forward_row_values;
int main() {
  const auto rows = window_inputs::output_rows(18, 324, 128, 51200, 204800);
  assert(rows);
  Value producer{0, *rows, 2, Identity{}};
  const auto normalized = coefficients(producer, 1);
  assert(normalized && normalized->producer == 0 && normalized->blocks == 2);
  assert(std::get<Coefficients>(normalized->transform).stage == 1);
  const auto fused_activation = activation(*normalized, 0.2f);
  assert(fused_activation && fused_activation->producer == 0);
  const auto& fused = std::get<ActivatedCoefficients>(fused_activation->transform);
  assert(fused.stage == 1 && fused.slope == 0.2f);
  assert(std::holds_alternative<Coefficients>(normalized->transform));
  assert(coefficient_stage(*normalized) == 1 && coefficient_stage(*fused_activation) == 1);
  assert(!activation(*fused_activation, 0.f) && !coefficients(*fused_activation, 2));
  const auto zero_stage = coefficients(producer, 0);
  assert(zero_stage && coefficient_stage(*zero_stage).has_value() && *coefficient_stage(*zero_stage) == 0);
  assert(fused_activation->rows.row_stride == rows->row_stride && fused_activation->rows.bytes == rows->bytes);
  const auto activated = activation(producer, 0.f);
  assert(activated && std::get<Activation>(activated->transform).slope == 0.f);
  assert(!coefficient_stage(producer) && !coefficient_stage(*activated));
  assert(!activation(*activated, 0.2f) && !coefficients(*normalized, 2));
  Source outside = Argument{7, 1};
  assert(std::get<Argument>(outside).node == 7 && std::get<Argument>(outside).operand == 1);
  Source transformed = PreparedInput{4};
  assert(std::get<PreparedInput>(transformed).stage == 4);
  Source read = *fused_activation;
  assert(std::get<Value>(read).producer == 0);
  const auto pool_rows = window_inputs::output_rows(18, 324, 256, 51200, 204800);
  Value pool{3, *pool_rows, 1, Identity{}};
  assert(pool.producer == 3 && pool.blocks == 1 && pool.rows.row_stride == 256);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "values.cpp", Path(folder) / "values"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
