"""Relocation preserves stream words except checked DDR address patches."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class InstructionBindingTest(unittest.TestCase):
    def test_argument_regions_missing_bindings_and_64_bit_offsets(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "instruction_binding.h"
#include <cassert>
#include <stdexcept>
int main() {
  const uint64_t offset = instruction_binding::kRegion + 48;
  std::vector<uint32_t> words{1,2,3,4, 7,8,9, 0x81,48,0,0,0,0,0,0,4,0,uint32_t(offset),uint32_t(offset >> 32)};
  const auto original = words;
  instruction_binding::relocate(words, uint64_t(1) << 32, [](uint32_t argument, size_t region) -> std::optional<uint64_t> {
    assert(argument == 4 && region == 1);
    return (uint64_t(3) << 32) + 64;
  });
  assert(words[15] == 0 && words[17] == 112 && words[18] == 2);
  for (size_t i = 0; i < words.size(); ++i)
    if (i != 15 && i != 17 && i != 18) assert(words[i] == original[i]);
  auto absent = original;
  instruction_binding::relocate(absent, 0, [](auto, auto) -> std::optional<uint64_t> { return std::nullopt; });
  assert(absent == original);
  bool rejected = false;
  try {
    instruction_binding::relocate(absent, 0, [](auto, auto) -> std::optional<uint64_t> { throw std::out_of_range("unbound region"); });
  } catch (const std::out_of_range&) { rejected = true; }
  assert(rejected && absent == original);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "binding.cpp", Path(folder) / "binding"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
