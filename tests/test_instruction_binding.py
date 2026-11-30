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

  using namespace instruction_binding;
  // C=4096: the old port 1 offset (16<<28) truncated to zero. Keep
  // every block distinct, including operands with original subregions.
  constexpr uint64_t device = uint64_t(1) << 40;
  static_assert(kWindowBlocks == 32 && kWindowBanks == 2);
  static_assert(uint32_t(16*kRegion) == 0);
  std::vector<uint32_t> batch(4);
  for (unsigned block = 0; block < kWindowBlocks; ++block) {
    const auto patch = window_block_patch(1, block, 3, 48);
    batch.insert(batch.end(), {0x81,48,0,0,0,0,0,0,patch.port,0,patch.offset,0});
  }
  unsigned visited = 0;
  relocate_offsets(batch, device, [&](uint32_t port, uint64_t encoded) -> std::optional<uint64_t> {
    const auto bank = (port/kPhysicalPorts-1) % kWindowBanks;
    const auto subregion = (port/kPhysicalPorts-1) / kWindowBanks;
    const auto block = bank*kRegionsPerPort + encoded/kRegion;
    assert(port%kPhysicalPorts == 1 && subregion == 3 && block == visited++);
    return device + block*4096 + checked_bo_offset(64, encoded%kRegion, 4096);
  });
  assert(visited == 32);
  for (unsigned block = 0; block < kWindowBlocks; ++block) {
    const size_t i = 4 + 12*block;
    assert(batch[i+8] == 0 && batch[i+10] == block*4096 + 112 && batch[i+11] == 0);
  }
  for (const auto bad : {uint64_t(4096-64), uint64_t(1)<<32}) {
    rejected = false;
    try { checked_bo_offset(64, bad, 4096); }
    catch (const std::out_of_range&) { rejected = true; }
    assert(rejected);
  }
  // The bank formula is unchanged, so blocks 0..31 patch exactly as
  // before; admission extends to the real port limit (port 1, view 0:
  // 5*(1 + block/16) + 1 < 165, i.e. 512 blocks, far beyond the engine's
  // 32-block usual maximum). Pin the exact boundary.
  window_block_patch(1, 511, 0, 0);
  // VGG's 65 chunks have 33 source views. Block zero's resident patch
  // for view 32 must encode the view in the port rather than in the I32.
  const auto wide=window_block_patch(0,0,32,64);
  assert(wide.port==5*(1+32*2) && wide.offset==64);
  const auto last=window_block_patch(0,31,32,64);
  assert(last.port==wide.port+5 && last.offset==15*kRegion+64);
  const auto bias_view=kBiasScatterViews-1;
  const auto bias=wide_physical_patch(kWindowLogicalPortEnd+bias_view*kPhysicalPorts+2,128);
  assert(bias && bias->first==2 && bias->second==uint64_t(bias_view)*kRegion+128);
  assert(!wide_physical_patch(kWidePhysicalPortEnd,0));
  rejected = false;
  try { window_block_patch(1, 512, 0, 0); }
  catch (const std::out_of_range&) { rejected = true; }
  assert(rejected);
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
