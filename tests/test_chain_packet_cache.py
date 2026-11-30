"""Host-only test of chain packet reuse with the real BFP16 packer."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class ChainPacketCacheTest(unittest.TestCase):
    def test_reuse_mutation_alias_and_device_holes(self):
        native = Path(__file__).resolve().parents[1] / 'xdna_train' / '_native'
        source = r'''
#include "chain_packet_cache.h"
#include "conv_pack.h"
#include <cassert>
#include <cstring>
#include <stdexcept>

extern "C" void xdna_conv3x3w_pack_weights_bfp16(const uint16_t*, uint8_t*, int, int, int, int);

struct Storage {};
struct Stamp {
  std::weak_ptr<Storage> storage;
  int offset, stride, version, publication;
  bool operator==(const Stamp& b) const {
    auto a = storage.lock();
    return a && a == b.storage.lock() && offset == b.offset && stride == b.stride &&
        version == b.version && publication == b.publication;
  }
};
int main() {
  using Buffer = std::vector<uint8_t>;
  using Cache = chain_packet_cache::Cache<Buffer, Stamp>;
  using Update = chain_packet_cache::Update<Stamp>;
  using Signature = chain_packet_cache::Fields<Stamp>::Signature;
  using Key = chain_packet_cache::Key;
  constexpr size_t obj = 9216;
  Cache cache(100 * obj);
  auto storage = std::make_shared<Storage>();
  Stamp stamp{storage, 0, 1, 0, 1};
  Key layout; layout.add(17, 65, 67);
  int packs = 0, prologues = 0, syncs = 0, allocations = 0;
  auto allocate = [&](size_t bytes) { ++allocations; return std::make_shared<Buffer>(bytes); };
  std::vector<uint16_t> weight(67 * 65 * 9);
  for (size_t i = 0; i < weight.size(); ++i) weight[i] = uint16_t(0x3d00 + (i * 13) % 512);
  auto run = [&](bool fail = false) {
    // Replay one structural slot with different aliases, as a plan cache does.
    auto packet = cache.owned("fwd", 1, layout, 20 * obj, allocate);
    Update update(packet.entry->fields);
    update.field(0, Signature{{}, {stamp}}, [&] {
      ++packs;
      std::vector<uint8_t> taps(18 * obj);
      xdna_conv3x3w_pack_weights_bfp16(weight.data(), taps.data(), 67, 65, 2, 0);
      for (size_t i = 0; i < 2; ++i)
        std::memcpy(packet.buffer->data() + (10 * i + 1) * obj, taps.data() + 9 * i * obj, 9 * obj);
    });
    update.field(1, Signature{layout, {}}, [&] {
      ++prologues;
      for (size_t i = 0; i < 2; ++i) (*packet.buffer)[10 * i * obj] = uint8_t(i + 1);
    });
    update.finish([&] { ++syncs; if (fail) throw std::runtime_error("mock sync failure"); });
    std::vector<uint8_t> reference(18 * obj);
    xdna_conv3x3w_pack_weights_bfp16(weight.data(), reference.data(), 67, 65, 2, 0);
    for (size_t i = 0; i < 2; ++i) {
      assert((*packet.buffer)[10 * i * obj] == i + 1);
      assert(!std::memcmp(packet.buffer->data() + (10 * i + 1) * obj, reference.data() + 9 * i * obj, 9 * obj));
    }
    return packet.buffer.get();
  };
  const auto* address = run();
  assert(run() == address && packs == 1 && prologues == 1 && syncs == 1 && allocations == 1);
  ++stamp.version;
  weight[0] ^= 0x8000;
  assert(run() == address && run() == address && packs == 2 && syncs == 2 && prologues == 1);
  ++stamp.offset;
  run(); assert(packs == 3);
  ++stamp.stride;
  run(); assert(packs == 4);
  ++stamp.publication;
  run(); assert(packs == 5);
  storage = std::make_shared<Storage>(); stamp.storage = storage;
  run(); assert(packs == 6);
  ++stamp.version;
  bool failed = false;
  try { run(true); } catch (const std::runtime_error&) { failed = true; }
  assert(failed);
  run(); assert(packs == 8 && prologues == 2);

  auto device = allocate(20 * obj);
  auto controls = [&] {
    auto packet = cache.device(layout, device);
    Update update(packet.entry->fields);
    update.field(0, Signature{layout, {}}, [&] { ++prologues; (*device)[0] = 5; });
    update.finish([&] { ++syncs; });
  };
  controls();
  (*device)[obj] = 19;  // Adam publishes a tap band, not the prologue hole.
  controls();
  assert(prologues == 3 && (*device)[0] == 5 && (*device)[obj] == 19);
  layout.add(7);
  controls(); assert(prologues == 4);
  device = allocate(20 * obj);
  controls(); assert(prologues == 5);
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            driver = Path(tmp) / 'driver.cpp'
            binary = Path(tmp) / 'driver'
            driver.write_text(source)
            build = subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++20', '-O1', '-fopenmp',
                                    '-I', str(native), str(driver), str(native / 'conv_pack.cpp'),
                                    '-o', str(binary)], capture_output=True, text=True, timeout=40)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20,
                                 env=dict(os.environ, OMP_NUM_THREADS='2'))
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == '__main__':
    unittest.main()
