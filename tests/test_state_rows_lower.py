"""Native lower()/bind() emits exactly three streams per state-rows input.

StateRowsInput::lower must emit one stream per op phase (init, gather,
finish) regardless of batch count; bind() must bind every port once at BO
base zero with per-batch absolute offsets patched by the replay emitter.
Stream keys must equal the python batched_stream_key for the same batches.
"""
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'xdna_train/_designs'))


class StateRowsLowerTest(unittest.TestCase):
    def test_three_streams_per_input_at_growing_sizes(self):
        from state_rows import StateRows, batched_stream_key
        compiler = shutil.which('c++')
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        native = (ROOT / 'xdna_train/_native/chain_executor.inc').read_text()
        start = native.index('struct StateRowsInput {')
        end = native.index('// Keep read authority and its private conversion', start)
        struct = native[start:end]
        cases = []
        for channels in (256, 512):
            read = 200
            base = StateRows(2, channels, 8, 8, read, 0, count=1)
            # Mirror the native per-block 32-step tiling exactly (block
            # ranges may abut with an overlapped tile; the replay treats
            # the constructor's list as authoritative).
            blocks = base.blocks
            batches = []
            for block in range(blocks):
                start = block * base.block_words // 256
                end = (block * base.block_words + (base.wp + 1 + 2 * (8 + 2) * base.wp) * base.row_stride + 255) // 256
                first = start
                while first < end:
                    count = min(32, end - first)
                    batches.append((first, count))
                    first += 32
            self.assertGreater(len(batches), 1, 'need multiple batches')
            for first, count in batches:
                replace(base, first=first, count=count)  # must validate
            shared = replace(base, first=batches[0][0], count=batches[0][1],
                               row_phase='init', row_window=0)
            keys = [batched_stream_key(shared, batches, 0, phase)
                    for phase in ('init', 'gather', 'finish')]
            cases.append((channels, read, batches, keys))
        expected = "\n".join(
            f"{channels} {read} {len(batches)} " + " ".join(keys)
            for channels, read, batches, keys in cases)
        source = r'''
#include "state_rows.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#define TORCH_CHECK(ok, ...) do { if (!(ok)) throw std::runtime_error("check failed: " #ok); } while (false)
struct ShimBo { size_t bytes = 0; };
struct Target { ShimBo* bo; uint64_t off; };
using Targets = std::map<uint32_t, std::vector<Target>>;
namespace program_stream {
struct Stream { std::string family, key, arguments; int selectors = 0; };
using StreamList = std::vector<Stream>;
struct Catalogue {
  std::string submission_key(const std::string&, const std::string& key) const {
    return key;
  }
};
inline Catalogue& catalogue() { static Catalogue instance; return instance; }
}
namespace adam_engine {
struct Packed {
  size_t bytes = 0;
  std::shared_ptr<std::vector<uint8_t>> storage;
  void* ptr = nullptr;
  ShimBo* bo = nullptr;
  ShimBo bos;
};
inline std::shared_ptr<Packed> own_buffer(size_t n) {
  auto out = std::make_shared<Packed>();
  out->bytes = n ? n : 1;
  out->storage = std::make_shared<std::vector<uint8_t>>(out->bytes, 0);
  out->ptr = out->storage->data();
  out->bos.bytes = out->bytes;
  out->bo = &out->bos;
  return out;
}
}
using Conv3x3wPacked = adam_engine::Packed;
inline int shim_bo_sync_to_device(void*) { return 0; }
inline const char* shim_last_error() { return ""; }
struct FakeState {
  size_t bytes = 0;
  size_t values = 0;
  ShimBo storage;
  ShimBo* bo = &storage;
};
using StreamList = program_stream::StreamList;
struct FakeField {
  state_fields::Field field = state_fields::Field::Parameter;
  state_fields::Order order = state_fields::Flat{};
  size_t values = 0;
  size_t first = 0;
  std::shared_ptr<FakeState> state = std::make_shared<FakeState>();
};
struct StateRowsOperand {
  std::shared_ptr<FakeField> field;
  std::optional<state_field_view::View> view;
};
inline bool state_rows_operand_current(const StateRowsOperand&) { return true; }
struct Grid {
  int64_t B = 0, H = 0, W = 0, wp = 0, m_total = 0, read_rows = 0;
  Grid(int64_t b, int64_t h, int64_t w, int64_t rows)
      : B(b), H(h), W(w), wp(w + 2), m_total(b * (h + 2) * (w + 2)), read_rows(rows) {}
  std::shared_ptr<Conv3x3wPacked> out(int64_t, int64_t channels) const {
    const state_rows::Geometry geometry(B, channels, H, W, read_rows);
    return adam_engine::own_buffer(geometry.words * 2);
  }
};
''' + struct + r'''
int main(int argc, char** argv) {
  for (int a = 1; a < argc;) {
    const int64_t channels = std::stoll(argv[a++]);
    const int64_t read = std::stoll(argv[a++]);
    const size_t want_batches = size_t(std::stoul(argv[a++]));
    std::string want_keys[3] = {argv[a++], argv[a++], argv[a++]};
    Grid grid(2, 8, 8, read);
    auto field = std::make_shared<FakeField>();
    field->values = size_t(2) * size_t(channels) * 8 * 8;
    field->state->bytes = field->values * 64;
    field->state->storage.bytes = field->state->bytes;
    field->state->values = field->values;
    StateRowsOperand operand{std::move(field), std::nullopt};
    StateRowsInput input(std::move(operand), grid, channels);
    assert(input.batches.size() == want_batches);
    program_stream::StreamList streams;
    input.lower(streams);
    assert(streams.size() == 3);
    const char* phases[3] = {"init", "gather", "finish"};
    for (size_t i = 0; i < 3; ++i) {
      assert(streams[i].family == "parameter_pack");
      assert(streams[i].key == want_keys[i]);
      const auto& args = streams[i].arguments;
      assert(args.find("--batched-row-batches ") != std::string::npos);
      assert(args.find("--batched-row-base 0") != std::string::npos);
      assert(args.find(std::string("--batched-row-stream-phase ") + phases[i]) != std::string::npos);
    }
    std::vector<Targets> targets(streams.size());
    input.bind(targets);
    for (size_t i = 0; i < 3; ++i) {
      assert(targets[i].size() == 4);
      for (const auto& [port, views] : targets[i]) assert(!views.empty() && views[0].off == 0);
      assert(targets[i].at(2).size() == 2);
    }
    std::cout << "channels " << channels << " batches " << want_batches << " streams 3 ok\n";
  }
  return 0;
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / 'rows.cc', Path(folder) / 'rows'
            cpp.write_text(source)
            built = subprocess.run(
                [compiler, '-std=c++17', '-O1', '-fsanitize=address,undefined',
                 '-fno-pie', '-no-pie', '-I' + str(ROOT / 'xdna_train/_native'),
                 str(cpp), '-o', str(binary)],
                capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            argv = []
            for channels, read, batches, keys in cases:
                argv += [str(channels), str(read), str(len(batches))] + keys
            ran = subprocess.run([str(binary)] + argv, capture_output=True, text=True, timeout=60)
            self.assertEqual(ran.returncode, 0, ran.stderr + ran.stdout)
            self.assertEqual(len(ran.stdout.strip().splitlines()), len(cases))


if __name__ == '__main__':
    unittest.main()
