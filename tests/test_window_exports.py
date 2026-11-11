"""Native export packets of production window streams (window_exports.h)."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

NATIVE = Path(__file__).resolve().parents[1] / "xdna_train/_native"
SOURCE = r'''
#include "window_exports.h"
#include <cassert>
#include <cstdint>
#include <vector>
using namespace window_exports;
using unary_parameters::Export;
template <class F> bool rejects(F f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; }
int main() {
  std::vector<uint32_t> o(unary_export_packet::object_words, 0xdeadbeef);
  window_stream::Descriptor conv; conv.groups = 2; conv.wp = 18; conv.chunks = 1; conv.in_cin = 64;
  conv.exports = 2; conv.tanh = true;
  const Grid grid{18, 16, 12 * 18 * 18};
  write_packet(o.data(), conv, grid, 100, {{unary_parameters::Copy{}, 0, 100}, {unary_parameters::Tanh{}, 61, 39}});
  // Header per half: wp, image rows, total, bf16 1.0 bits, valid channels of the half.
  for (uint32_t half = 0; half < 2; ++half) {
    const auto* h = o.data() + half * 1024 + 768;
    assert(h[0] == 18 && h[1] == 18 * 18 && h[2] == 12 * 18 * 18 && h[3] == 0x3f800000u);
    assert(h[4] == (half ? 36u : 64u) && h[5] == 0 && h[7] == 7 && h[8] == 2);
    assert(h[9] == 128 && h[10] == 2048 && h[11] == 0 && h[12] == 1 && h[13] == 1);
  }
  const auto tanh = unary_export_packet::read(o.data(), 1);
  assert(tanh.mode == unary_export_packet::Mode::Tanh && tanh.first == 61 && tanh.channels == 39);
  assert(o[100] == 0);  // the rest of the object is cleared, not left from an earlier upload
  window_stream::Descriptor narrow = conv; narrow.narrow = true;
  write_packet(o.data(), narrow, grid, 40, {{unary_parameters::Copy{}, 0, 40}, {unary_parameters::Tanh{}, 3, 37}});
  assert(o[768 + 4] == 40 && o[1024 + 768 + 4] == 0 && o[768 + 9] == 64 && o[768 + 10] == 4096 && o[768 + 11] == 2048);
  window_stream::Descriptor sum; sum.groups = 1; sum.wp = 18; sum.chunks = 1; sum.add = 2;
  sum.srcs = {{1, 64}, {1, 64}}; sum.exports = 1; sum.clamp = true;
  write_packet(o.data(), sum, grid, 64, {{unary_parameters::Clamp{unary_parameters::Lower{0}}, 0, 64}});
  assert(o[768 + 9] == 64 && o[768 + 10] == 4096 && o[768 + 11] == 64 && o[768 + 12] == 2);
  // An operation the stream's image does not compile, a count other than the
  // stream's, columns past the source and modes without an export tile fail.
  assert(rejects([&] { write_packet(o.data(), conv, grid, 100, {{unary_parameters::Copy{}, 0, 100}, {unary_parameters::Sigmoid{}, 0, 4}}); }));
  assert(rejects([&] { write_packet(o.data(), conv, grid, 100, {{unary_parameters::Tanh{}, 0, 4}}); }));
  assert(rejects([&] { write_packet(o.data(), conv, grid, 100, {{unary_parameters::Copy{}, 0, 100}, {unary_parameters::Tanh{}, 90, 20}}); }));
  window_stream::Descriptor stats = conv; stats.stats = true;
  assert(rejects([&] { tile_shape(stats); }));
  window_stream::Descriptor wide_sum = sum; wide_sum.chunks = 2;
  assert(rejects([&] { tile_shape(wide_sum); }));
  window_stream::Descriptor plain = conv; plain.exports = 0;
  assert(rejects([&] { tile_shape(plain); }));
  window_stream::Exports placed; placed.count = 2; placed.channel_layout = true;
  for (int64_t stride : {64,128}) {
    window_stream::Materialize materialize{2,18,1,placed};
    auto stream = window_stream::describe(materialize,{stride,1});
    assert(stream.mat && !stream.narrow && stream.chunks == 1 && stream.in_cin == stride);
    assert(stream.channel_layout && stream.exports == 2 && !stream.saved);
    assert(program_stream::window_features(stream.selectors()) == window_stream::features(materialize));
    write_packet(o.data(),stream,grid,3,{{unary_parameters::ChannelPlace{3},0,3},{unary_parameters::ChannelZero{},0,3}});
    assert(o[768+9] == 128 && o[1024+768+4] == 0);
    assert(unary_export_packet::read(o.data(),0).mode == unary_export_packet::Mode::ChannelPlace);
    assert(unary_export_packet::read(o.data(),1).mode == unary_export_packet::Mode::ChannelZero);
  }
  const auto invalid_materialize = [](auto f) {
    bool caught = false; try { f(); } catch (const std::runtime_error&) { caught = true; } assert(caught);
  };
  invalid_materialize([&] { window_stream::Materialize bad{0,18,1,placed}; });
  invalid_materialize([&] { window_stream::Materialize bad{2,18,0,placed}; });
  invalid_materialize([&] { window_stream::Materialize bad{2,18,3,placed}; });
  invalid_materialize([&] { window_stream::Materialize bad{2,18,1,{}}; });
  invalid_materialize([&] { auto bad = placed; bad.count = 5; window_stream::Materialize value{2,18,1,bad}; });
  invalid_materialize([&] { window_stream::Materialize value{2,18,2,placed}; window_stream::describe(value,{64,1}); });
  invalid_materialize([&] { window_stream::Materialize value{2,18,1,placed}; window_stream::describe(value,{128,2}); });
  return 0;
}
'''


class WindowExportsTest(unittest.TestCase):
    def test_packets_follow_the_measured_tile_shapes(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            source, binary = Path(tmp) / "t.cc", Path(tmp) / "t"
            source.write_text(SOURCE)
            subprocess.run([compiler, "-std=c++17", "-O1", f"-I{NATIVE}", str(source), "-o", str(binary)], check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
