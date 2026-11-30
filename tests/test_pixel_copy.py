"""Pixel-copy recipes preserve the real DMA ABI and reject invalid extents."""
import ast
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from cpp_program_catalogue import catalogue_setup
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from program_catalogue import catalogue


class PixelCopyTest(unittest.TestCase):
    def test_dma_recipes(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / "xdna_train/_designs/conv3x3w.py").read_text())
        key_function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "stream_key")
        namespace = {}
        exec(compile(ast.Module(body=[key_function], type_ignores=[]), "compiler_key", "exec"), namespace)
        source = r'''
#include "window_stream.h"
#include <cassert>
#include <iostream>
using namespace window_stream;
template<class F> void rejects(F f) {
  bool failed=false;try { f(); } catch(const std::runtime_error&) { failed=true; }
  assert(failed);
}
int main() {
  program_stream::Catalogue c;
SETUP
  c.validate();
  for (int64_t height : {1,2,7,64}) for (int64_t width : {1,3,7})
    for (int64_t channels : {64,128}) {
      auto fold=require_program(FoldPixels{{4,height,width,channels/64,height*width*channels}},c);
      auto broadcast=require_program(BroadcastPixels{{4,height,width,channels/64,channels}},c);
      assert(fold.needs.capabilities==broadcast.needs.capabilities);
      auto inverse=require_program(UnfoldPixels{{4,height,width,channels/64,channels},channels},c);
      for (const auto& stream : {describe(fold.recipe,channels),describe(broadcast.recipe,channels),
                                 describe(inverse.recipe,height*width*channels)}) {
        assert(stream.groups==4 && stream.wp==width+2 && stream.chunks==channels/64);
        assert(stream.in_cin==(stream.pixel_stride?height*width*channels:channels) && stream.srcs.empty() && !stream.prologue);
        assert((stream.fold==height) != (stream.unfold==height));
        assert(c.select({"conv3x3w",stream.key(),stream.args(),stream.selectors()}).needs.capabilities==fold.needs.capabilities);
        std::cout << stream.groups << ' ' << stream.wp << ' ' << stream.chunks << ' ' << stream.in_cin << ' '
                  << stream.out_rs << ' ' << stream.fold << ' ' << stream.unfold << ' ' << stream.pixel_stride << ' ' << stream.key() << '\n';
      }
    }
  for (int64_t channels : {1,3,63,65,129,193}) {
    const auto padded=spatial_channels(4,channels,2,3,4096);
    assert(padded && *padded==((channels+63)/64)*64);
    assert(folded_channels(channels,2,3)==*padded*6);
  }
  assert(!spatial_channels(1,256,2,2,4096)); // two separate 128-value transfers
  assert(!spatial_channels(2,129,2,2,4096)); // short final chunk
  assert(!spatial_channels(4,65,64,64,4096));
  assert(!spatial_channels(4,0,2,2,4096));
  assert(!spatial_channels(4,64,INT64_MAX,2,4096));
  rejects([] { pixel_channels(INT64_MAX); });
  rejects([] { folded_channels(128,INT64_MAX,2); });
  rejects([] { describe(UnfoldPixels{{4,2,3,2,128},128},128); });
  rejects([] { UnfoldPixels x{{4,2,3,2,128},3}; });
  rejects([] { FoldPixels x{{1,2,2,1,256}}; });
  rejects([] { FoldPixels x{{4,65,2,1,8320}}; });
  rejects([] { FoldPixels x{{4,2,2,1,255}}; });
  rejects([] { FoldPixels x{{4,2,2,2,256}}; });
  rejects([] { BroadcastPixels x{{4,2,2,2,64}}; });
  rejects([] { BroadcastPixels x{{INT64_MAX,2,2,2,128}}; });
  rejects([] { FoldPixels x{{4,2,INT64_MAX,1,256}}; });
  rejects([] { describe(FoldPixels{{4,2,2,1,256}},0); });
  rejects([] { describe(FoldPixels{{4,2,2,2,512}},64); });
  rejects([] { describe(BroadcastPixels{{4,2,2,2,128}},INT64_MAX); });
}
'''.replace("SETUP", catalogue_setup(catalogue()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pixel_copy.cpp"
            binary = Path(directory) / "pixel_copy"
            path.write_text(source)
            subprocess.run([compiler, "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined",
                            "-fno-omit-frame-pointer", "-I", str(root / "xdna_train/_native"),
                            str(path), "-o", str(binary)], check=True, capture_output=True, text=True)
            run = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
        for line in run.stdout.splitlines():
            batch, wp, chunks, stride, out_stride, fold, broadcast, pixel_stride, key = line.split()
            expected = namespace["stream_key"](groups=int(batch), wp=int(wp), chunks=int(chunks),
                                                in_cin=int(stride), out_rs=int(out_stride),
                                                fold=int(fold), unfold=int(broadcast), pixel_stride=int(pixel_stride))
            self.assertEqual(key, expected)


if __name__ == "__main__":
    unittest.main()
