"""A live device view prevents reuse of its pooled parent and cached sub-BOs."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class PackedBufferTest(unittest.TestCase):
    def test_views_retain_pool_ownership_through_last_strong_reference(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "packed_buffer.h"
#include <cassert>
#include <vector>
struct ShimBo { size_t offset, bytes; };
int live_subs = 0;
extern "C" ShimBo* shim_bo_subbuffer(ShimBo*, size_t bytes, size_t offset) { ++live_subs; return new ShimBo{offset, bytes}; }
extern "C" void shim_bo_free(ShimBo* bo) { if (bo) { --live_subs; delete bo; } }
extern "C" const char* shim_last_error() { return "fixture"; }
int main() {
  std::vector<Conv3x3wPacked*> pool;
  std::vector<uint8_t> memory(128, 0x42);
  ShimBo bo{0, memory.size()};
  auto* raw = new Conv3x3wPacked;
  raw->bo = &bo; raw->ptr = memory.data(); raw->bytes = memory.size();
  auto parent = std::shared_ptr<Conv3x3wPacked>(raw, [&](auto* p) { pool.push_back(p); });
  auto view = packed_buffer::device_view(parent, 16, 64);
  auto alias = packed_buffer::device_view(parent, 16, 64);
  assert(view->bo == alias->bo && view->ptr == memory.data() + 16 && view->bytes == 64);
  assert(view->bo->offset == 16 && view->bo->bytes == 64 && !view->host_dirty);
  auto nested = packed_buffer::device_view(view, 8, 16);
  assert(nested->ptr == memory.data() + 24);
  std::weak_ptr<Conv3x3wPacked> weak = view;
  parent.reset(); // a parameter layout replaces its old F/D owner
  assert(pool.empty());
  view.reset(); alias.reset();
  assert(pool.empty() && !weak.expired()); // the nested view owns its parent view
  assert(static_cast<uint8_t*>(nested->ptr)[0] == 0x42);
  auto last = nested;
  nested.reset();
  assert(pool.empty());
  last.reset();
  assert(pool.size() == 1 && weak.expired()); // weak handles must not pin the pool
  assert(live_subs == 1); // nested view's cached sub-BO retired, root's still cached
  auto returned = std::shared_ptr<Conv3x3wPacked>(pool.back(), [&](auto* p) { pool.push_back(p); });
  pool.pop_back();
  for (const auto& extent : std::vector<std::pair<size_t,size_t>>{{129, 1}, {127, 2}, {0, 0}, {1, size_t(-1)}}) {
    bool invalid = false;
    try { packed_buffer::device_view(returned, extent.first, extent.second); }
    catch (const std::invalid_argument&) { invalid = true; }
    assert(invalid);
  }
  auto whole = packed_buffer::device_view(returned, 0, returned->bytes);
  assert(whole->bo == &bo);
  whole.reset(); returned.reset();
  assert(pool.size() == 1);
  delete raw;
  assert(live_subs == 0);
}
'''
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "view.cpp", Path(folder) / "view"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", "-I", str(root / "xdna_train/_native"),
                                    "-I", str(root / "xdna_train/_vendor/xrt_shim"), str(cpp), "-o", str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
