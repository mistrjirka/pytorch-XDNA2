"""Unused full-frame streams must not reserve instruction memory."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class FullFrameInstructionsTest(unittest.TestCase):
    def test_lazy_upload_and_failure_publication(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if not compiler:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        stream = native[native.index("struct XdnaFullFrameConvStream {"):native.index("struct XdnaFullFrameConvRuntime {")]
        runtime = native[native.index("struct XdnaFullFrameConvRuntime {"):]
        geometry = runtime[runtime.index("  static size_t a_elems("):runtime.index("  void open_stream(")]
        opening = runtime[runtime.index("  void open_stream("):runtime.index("  // Loads the program and sets")]
        lookup = runtime[runtime.index("  XdnaFullFrameConvStream* find_dx("):runtime.index("  at::Tensor dispatch_raw(")]
        source = r'''
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#define TORCH_CHECK(condition, ...) do { if (!(condition)) throw std::runtime_error("check failed"); } while (0)
namespace c10 { using SymInt = int64_t; using SymIntArrayRef = std::vector<int64_t>; }
namespace at {
enum class ScalarType { BFloat16 };
struct Tensor {
  std::vector<int64_t> shape;
  ScalarType scalar_type() const { return ScalarType::BFloat16; }
  int dim() const { return shape.size(); }
  int64_t size(int i) const { return shape.at(i); }
  bool is_contiguous() const { return true; }
};
}
struct ShimBo { int flag; std::vector<char> data; };
using ShimKernel = int;
std::set<ShimBo*> buffers;
bool fail_alloc = false, fail_write = false, fail_sync = false;
int uploads = 0, instr_live = 0;
void* xdna_device() { return nullptr; }
const char* shim_last_error() { return "test failure"; }
int shim_kernel_group_id(ShimKernel*, int i) { return i; }
ShimBo* shim_bo_alloc(void*, ShimKernel*, size_t bytes, int flag, int) {
  if (flag == 1 && fail_alloc) return nullptr;
  auto* bo = new ShimBo{flag, std::vector<char>(bytes)};
  buffers.insert(bo);
  instr_live += flag == 1;
  return bo;
}
ShimBo* alloc_instr_bo(ShimKernel* kernel, size_t bytes) {
  return shim_bo_alloc(xdna_device(), kernel, bytes, 1, 1);
}
void shim_bo_free(ShimBo* bo) {
  assert(buffers.erase(bo) == 1);
  instr_live -= bo->flag == 1;
  delete bo;
}
void* shim_bo_map(ShimBo* bo) { return bo->data.data(); }
int shim_bo_write(ShimBo* bo, const void* data, size_t bytes, size_t offset) {
  ++uploads;
  if (fail_write) return -1;
  assert(offset + bytes <= bo->data.size());
  std::memcpy(bo->data.data() + offset, data, bytes);
  return 0;
}
int shim_bo_sync_to_device(ShimBo*) { return fail_sync ? -1 : 0; }
''' + stream + r'''
struct Runtime {
  static constexpr int64_t kBatch=4, kCout=128, kCBlock=32;
  ShimKernel* kernel = nullptr;
  std::array<XdnaFullFrameConvStream, 3> forward_streams, dx_streams;
  static std::vector<char> read_file(const std::string&) { return {1,2,3,4,5,6,7,8}; }
''' + geometry + opening + lookup + r'''
};
template<class F> void rejects(F fn) {
  bool failed = false;
  try { fn(); } catch (const std::runtime_error&) { failed = true; }
  assert(failed);
}
int main() {
  Runtime runtime;
  auto& dx = runtime.dx_streams[0];
  runtime.open_stream(dx,"small","fixture",128,2,4,4,32,8);
  runtime.open_stream(runtime.forward_streams[0],"res146","fixture",128,146,141,144,4*146*144,8);
  assert(instr_live == 0 && uploads == 0 && dx.instr == nullptr && dx.instr_words == 2);
  // Geometry remains available before upload, including resident forward reuse.
  at::Tensor weight{{128,128,3,3}}, gradient{{4,128,2,4}}, resident{{4,128,146,141}};
  assert(runtime.find_dx(gradient,weight,{1,1},{1,1},{1,1},false,{0,0},1) == &dx);
  assert(runtime.find_dx(resident,weight,{1,1},{1,1},{1,1},false,{0,0},1) == &runtime.forward_streams[0]);
  fail_alloc = true;
  rejects([&] { runtime.prepare_instructions(dx); });
  assert(dx.instr == nullptr && instr_live == 0);
  fail_alloc = false; fail_write = true;
  rejects([&] { runtime.prepare_instructions(dx); });
  assert(dx.instr == nullptr && instr_live == 0);
  fail_write = false; fail_sync = true;
  rejects([&] { runtime.prepare_instructions(dx); });
  assert(dx.instr == nullptr && instr_live == 0);
  fail_sync = false;
  runtime.prepare_instructions(dx);
  assert(instr_live == 1 && dx.instr->data == Runtime::read_file("fixture"));
  auto* original = dx.instr;
  int before = uploads;
  runtime.prepare_instructions(dx);
  assert(dx.instr == original && uploads == before && instr_live == 1);
  assert(runtime.forward_streams[0].instr == nullptr);
  XdnaFullFrameConvStream empty;
  rejects([&] { runtime.prepare_instructions(empty); });
  auto all = buffers;
  for (auto* bo : all) shim_bo_free(bo);
  assert(instr_live == 0 && buffers.empty());
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "instructions.cpp", Path(folder) / "instructions"
            cpp.write_text(source)
            result = subprocess.run([compiler, "-std=c++20", "-O1", "-g", "-fsanitize=address,undefined",
                                     "-fno-omit-frame-pointer", str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
