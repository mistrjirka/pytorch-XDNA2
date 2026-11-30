"""Consumer fields retain exact BF16 bits, bounded source views and object offsets."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'xdna_train' / '_designs'))
from parameter_pack import ParameterField


class ParameterFields(unittest.TestCase):
    def test_native_compiler_contract_and_widening(self):
        kernel = (ROOT / 'xdna_train/_designs/pack_flat_kernel.cc').read_text()
        body = kernel.split('  if (h[14] == 2) {', 1)[1].split('\n  const int cin', 1)[0]
        code = r'''
#include "parameter_pack_layout.h"
#include <cassert>
#include <iostream>
#include <vector>
using bfloat16 = uint16_t;
void widen_field(const bfloat16* in, bfloat16* out) {
  const int32_t* h = reinterpret_cast<const int32_t*>(in);
  if (h[14] == 2) {
''' + body + r'''
}
int main(int argc, char** argv) {
  assert(argc == 7);
  parameter_pack::Field f{std::stoll(argv[1]), std::stoll(argv[2]), std::stoll(argv[3]), std::stoll(argv[4])};
  const int64_t first = std::stoll(argv[5]), count = std::stoll(argv[6]);
  f.validate();
  f.validate_window(first, count);
  const auto view = f.source_view(first, count);
  std::cout << "[" << f.packed_offset() << "," << f.result_bytes() << "," << view.offset << "," << view.bytes;
  for (int64_t target = 0; target < f.targets; ++target)
    for (int64_t block = first; block < first + count; ++block)
      std::cout << "," << f.object_offset(target, block);
  std::cout << "]\n";
  alignas(64) uint16_t input[32 + 128]{};
  alignas(64) uint32_t output[130];
  auto* h = reinterpret_cast<int32_t*>(input);
  for (int base = 0; base < 65536; base += 128) {
    h[0] = 128; h[1] = 128; h[14] = 2;
    for (int i = 0; i < 128; ++i) input[32+i] = uint16_t(base+i);
    output[0] = output[129] = 0xdeadbeef;
    widen_field(input, reinterpret_cast<uint16_t*>(output+1));
    for (int i = 0; i < 128; ++i) assert(output[i+1] == uint32_t(base+i) << 16);
    assert(output[0] == 0xdeadbeef && output[129] == 0xdeadbeef);
  }
  for (int n : {0, 1, 63, 64, 65, 127}) {
    h[0] = n; h[1] = 128;
    widen_field(input, reinterpret_cast<uint16_t*>(output+1));
    for (int i = n; i < 128; ++i) assert(output[i+1] == 0);
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'field.cpp'
            binary = Path(directory) / 'field'
            source.write_text(code)
            subprocess.run(['c++', '-std=c++20', '-O1', '-fsanitize=address,undefined', '-fno-omit-frame-pointer',
                            '-I', str(ROOT / 'xdna_train/_native'), str(source), '-o', str(binary)], check=True)
            for values, width, targets, offset, first in [(3, 64, 1, 0, 0), (65, 128, 3, 1024, 0),
                                                          (129, 64, 2, 0, 0), (4097, 64, 1, 0, 64)]:
                count = min(32, (values + width - 1) // width - first)
                spec = ParameterField(values, width, targets, offset, first, count)
                result = subprocess.run([str(binary), *map(str, (values, width, targets, offset, first, count))],
                                        check=True, capture_output=True, text=True)
                expected = [spec.packed_offset, spec.result_bytes, spec.source_view.offset, spec.source_view.bytes]
                expected += [spec.packed_offset + (target * spec.blocks + block) * 9216
                             for target in range(targets) for block in range(first, first + count)]
                self.assertEqual(json.loads(result.stdout), expected)
                # Every actual source transfer stays in the native-declared envelope.
                for block in range(first, first + count):
                    for part in spec.inputs(block):
                        self.assertGreaterEqual(part.source * 2, spec.source_view.offset)
                        self.assertLessEqual((part.source + part.values) * 2,
                                             spec.source_view.offset + spec.source_view.bytes)

    def test_forward_tokens_and_buffer_reuse(self):
        native = (ROOT / 'xdna_train/_native/torch_xdna_device.cpp').read_text()
        start = native.index('namespace bn_epilogue {')
        types = native[start:native.index('}  // namespace bn_epilogue', start) + len('}  // namespace bn_epilogue')]
        start = native.index('namespace bn_epilogue {\n// Per BatchNorm')
        registry = native[start:native.index('}  // namespace bn_epilogue', start) + len('}  // namespace bn_epilogue')]
        code = r'''
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>
namespace c10 {
struct StorageImpl {};
template<class T> using intrusive_ptr = std::shared_ptr<T>;
template<class T> using weak_intrusive_ptr = std::weak_ptr<T>;
}
namespace at {
struct Tensor {
  struct Storage {
    std::shared_ptr<c10::StorageImpl> owner;
    c10::StorageImpl* unsafeGetStorageImpl() const { return owner.get(); }
    std::weak_ptr<c10::StorageImpl> getWeakStorageImpl() const { return owner; }
  } value;
  int64_t offset = 0, size = 64;
  bool defined() const { return bool(value.owner); }
  Storage storage() const { return value; }
  int64_t storage_offset() const { return offset; }
  int64_t numel() const { return size; }
};
}
struct Conv3x3wPacked { size_t bytes; };
namespace adam_engine {
std::shared_ptr<Conv3x3wPacked> own_buffer(size_t bytes) {
  return std::make_shared<Conv3x3wPacked>(Conv3x3wPacked{bytes});
}
}
''' + types + r'''
struct XdnaAffine {
  struct BatchNormSource { std::vector<bn_epilogue::Write> epilogues; };
  std::optional<BatchNormSource> batch_norm;
};
''' + registry + r'''
int main() {
  using namespace bn_epilogue;
  at::Tensor weight{{std::make_shared<c10::StorageImpl>()}}, bias{{std::make_shared<c10::StorageImpl>()}};
  std::array<uint8_t,32> header{};
  auto d = backward_destination(weight,bias,1,header,1,1,9216,18432,nullptr);
  auto buffer = block_buffer(*d,0,nullptr);
  assert(forward_destinations(weight,bias,1,1).at(0) == d);
  XdnaAffine first{XdnaAffine::BatchNormSource{forward_written(weight,bias,{{d,0}})}};
  assert(forward_wrote(first,d,0));
  assert(backward_destination(weight,bias,2,header,1,1,9216,18432,nullptr) == d);
  assert(forward_destinations(weight,bias,1,1).size() == 1);
  XdnaAffine second{XdnaAffine::BatchNormSource{forward_written(weight,bias,{{d,0}})}};
  assert(!forward_wrote(first,d,0) && forward_wrote(second,d,0));
  invalidate_weight_views();
  assert(forward_wrote(second,d,0)); // private B is not optimizer-owned
  invalidate_object(buffer,9216);
  assert(!forward_wrote(second,d,0));
  auto view = adam_engine::own_buffer(18432);
  auto v = backward_destination(weight,bias,3,header,1,1,9216,18432,view);
  block_buffer(*v,0,view);
  XdnaAffine third{XdnaAffine::BatchNormSource{forward_written(weight,bias,{{v,0}})}};
  assert(forward_wrote(third,v,0));
  invalidate_weight_views();
  assert(!forward_wrote(third,v,0));
  assert(!backward_destination(weight,bias,3,header,1,1,9216,18432,view)); // overlapping D writer
  auto sliced = weight;
  sliced.offset = 64;
  assert(forward_destinations(sliced,bias,1,1).empty());
  view.reset();
  forward_destinations(weight,bias,1,1); // expired D view must not become a target
  assert(forward_destinations(weight,bias,1,1).empty());
}
'''
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'tokens.cpp'
            binary = Path(directory) / 'tokens'
            source.write_text(code)
            subprocess.run(['c++', '-std=c++20', '-O1', '-fsanitize=address,undefined', '-fno-omit-frame-pointer',
                            str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_invalid_field_geometry(self):
        for changes in ({'values': 0}, {'width': 32}, {'width': 64.0}, {'targets': 33},
                        {'offset': 1}, {'offset': 9216}, {'first': 1}, {'count': 33}):
            args = dict(values=4097, width=64, targets=1, offset=0, first=0, count=1)
            args.update(changes)
            with self.subTest(changes=changes), self.assertRaises((ValueError, TypeError)):
                ParameterField(**args)


if __name__ == '__main__':
    unittest.main()
