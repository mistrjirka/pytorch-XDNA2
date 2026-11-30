"""CPU-only checks for the Float logical storage contract."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FloatDeviceLayoutTest(unittest.TestCase):
    def test_whole_and_reshape(self):
        source = r'''
#include "float_device_layout.h"
#include <cassert>
#include <limits>
int main() {
  step_graph::Tensor t;
  t.dtype="Float"; t.sizes={1,64,4,4}; t.strides={1024,16,4,1};
  assert(float_device_layout::whole(t,4096,4096));
  auto flat=t; flat.sizes={1,1024}; flat.strides={1024,1};
  assert(float_device_layout::same_extent(t,flat));
  assert(!float_device_layout::whole(flat,8192,8192));
  flat.offset=1; assert(!float_device_layout::same_extent(t,flat));
  flat=t; flat.strides[2]=5; assert(!float_device_layout::whole_bytes(flat));
  flat=t; flat.dtype="BFloat16"; assert(!float_device_layout::whole_bytes(flat));
  flat=t; flat.sizes={0}; flat.strides={1}; assert(!float_device_layout::whole_bytes(flat));
  flat=t; flat.sizes={}; flat.strides={}; assert(float_device_layout::whole(flat,4,64));
  flat=t; flat.sizes={std::numeric_limits<int64_t>::max(),4}; flat.strides={4,1};
  assert(!float_device_layout::whole_bytes(flat));
}
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'check.cpp').write_text(source)
            subprocess.run(['c++', '-std=c++17', '-I', str(ROOT / 'xdna_train/_native'),
                            str(path / 'check.cpp'), '-o', str(path / 'check')], check=True)
            subprocess.run([str(path / 'check')], check=True)


if __name__ == '__main__':
    unittest.main()
