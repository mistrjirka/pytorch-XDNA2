"""exact_division.h: reciprocal pieces reproduce CPU PyTorch's bf16 x / c.

The oracle is torch itself (bf16 tensor / Python float) over all 65536 bf16
patterns, independent of the header's own check. The NPU's divide mode then
computes bf16(fl32(x * (p1 + p2 + p3))) (tests/run_exact_division.py runs it).
"""
import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch


def bf16_value(bits):
    return np.array([int(bits) << 16], np.uint32).view(np.float32)[0]


class ExactDivisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / 'xdna_train/_native'
        source = r'''
        #include "exact_division.h"
        extern "C" int reciprocal(float c, uint16_t* out) {
          const auto p = exact_division::reciprocal(c);
          if (!p) return 0;
          for (int i = 0; i < 3; ++i) out[i] = (*p)[i];
          return 1;
        }
        '''
        cls.folder = tempfile.TemporaryDirectory()
        cpp, library = Path(cls.folder.name) / 'division.cpp', Path(cls.folder.name) / 'division.so'
        cpp.write_text(source)
        subprocess.run(['c++', '-std=c++17', '-O2', '-shared', '-fPIC', '-I', str(root), str(cpp), '-o', str(library)],
                       check=True)
        cls.lib = ctypes.CDLL(str(library))
        cls.lib.reciprocal.argtypes = [ctypes.c_float, ctypes.c_void_p]
        cls.lib.reciprocal.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def pieces(self, c):
        out = np.zeros(3, np.uint16)
        return out if self.lib.reciprocal(c, out.ctypes.data) else None

    def test_quotients_match_torch(self):
        x = torch.from_numpy(np.arange(65536, dtype=np.uint16).view(np.int16)).view(torch.bfloat16)
        finite = torch.isfinite(x) & (x != 0)
        # The lab02/lab04 ImageNet std, a mean over a count, and others.
        for c in (3.0, 7.0, 10.0, 0.1, 0.224, 0.229, 0.225, 1 / 3, 49152.0, 977.3, 0.001, -0.224, -3.0, 2.0, 0.5,
                  65536.0, 1e-30, 6.5e30):
            p = self.pieces(c)
            self.assertIsNotNone(p, c)
            # Pieces are zero or normal bf16 values of r's sign, and r = their sum exactly.
            for bits in p:
                self.assertTrue(bits & 0x7FFF == 0 or bits & 0x7F80 != 0, (c, hex(int(bits))))
            r = sum(np.float64(bf16_value(bits)) for bits in p)
            self.assertEqual(np.float64(np.float32(r)), r, c)
            want = (x / c)[finite]
            model = torch.from_numpy((x.float().double() * r).float().numpy()).bfloat16()[finite]
            self.assertTrue(torch.equal(want.view(torch.int16), model.view(torch.int16)), c)
            if c in (2.0, 0.5, 65536.0):
                self.assertEqual((int(p[1]), int(p[2])), (0, 0), c)  # an exact reciprocal is one piece

    def test_refused_divisors(self):
        for c in (0.0, -0.0, float('inf'), float('-inf'), float('nan')):
            self.assertIsNone(self.pieces(c), c)


if __name__ == '__main__':
    unittest.main()
