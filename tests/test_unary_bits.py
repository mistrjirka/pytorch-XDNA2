"""Check integer normalization and bf16 rounding against CPU PyTorch."""
import ctypes
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import torch

import unittest


class UnaryContractTest(unittest.TestCase):
    def test_round_and_normalize(self):
        root = Path(__file__).resolve().parents[1] / 'xdna_train/_designs'
        source = r'''
        #include "unary_bits.h"
        extern "C" void convert(const uint32_t* values,const int32_t* scales,uint16_t* out,int n) {
         for(int i=0;i<n;++i) out[i]=unary_bits::round(values[i],scales[i]);
        }
        extern "C" void normalize(const uint16_t* values,uint32_t* out,int32_t* scales,int n) {
         for(int i=0;i<n;++i) { auto v=unary_bits::normalized(values[i]);out[i]=v.bits;scales[i]=v.scale; }
        }
        '''
        with tempfile.TemporaryDirectory() as folder:
            cpp, library = Path(folder)/'bits.cpp',Path(folder)/'bits.so'
            cpp.write_text(source)
            subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC','-I',str(root),str(cpp),'-o',str(library)],check=True)
            lib=ctypes.CDLL(str(library))
            pointer=ctypes.c_void_p
            lib.convert.argtypes=[pointer,pointer,pointer,ctypes.c_int]
            lib.normalize.argtypes=[pointer,pointer,pointer,ctypes.c_int]
            rng=np.random.default_rng(0)
            values=np.concatenate([rng.integers(0,2**32,100000,dtype=np.uint32),
                                   np.arange(65536,dtype=np.uint32)<<16])
            scales=rng.integers(-160,161,len(values),dtype=np.int32)
            scales[-65536:]=0
            result=np.empty(len(values),np.uint16)
            lib.convert(values.ctypes.data,scales.ctypes.data,result.ctypes.data,len(values))
            with np.errstate(invalid='ignore',over='ignore',under='ignore'):
                exact=np.ldexp(values.view(np.float32).astype(np.float64),scales)
            expected=torch.from_numpy(exact).bfloat16().view(torch.int16).numpy().view(np.uint16)
            nan=((expected&0x7f80)==0x7f80)&((expected&127)!=0)
            result_nan=((result&0x7f80)==0x7f80)&((result&127)!=0)
            bad=(nan!=result_nan)|(~nan&(result!=expected))
            assert not bad.any(),[(hex(int(values[i])),int(scales[i]),int(result[i]),int(expected[i])) for i in np.flatnonzero(bad)[:10]]
            inputs=np.arange(65536,dtype=np.uint16)
            normalized=np.empty(65536,np.uint32); shifts=np.empty(65536,np.int32)
            lib.normalize(inputs.ctypes.data,normalized.ctypes.data,shifts.ctypes.data,len(inputs))
            reconstructed=np.ldexp(normalized.view(np.float32).astype(np.float64),-shifts)
            original=(inputs.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
            finite=np.isfinite(original)
            assert np.array_equal(reconstructed[finite],original[finite])
        print('INTEGER BF16 ROUNDING AND NORMALIZATION EXACT',len(values),'rounds',len(inputs),'inputs')


if __name__ == "__main__":
    unittest.main()
