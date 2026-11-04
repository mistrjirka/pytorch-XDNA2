"""Interval modes must match actual dtype-rounded scalar comparisons."""
import ctypes
from pathlib import Path
import struct
import subprocess
import tempfile
import numpy as np
import torch

import unittest


class UnaryContractTest(unittest.TestCase):
    def test_intervals(self):
        root=Path(__file__).resolve().parents[1]/'xdna_train/_designs'
        source=r'''
        #include "unary_bits.h"
        extern "C" void intervals(const uint16_t* values,uint16_t* out,int n,uint32_t lower,uint32_t upper,int inclusive,int present) {
         for(int i=0;i<n;++i) out[i]=unary_bits::interval_gradient(0x3f80U,values[i],lower,upper,inclusive,present);
        }
        '''
        with tempfile.TemporaryDirectory() as folder:
            cpp,library=Path(folder)/'interval.cpp',Path(folder)/'interval.so'
            cpp.write_text(source)
            subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC','-I',str(root),str(cpp),'-o',str(library)],check=True)
            lib=ctypes.CDLL(str(library))
            lib.intervals.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_uint32,ctypes.c_uint32,ctypes.c_int,ctypes.c_int]
            values=np.arange(65536,dtype=np.uint16)
            tensor=torch.from_numpy(values.view(np.int16)).view(torch.bfloat16)
            result=np.empty_like(values)
            for lower,upper in [(-0.10011,0.7001),(0.6,-0.25),(float('nan'),0.5),(-float('inf'),float('inf')),
                                (0.0,float('inf')),(-float('inf'),-0.0),(None,0.7001),(-0.10011,None)]:
                raw=lambda x:struct.unpack('<I',struct.pack('<f',x))[0]
                present=(1 if lower is not None else 0)|(2 if upper is not None else 0)
                lo,hi=lower if lower is not None else -float('inf'),upper if upper is not None else float('inf')
                for inclusive in range(4):
                    lib.intervals(values.ctypes.data,result.ctypes.data,len(values),raw(lo),raw(hi),inclusive,present)
                    after=torch.ones_like(tensor,dtype=torch.bool) if lower is None else tensor>=lower if inclusive&1 else tensor>lower
                    before=torch.ones_like(tensor,dtype=torch.bool) if upper is None else tensor<=upper if inclusive&2 else tensor<upper
                    expected=(after&before).bfloat16().view(torch.int16).numpy().view(np.uint16)
                    assert np.array_equal(result,expected),(lower,upper,inclusive,np.flatnonzero(result!=expected)[:5])
        print('BF16 OPEN/CLOSED INTERVALS EXACT',32*65536,'comparisons')


if __name__ == "__main__":
    unittest.main()
