"""Check prepared dense projection streams against logical BF16 words."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyxrt

from generic_streams import Program, Stream
from dense_state_order import panel, panel_channels
from dw_logical_project import DenseProjection, SLAB


def run(root):
    device=pyxrt.device(0)
    for line in (root/'build.log').read_text().splitlines():
        record=json.loads(line)
        spec=DenseProjection(record['spec'])
        k,o,c,p=spec.shape
        if k*o>4*SLAB:
            continue  # Full FC1 is prepare-only; H1 covers the native handoff.
        src_bytes,dst_bytes=spec.sizes
        src=np.full(src_bytes//2,0xdead,dtype=np.uint16)
        expected=np.full(dst_bytes//2+8,0xaffe,dtype=np.uint16)
        expected[:k*o]=np.random.default_rng(99).integers(0,65536,k*o,dtype=np.uint16)
        if k*o%2: expected[k*o]=0
        j=np.arange(k,dtype=np.int64)
        pixel_stride=(c+63)//64*64
        q=j%p*pixel_stride+j//p if c else j
        kpad=((pixel_stride*p if c else k)+127)//128*128
        opad=(o+127)//128*128
        panel_width=panel_channels(pixel_stride)
        for co in range(o):
            start,width=panel(co,opad,panel_width)
            chunk=start*kpad//1024+q//64*(width//16)+(co-start)//32*2+(q//32)%2
            lane=(((q%32//8)*4+(co%32)//8)*8+q%8)*8+co%8
            src[chunk*1024+lane]=expected[co*k:(co+1)*k]
        directory=Path(record['directory'])
        program=Program(pyxrt,device,directory)
        source,dest,scratch=program.bo(src.nbytes),program.bo(expected.nbytes),program.bo(SLAB*4)
        program.put(source,src)
        program.put(dest,np.full_like(expected,0xaffe))
        ports={0:[(source,0)],2:[(dest,0)],3:[(scratch,0)]}
        words=program.words(Stream(directory,record['key']),ports,source)
        now=time.perf_counter_ns()
        program.dispatch(words,source)
        ns=time.perf_counter_ns()-now
        actual=program.get(dest,expected.size)
        np.savez_compressed(root/(record['key']+'.npz'),source=src,actual=actual,expected=expected,
                            words=len(words),dispatch_ns=ns)
        np.testing.assert_array_equal(actual,expected)
        print(record['key'],len(words),'words; bit exact with guards',flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
