"""Check prepared compact NCHW raster replays, including halo and plane gaps."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyxrt

from generic_streams import Program, Stream
from affine_word_copy import NchwRaster


def run(root):
    device=pyxrt.device(0)
    for line in (root/'build.log').read_text().splitlines():
        record=json.loads(line)
        spec=NchwRaster(record['spec'])
        b,c,h,w,first,rows=spec.fields
        planes,stride=spec.plane_run
        source=np.zeros(2*spec.sizes[0],dtype=np.uint16)
        source[:b*c*h*w]=np.random.default_rng(37).integers(0,65536,b*c*h*w,dtype=np.uint16)
        image=source[:b*c*h*w].reshape(b,c,h,w)
        guard=np.full(2*spec.sizes[1]+8,0xfade,dtype=np.uint16)
        expected=guard.copy()
        for p in range(planes):
            at=p*stride*128
            plane=expected[at:at+rows*128].reshape(rows,128)
            plane.fill(0)
            begin=first+p*128
            end=min(begin+128,c)
            plane[:b*(h+2)*(w+2)].reshape(b,h+2,w+2,128)[:,1:-1,1:-1,:end-begin]=image[:,begin:end].transpose(0,2,3,1)
        directory=Path(record['directory'])
        program=Program(pyxrt,device,directory)
        src,dst=program.bo(source.nbytes),program.bo(guard.nbytes)
        program.put(src,source)
        program.put(dst,guard)
        words=program.words(Stream(directory,record['key']),{0:[(src,0)],2:[(dst,0)]},src)
        start=time.perf_counter_ns()
        program.dispatch(words,src)
        ns=time.perf_counter_ns()-start
        output=program.get(dst,expected.size)
        np.savez_compressed(root/(record['key']+'.npz'),source=source,output=output,expected=expected,
                            dispatch_ns=ns,instruction_words=len(words))
        np.testing.assert_array_equal(output,expected)
        print(record['key'],len(words),'words; bit exact with guards',flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
