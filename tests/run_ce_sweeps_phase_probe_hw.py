"""Save each prepared sweep's scratch and payload to localize DMA divergence."""
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np
import pyxrt

from generic_streams import Program, Stream
from float_ce_sweeps import LogSoftmaxSweeps


def run(root):
    device=pyxrt.device(0)
    records=(json.loads(line) for line in (root/'build.log').read_text().splitlines())
    for descriptor,group in groupby(records,key=lambda r:r['spec']):
        spec=LogSoftmaxSweeps(descriptor)
        rows,classes,bf16=spec.geometry
        real=np.random.default_rng(189).integers(-159,174,size=(rows,classes)).astype(np.float32)/64
        data=(real.view(np.uint32)>>16).astype(np.uint16) if bf16 else real.view(np.uint32)
        records=list(group)
        directory=Path(records[0]['directory'])
        p=Program(pyxrt,device,directory)
        x,out,scratch=p.bo(data.nbytes),p.bo(data.nbytes),p.bo(spec.scratch_bytes)
        p.put(x,data)
        p.put(scratch,np.full(spec.scratch_bytes,0xa5,np.uint8))
        for record in records:
            stream=Stream(directory,record['key'])
            p.run(stream,{0:[(x,0)],1:[(x,0)],2:[(out,0)],3:[(scratch,0)]},x)
            stats=p.get(scratch,rows*2,np.uint32).reshape(rows,2)
            result=p.get(out,data.size,data.dtype)
            np.savez_compressed(root/(stream.key+'.npz'),source=data,stats=stats,output=result)
            if record['phase']==0:
                expected=real.max(axis=1).view(np.uint32)
                if bf16:
                    expected=((data.astype(np.uint32)<<16).view(np.float32).max(axis=1)).view(np.uint32)
                print(descriptor,'max mismatch rows',np.flatnonzero(stats[:,0]!=expected).tolist(),flush=True)
            elif record['phase']==1:
                print(descriptor,'non-finite row stats',np.flatnonzero(~np.isfinite(stats.view(np.float32)).all(axis=1)).tolist(),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
