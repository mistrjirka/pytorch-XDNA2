"""Compare compact G/dbias from short and all-zero-padded sample reductions."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyxrt

from generic_streams import Program,Stream
from dense_sample_order import GROUP
from dw_flat_output import MapOutput


def run(root):
    live=np.load(root/'live-input.npz')
    def pad(a):
        out=np.zeros((a.shape[0],GROUP,a.shape[2]),np.uint16)
        out[:,:a.shape[1],:]=a
        return out
    x,dy=map(pad,(live['x'],live['dy']))
    records=[json.loads(line) for line in (root/'build.log').read_text().splitlines()]
    spec=MapOutput(records[0]['options']['map_cin'],records[0]['options']['map_cout'],False,
                   records[0]['options']['map_panel'])
    device=pyxrt.device(0)
    p=Program(pyxrt,device,Path(records[0]['directory']))
    a,b,g,bias=(p.bo(v) for v in (x.nbytes,dy.nbytes,2*spec.values+16,256+16))
    p.put(a,x);p.put(b,dy)
    expected=[]
    for record in records:
        p.put(g,np.full(spec.values+8,0xaffe,np.uint16))
        p.put(bias,np.full(136,0xaffe,np.uint16))
        s=Stream(Path(record['directory']),record['key'])
        words=p.words(s,{0:[(a,0)],1:[(b,0)],2:[(g,0)],3:[(bias,0)]},a)
        start=time.perf_counter_ns()
        p.dispatch(words,a)
        ns=time.perf_counter_ns()-start
        values=p.get(g,spec.values+8),p.get(bias,136)
        np.savez_compressed(root/f"rows{record['rows']}.npz",grad=values[0],dbias=values[1],ns=ns,words=len(words))
        assert all(np.all(v[-8:]==0xaffe) for v in values)
        expected.append(values)
        print(s.key,len(words),'words',ns/1e6,'ms',flush=True)
    for short,padded in zip(*expected,strict=True):np.testing.assert_array_equal(short,padded)
    print('BIT-EXACT G and dbias',flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
