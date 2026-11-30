"""Exact raw dW to flat G replay, including untouched interleaved fields."""
import json
from pathlib import Path
import sys

import numpy as np
import pyxrt

from generic_streams import Program, Stream
from dw_flat_output import FlatOutput
from raw_flat_copy import RawFlatCopy


def run(root):
    device=pyxrt.device(0)
    for line in (root/'build.log').read_text().splitlines():
        record=json.loads(line)
        cout=record['cout']
        spec=RawFlatCopy(3,cout)
        values=FlatOutput(3,cout,3).state_words(1024,2560)
        data=np.random.default_rng(41).integers(0,1<<32,6*4*6144,dtype=np.uint32)
        guard=np.full(values,0xfacefeed,dtype=np.uint32)
        expected=guard.copy()
        written=np.zeros(values,dtype=bool)
        for drain in spec.drains(s2_columns=()):
            co,chunks,lanes,_=drain.dimensions
            at=drain.column*4*6144+drain.offset//4
            payload=data[at+np.arange(co[0])[:,None,None]+256*np.arange(chunks[0])[None,:,None]+8*np.arange(lanes[0])[None,None,:]].ravel()
            index=0
            for part in drain.sinks:
                dest=part.offset+np.arange(part.values)*part.stride
                assert not written[dest].any()
                written[dest]=True
                expected[dest]=payload[index:index+part.values]
                index+=part.values
            assert index==payload.size
        directory=Path(record['directory'])
        program=Program(pyxrt,device,directory)
        raw,state=program.bo(data.nbytes),program.bo(guard.nbytes)
        program.put(raw,data)
        program.put(state,guard)
        stream=Stream(directory,record['key'])
        words=program.words(stream,{0:[(state,0)],2:[(raw,0)]},state)
        program.dispatch(words,state)
        actual=program.get(state,values,np.uint32)
        np.savez_compressed(root/(stream.key+'.npz'),source=data,actual=actual,expected=expected,instruction_words=len(words))
        np.testing.assert_array_equal(actual,expected)
        print(stream.key,len(words),'words; bit exact with guards',flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
