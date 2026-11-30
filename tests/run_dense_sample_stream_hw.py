"""Validate prepared sample mover streams against the host descriptor oracle."""
from array import array
import json
from pathlib import Path
import sys

import numpy as np
import pyxrt

from generic_streams import Program, Stream
from dense_sample_stream import sample_spec
from test_dense_sample_stream import interpret


def run(root):
    device=pyxrt.device(0)
    for line in (root/'build.log').read_text().splitlines():
        record=json.loads(line)
        spec=sample_spec(record['options'])
        src_values=spec.sample_extent if spec.inverse else spec.extent
        rng=np.random.default_rng(123)
        source=rng.integers(0,65536,src_values,dtype=np.uint16)
        oracle=array('H')
        oracle.frombytes(source.tobytes())
        expected,_=interpret(spec,oracle)
        expected=np.frombuffer(expected,np.uint16)
        guard=np.full_like(expected,0xcafe)
        directory=Path(record['directory'])
        program=Program(pyxrt,device,directory)
        src,dst=program.bo(source.nbytes),program.bo(guard.nbytes)
        program.put(src,source)
        program.put(dst,guard)
        words=program.words(Stream(directory,record['key']),{0:[(src,0)],2:[(dst,0)]},src)
        program.dispatch(words,src)
        actual=program.get(dst,expected.size)
        np.savez_compressed(root/(record['key']+'.npz'),source=source,actual=actual,expected=expected,
                            instruction_words=len(words))
        np.testing.assert_array_equal(actual,expected)
        print(record['key'],len(words),'words; exact with guards',flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
