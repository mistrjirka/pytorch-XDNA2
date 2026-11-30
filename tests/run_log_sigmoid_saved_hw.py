"""Real production saved-window transfers preserve X predicates through buffer acquisition."""
import argparse
import ctypes
from pathlib import Path
import subprocess
import sys
import numpy as np

from generic_streams import Program,prepare

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('references',type=Path)
parser.add_argument('--program-root',type=Path,required=True)
parser.add_argument('--prepare-only',action='store_true')
args=parser.parse_args()
CASES=((33,64,128),(96,256,128))
options={f'c{channels}':dict(groups=2,wp=8,chunks=1 if channels<=64 else 2,
                           in_cin=64 if channels<=64 else 128,mat=1,exports=1,
                           saved=stride,saved_buffer=buffer_stride,log_sigmoid_backward=1)
         for channels,stride,buffer_stride in CASES}
streams=prepare({'saved_backward':options},root=args.program_root,jobs=2)
root=Path(__file__).resolve().parents[1]
library=args.references/'packet.so'
if args.prepare_only:
    subprocess.run(['c++','-std=c++17','-O1','-shared','-fPIC','-I',str(root/'xdna_train/_native'),
                    str(root/'tests/log_sigmoid_saved_packet.cpp'),'-o',str(library)],check=True,capture_output=True)
    print('SAVED WINDOW ACTUAL STREAMS READY',flush=True)
    raise SystemExit(0)

import pyxrt
packets=ctypes.CDLL(str(library))
packets.log_sigmoid_saved_packet.argtypes=[ctypes.POINTER(ctypes.c_uint32),ctypes.c_int,ctypes.c_int,ctypes.c_int]
device=pyxrt.device(0)
program=Program(pyxrt,device,next(iter(streams.values())).directory)
for channels,stride,buffer_stride in CASES:
    data=np.load(args.references/f'c{channels}.npz')
    sources=[data[name] for name in ('gradient','original','buffer')]
    packet=np.empty(2304,np.uint32)
    assert packets.log_sigmoid_saved_packet(packet.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),channels,stride,buffer_stride)==0
    inputs=[]
    for value in (*sources,packet):
        bo=program.bo(value.nbytes);program.put(bo,value);inputs.append(bo)
    gradient,original,buffer,parameters=inputs
    expected=data['expected'].reshape(-1)
    canary=np.full(expected.size+64,0x5a37,np.uint16)
    output=program.bo(canary.nbytes)
    targets={0:[(gradient,0)],1:[(parameters,0)],2:[(output,0)],3:[(original,0),(buffer,0)]}
    words=program.words(streams[f'c{channels}'],targets,gradient)
    for replay in range(3):
        program.put(output,canary)
        program.dispatch(words,gradient)
        actual=program.get(output,canary.size)
        assert np.array_equal(actual[expected.size:],canary[expected.size:]),(channels,replay,'output guard')
        actual=actual[:expected.size]
        want_nan=(expected&0x7fff)>0x7f80;got_nan=(actual&0x7fff)>0x7f80
        assert np.array_equal(want_nan,got_nan),(channels,replay,'NaN class')
        finite=~want_nan
        assert np.array_equal(actual[finite],expected[finite]),(channels,replay,'changed derivative',int(np.count_nonzero(actual[finite]!=expected[finite])))
        for bo,value in zip(inputs,(*sources,packet)):
            got=program.get(bo,value.size,dtype=value.dtype)
            assert np.array_equal(got,value.reshape(-1)),(channels,replay,'input or packet changed')
    print(channels,'SAVED INPUT -> PREDICATE -> BUFFER, ALL32 EXACT',flush=True)
print('SAVED WINDOW PROTOCOL OK',flush=True)
