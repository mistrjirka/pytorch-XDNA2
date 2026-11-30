"""CPU references for the three-input log-sigmoid derivative."""
import json
import os
from pathlib import Path
import sys

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import numpy as np
import torch

out=Path(sys.argv[1])
out.mkdir()
arrays={}
cases=[]

def tensor(raw):
    return torch.from_numpy(np.asarray(raw,dtype=np.uint16).copy()).view(torch.bfloat16)


def add(name,gradient,original,buffer,rows=16,channels=64):
    g,x,b=map(tensor,(gradient,original,buffer))
    expected=torch.ops.aten.log_sigmoid_backward.default(g,x,b).view(torch.uint16).numpy().copy()
    if rows!=16 or channels!=64:
        valid=(np.arange(16)[:,None]<rows)&(np.arange(64)[None,:]<channels)
        expected.reshape(-1,1024)[:,~valid.reshape(-1)]=0
    for label,value in (('input',gradient),('saved',original),('buffer',buffer),('expected',expected)):
        arrays[name+'_'+label]=np.asarray(value,dtype=np.uint16)
    cases.append(dict(name=name,prefix=name,mode=6,rows=rows,channels=channels,lower_bits=0,upper_bits=0))


all_bits=np.arange(65536,dtype=np.uint16)
extremes=np.array([0,0x8000,1,0x8001,0x7f,0x807f,0x80,0x8080,
                   0x3f80,0xbf80,0x7f7f,0xff7f,0x7f80,0xff80,0x7fc0,0xffc1],dtype=np.uint16)
gradient=np.resize(extremes,65536)
add('buffers_positive',gradient,np.full(65536,0x3f80,np.uint16),all_bits)
add('buffers_negative',np.roll(gradient,5),np.full(65536,0xbf80,np.uint16),all_bits)
buffers=np.array([0,0x8000,1,0x8001,0x3f00,0x3f80,0xbf80,0xbf00,
                  0xbf81,0xbf7f,0x4b80,0xcb80,0x7f80,0xff80,0x7fc0,0x7f7f],dtype=np.uint16)
add('gradient_and_input_patterns',all_bits,np.roll(all_bits,97),np.resize(buffers,65536))
natural=torch.ops.aten.log_sigmoid_forward.default(tensor(all_bits))[1].view(torch.uint16).numpy()
add('actual_forward_buffers',np.roll(gradient,7),all_bits,natural)
add('poisoned_padding',np.resize(extremes,1024),np.resize(all_bits[32760:32824],1024),
    np.resize(buffers,1024),rows=3,channels=35)
np.savez(out/'references.npz',**arrays)
(out/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
print('LOG SIGMOID BACKWARD CPU REFERENCES',len(cases),flush=True)
