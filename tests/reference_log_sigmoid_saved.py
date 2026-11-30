"""CPU references for sequential saved X/buffer windows on the production controller."""
import os
import sys
from pathlib import Path
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import numpy as np
import torch

out=Path(sys.argv[1]);out.mkdir()
rng=np.random.default_rng(317)
for channels,stride,buffer_stride in ((33,64,128),(96,256,128)):
    row_count=2*2048+198
    gradient=rng.integers(0,65536,(row_count,64 if channels<=64 else 128),dtype=np.uint16)
    original=rng.integers(0,65536,(row_count,stride),dtype=np.uint16)
    buffer=rng.integers(0,65536,(row_count,buffer_stride),dtype=np.uint16)
    def logical(values):
        return torch.from_numpy(values[9:4105,:channels].copy()).view(torch.bfloat16)
    derivative=torch.ops.aten.log_sigmoid_backward.default(logical(gradient),logical(original),logical(buffer))
    expected=np.zeros((4096,128),np.uint16)
    expected[:,:channels]=derivative.view(torch.uint16).numpy()
    q=np.arange(4096)+9
    valid=(q<4096)&(q%8>0)&(q%8<7)&((q%64)//8>0)&((q%64)//8<7)
    expected[~valid]=0
    np.savez(out/f'c{channels}.npz',gradient=gradient,original=original,buffer=buffer,expected=expected)
print('SAVED WINDOW CPU REFERENCES READY',flush=True)
