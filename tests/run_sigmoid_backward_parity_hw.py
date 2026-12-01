#!/usr/bin/env python3
"""Compare scalar and vector AIE kernels for identical BF16 bit patterns."""
import json
from pathlib import Path
import sys
import numpy as np
import pyxrt

saved = np.array([0, 0x8000, 1, 0x8001, 0x007f, 0x807f, 0x0080, 0x1fff, 0x2000, 0x3e00,
                  0x3eff, 0x3f00, 0x3f7f, 0x3f80, 0xbf80, 0x3f81, 0xbe00, 0x7f7f, 0xff7f,
                  0x7f80, 0xff80, 0x7fc1, 0xff81],np.uint16)
raw = np.arange(65536,dtype=np.uint16)
rng = np.random.default_rng(515)
# For all 65,536 gradients and saved values, exercise the opposite input
# at several numerical boundaries. Mix across lanes to stress all masks.
g = np.concatenate((np.repeat(raw,len(saved)),np.tile(saved,len(raw)),rng.integers(0,65536,1<<18,dtype=np.uint16)))
y = np.concatenate((np.tile(saved,len(raw)),np.repeat(raw,len(saved)),rng.integers(0,65536,1<<18,dtype=np.uint16)))
perm = rng.permutation(len(g));g,y = g[perm],y[perm]
assert len(g)%1024==0

def run(folder):
    d=pyxrt.device(0)
    im=pyxrt.xclbin(str(folder/'program.xclbin'))
    d.register_xclbin(im)
    ctx=pyxrt.hw_context(d,im.get_uuid()); k=pyxrt.kernel(ctx,'MLIR_AIE')
    def alloc(size,arg):
        flag=pyxrt.bo.cacheable if arg==1 else pyxrt.bo.host_only
        return pyxrt.bo(d,max(size,4096),flag,k.group_id(arg))
    def put(bo,data):
        bo.write(data.tobytes(),0); bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    words=np.fromfile(folder/'program.bin',np.uint32)
    instr=alloc(words.nbytes,1);put(instr,words)
    x,obj,out,dummy=(alloc(n,3) for n in (2048,2112,2048,4096))
    packet=np.zeros(1056,np.uint16)
    packet[:32].view(np.uint32)[:3]=[4,16,64]
    result=np.empty_like(g)
    for i in range(0,len(g),1024):
        sl=slice(i,i+1024)
        put(x,g[sl]);packet[32:]=y[sl];put(obj,packet)
        st=k(3,instr,len(words),x,obj,out,dummy,dummy).wait(1000)
        assert st == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED, st
        out.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        result[sl]=np.frombuffer(out.read(2048,0),np.uint16)
    return result

if __name__=='__main__':
    baseline, candidate = map(Path, sys.argv[1:])
    base,vector=[run(path) for path in (baseline, candidate)]
    bad=np.flatnonzero(base!=vector)
    print(json.dumps(dict(values=len(g),mismatches=len(bad),examples=[['%04x'%int(x) for x in (g[i],y[i],base[i],vector[i])] for i in bad[:32]])),flush=True)
    assert not len(bad)
