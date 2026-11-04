"""Dyadic identity-convolution and saved-window oracle, independent of device output."""
from pathlib import Path
import json,sys
import numpy as np
repo=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(repo/'xdna_train/_designs'))
import conv3x3w_host as h
root=Path(sys.argv[1]);cases=json.loads((root/'legacy.json').read_text())
B,H,W,C=8,16,16,64
wp,total,groups=h.geometry(B,H,W);assert groups==2
rows=groups*h.GROUP_OUT_ROWS+h.WIN_ROWS
q=np.arange(rows);channels=np.arange(C)
valid=(q<total)&((q%324)//18>0)&((q%324)//18<17)&(q%18>0)&(q%18<17)
weights=np.zeros((C,C,3,3),np.float32)
for c in range(C):weights[c,c,1,1]=1
packed=h.pack_weights(weights,1)
arrays={};records=[]
for replay in range(3):
 dz=((q[:,None]%9-4)*0.125+(channels[None,:]%8-3)*0.015625+replay*0.0625).astype(np.float32)
 dz[~valid]=0
 saved=((q[:,None]%7-3)*0.25+(channels[None,:]%8-3)*0.03125-replay*0.125).astype(np.float32)
 other=((q[:,None]%5-2)*0.125+(channels[None,:]%8-3)*0.015625+replay*0.0625).astype(np.float32)
 saved[~valid]=0;other[~valid]=0
 scale=np.ones(C,np.float32);shift=((channels%3-1)*0.125+replay*0.03125).astype(np.float32)
 slope=0.25 if replay!=1 else 0.5
 epi=h.prologue_object(scale,shift,slope,B,H,W)
 z=h.bf16_value(h.bf16_bits(saved+shift))
 masked=np.where(z>0,dz,h.bf16_value(h.bf16_bits(dz*slope)))
 for case in cases:
  name=f"{case['name']}_r{replay}";kind=case['kind']
  gradient=dz if kind=='plain' else masked
  y=h.bf16_bits(gradient[wp+1:wp+1+groups*h.GROUP_OUT_ROWS]).reshape(-1)
  assert len(y)==groups*h.GROUP_OUT_ROWS*C
  params=packed if kind=='plain' else np.concatenate((packed,epi))
  assert params.nbytes==case['sizes']['b']
  assert dz.size==case['sizes']['x']
  arrays[name+'_input']=h.bf16_bits(dz).reshape(-1)
  arrays[name+'_parameters']=params
  arrays[name+'_saved']=h.bf16_bits(saved).reshape(-1)
  arrays[name+'_dot']=h.bf16_bits(other).reshape(-1)
  arrays[name+'_expected']=y
  sums=np.zeros((32,256),np.float32)
  if kind!='plain':
   for worker in range(32):
    for half in range(2):
     at=wp+1+worker*64+half*2048+np.arange(64)
     good=valid[at];g=gradient[at][good].astype(np.float64)
     x=(other if kind=='dot' else saved)[at][good].astype(np.float64)
     sums[worker,:64]+=g.sum(0).astype(np.float32)
     sums[worker,128:192]+=(g*x).sum(0).astype(np.float32)
  arrays[name+'_sums']=sums
  records.append({**case,'reference':name,'replay':replay,'margin':(wp+1)*C*2,'output_bytes':y.nbytes})
np.savez_compressed(root/'references/legacy.npz',**arrays)
(root/'references/legacy.json').write_text(json.dumps(records,indent=2))
print('LEGACY ORACLE READY',len(records),'cases',flush=True)
