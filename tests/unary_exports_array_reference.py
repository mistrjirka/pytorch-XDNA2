"""Independent full-grid reference, including the real sum half-row geometry."""
from pathlib import Path
import json,os,struct,sys
import numpy as np
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import torch
repo=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(repo/'tests'),str(repo/'xdna_train/_designs')]
from unary_exports_support import load_host,encode_exports,output_plan
import conv3x3w_host as h
root=Path(sys.argv[1]);out=root/'references';out.mkdir();host=load_host(root.parent/'host.so')
cases=json.loads((root/'cases.json').read_text());win=cases[0]['window_rows']
bits=lambda value:value.contiguous().view(torch.int16).numpy().view(np.uint16).copy()
u32=lambda value:struct.unpack('<I',struct.pack('<f',value))[0]
arrays={}
for case in cases:
 name=case['name'];stride,group_rows,half_rows,scale,planes=case['shape']
 channels=case['channels'];wp=case['width']+2;image=(case['height']+2)*wp;total=case['batch']*image
 narrow=stride==64
 plan=output_plan(host,wp,total,stride,max(total,group_rows)+win,group_rows,case['exports'])
 x=np.full((8,2,4,win,64),0x7fc1,np.uint16)
 def values(q,columns,source=0):
  if case['mask']==1024 and case['kind'].startswith('copy'):
   encoded=((q[:,None]*131+columns[None,:]*977)&0xffff).astype(np.uint16)
   special=np.array([0,0x8000,0x7f80,0xff80,0x7f81,0xffc1,1,0x8001],np.uint16)
   encoded[q%17==0]=special[columns%8]
   return torch.from_numpy(encoded).view(torch.bfloat16)
  return torch.from_numpy(((q[:,None]%17-8)*0.125+(columns[None,:]%8-3)*0.03125+source*0.0625).astype(np.float32)).bfloat16()
 def valid_rows(q):
  return (q<total)&((q%image)//wp>0)&((q%image)//wp<case['height']+1)&(q%wp>0)&(q%wp<wp-1)
 for col in range(8):
  for frame in range(case['inputs']):
   for row in range(4):
    base=(col*4+row)*64*scale+(2048*frame if case['kind']=='conv_narrow' else 0)
    q=base+np.arange(win)
    source=frame if case['kind']=='sum' else 0
    v=values(q,np.arange(64),source)
    if case['kind'].startswith('conv'):
     v=torch.where(torch.from_numpy(valid_rows(q))[:,None],v,torch.zeros_like(v))
    x[col,frame,row]=bits(v)
 p=np.zeros(2304,np.uint32)
 for half in range(2):
  count=min(64,channels) if narrow else max(0,min(64,channels-half*64))
  p[half*1024+768:half*1024+776]=[wp,image,total,u32(1.0),0 if narrow and half else count,0,0,0]
 start=61 if stride==128 else 0 if channels==4 else 3
 count=channels-start-1 if channels==4 else channels-start
 if case['mask']==1024:
  ranges={'conv_narrow':[(0,3,0),(3,1,3)],'conv_wide':[(61,35,67),(63,33,17)],
          'copy':[(3,9,17),(20,15,49)],'copy_wide':[(0,3,0),(3,32,67)],'sum':[(61,3,0),(0,3,61)]}
  specs=[(12,first,number,destination) for first,number,destination in ranges[case['kind']]]
  specs.append((13,0,channels,0))
 elif case['exports']==2:
  assert case['mask'] in (1,4)
  specs=[(0,0,channels),(1 if case['mask']==1 else 3,start,count)]
 else:
  specs=[(0,0,channels),(1,start,count),(2,channels-1,1)]
  if case['exports']==4:specs.append((3,0,channels))
 records=[]
 for spec in specs:
  mode,first,number=spec[:3]
  lower=spec[3] if mode==12 else u32(-0.10011) if mode==3 else 0
  records.append([mode,first,number,lower,u32(0.7001) if mode==3 else 0,3 if mode==3 else 0])
 encode_exports(host,p,case['shape'],case['mask'],records)
 b=np.zeros((3,9216),np.uint8)
 if case['kind'].startswith('conv'):
  w=np.zeros((128,64,3,3),np.float32)
  for co in range(channels):w[co,co%64,1,1]=1
  packed=h.pack_weights(w,1)[4*9216:5*9216]
  for i in range(case['objects']-1):b[i]=packed
 b[case['objects']-1]=p.view(np.uint8)
 indices=[];expected=[];offsets=[];workers=set()
 for export,spec in enumerate(specs):
  mode,first,number=spec[:3]
  destination=spec[3] if mode==12 else 0
  origin=plan['regions'][export][0]
  offsets.append(origin)
  for col in range(8):
   for row in range(4):
    for half in range(2):
     q=wp+1+(col*4+row)*64*scale+half*half_rows+np.arange(64)
     source_columns=np.arange(first,first+number)
     raw=values(q,source_columns%64 if case['kind'].startswith('conv') else source_columns)
     for source in range(1,case['sources']):raw=raw+values(q,source_columns,source)
     if valid_rows(q).any():workers.add(col*4+row)
     result=raw if mode in (0,12) else raw.tanh() if mode==1 else raw.sigmoid() if mode==2 else raw.clamp(-0.10011,0.7001)
     padded=torch.zeros((64,stride),dtype=torch.bfloat16)
     if mode!=13:
      padded[:,destination:destination+number]=torch.where(torch.from_numpy(valid_rows(q))[:,None],result,torch.zeros_like(result))
     column=0 if narrow else half*64
     block=padded[:,column:column+64]
     at=origin//2+q[:,None]*stride+column+np.arange(64)[None,:]
     indices.append(at.reshape(-1));expected.append(bits(block).reshape(-1))
 if case['mask']==1024:assert workers==set(range(32)), 'placement must exercise every worker with real pixels'
 locations=np.concatenate(indices)
 assert len(np.unique(locations))==len(locations)==32*8192*case['exports']
 arrays[name+'_input']=x.reshape(-1);arrays[name+'_parameters']=b.reshape(-1)
 arrays[name+'_indices']=locations.astype(np.int64);arrays[name+'_expected']=np.concatenate(expected)
 case['storage']=plan;case['offsets']=offsets;case['specs']=specs
np.savez_compressed(out/'references.npz',**arrays)
(out/'cases.json').write_text(json.dumps(cases,indent=2))
print('FULL ARRAY ORACLE READY',len(cases),'cases',flush=True)
