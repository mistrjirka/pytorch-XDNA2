"""Independent Torch reference for raw exports and projected unary views."""
from pathlib import Path
import json,os,struct,sys
import numpy as np
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import torch
from unary_exports_support import load_host,storage_plan,encode_exports
root,out=map(Path,sys.argv[1:3]);out.mkdir();host=load_host(root/'host.so')
layout=json.loads((root/'s1_o3_n1/layout.json').read_text());win=layout['window_rows'];step=layout['group_rows']
configs=[(4,True,80,4,4,0,0,0,0,3),(4,False,40,16,16,0,29*64,7,0,3),
 (35,True,1,64,64,1,0,0,3,32),(64,False,1,32,96,1,0,0,3,61),
 (96,False,40,16,16,5,0,0,61,35),(128,False,80,4,4,1,12*64,0,3,125)]
arrays={};cases=[]
bits=lambda t:t.contiguous().view(torch.int16).numpy().view(np.uint16).copy()
raw=lambda x:struct.unpack('<I',struct.pack('<f',x))[0]
for sources in (1,2):
 for exports in (3,4):
  for ci,(channels,narrow,batch,height,width,group,core,first,view_start,view_count) in enumerate(configs):
   wp=width+2;image=(height+2)*wp;total=batch*image
   plan=storage_plan(host,wp,total,first,group,core,narrow,exports,step,win)
   inputs=np.full((4,8,win,8),0x7fc0,np.uint16);parameters=np.zeros(2304,np.uint32)
   parameters[:4]=[group,0,sources,exports]
   parameters[layout['core_word']]=core;parameters[layout['passes_word']]=2 if narrow else 1
   accumulated=[];row_masks=[]
   for half in range(2):
    count=max(0,min(64,channels-(0 if narrow else half*64)))
    parameters[half*1024+768:half*1024+776]=[wp,image,total,raw(1.0),0 if narrow and half else count,first,0,0]
    q=first+(group+(half if narrow else 0))*step+core+wp+1+np.arange(64)
    channel=np.arange(64)+(0 if narrow else half*64)
    rows=(q<total)&((q%image)//wp>0)&((q%image)//wp<height+1)&(q%wp>0)&(q%wp<wp-1)
    valid=rows[:,None]&(np.arange(64)[None,:]<count)
    positions=np.argwhere(valid);current=None
    for source in range(sources):
     values=(q[:,None]%31-15)*0.125+(channel[None,:]%13-6)*0.03125+source*0.0625
     if sources==1:
      for index,value in enumerate((float('inf'),-float('inf'),float('nan'))):
       if index<len(positions):values[tuple(positions[index])]=value
     value=torch.from_numpy(values.astype(np.float32)).bfloat16()
     value=torch.where(torch.from_numpy(valid),value,torch.full_like(value,float('nan')))
     inputs[half*sources+source,:,:64,:]=bits(value).reshape(64,8,8).transpose(1,0,2)
     current=value if current is None else current+value
    accumulated.append(current);row_masks.append(rows)
   lower,upper=-float('inf'),float('inf')
   if ci==2:lower,upper=None,0.7001
   if ci==3:lower,upper=-0.10011,None
   if ci==4:lower,upper=float('nan'),0.5
   specs=[(0,0,channels),(1,view_start,view_count),(2,channels-1,1)]
   if exports==4:specs.append((3,0,channels))
   expected=[];indices=[];wire_records=[]
   joined=torch.cat(accumulated,dim=1) if not narrow else None
   for output,(mode,start,count) in enumerate(specs):
    present=(1 if lower is not None else 0)|(2 if upper is not None else 0)
    wire_records.append([mode,start,count,raw(lower) if lower is not None else 0,
        raw(upper) if upper is not None else 0,present])
    assert start>=0 and count>0 and start+count<=channels
    if not narrow:
     source=joined[:,start:start+count]
     result=source if mode==0 else source.tanh() if mode==1 else source.sigmoid() if mode==2 else source.clamp(lower,upper)
     padded=torch.zeros((64,128),dtype=torch.bfloat16)
     padded[:,:count]=torch.where(torch.from_numpy(row_masks[0])[:,None],result,torch.zeros_like(result))
    for half in range(2):
     if narrow:
      source=accumulated[half][:,start:start+count]
      result=source if mode==0 else source.tanh() if mode==1 else source.sigmoid() if mode==2 else source.clamp(lower,upper)
      block=torch.zeros((64,64),dtype=torch.bfloat16)
      block[:,:count]=torch.where(torch.from_numpy(row_masks[half])[:,None],result,torch.zeros_like(result))
     else:block=padded[:,half*64:half*64+64]
     at=plan['destinations'][2*output+half]//2
     positions=at+np.arange(64)[:,None]*plan['stride']+np.arange(64)[None,:]
     indices.append(positions.reshape(-1));expected.append(bits(block).reshape(-1))
   encode_exports(host,parameters,(plan['stride'],step,step if narrow else 0,1,1),7,wire_records)
   prefix=f'case{len(cases)}';locations=np.concatenate(indices)
   assert len(np.unique(locations))==len(locations)
   arrays[prefix+'_input']=inputs.reshape(-1);arrays[prefix+'_parameters']=parameters
   arrays[prefix+'_indices']=locations.astype(np.int64);arrays[prefix+'_expected']=np.concatenate(expected)
   cases.append({'prefix':prefix,'name':f'sources{sources}_exports{exports}_geometry{ci}',
       'sources':sources,'exports':exports,'narrow':narrow,'channels':channels,'specs':specs,'storage':plan,
       'stream':f's{sources}_o{exports}_n{int(narrow)}'})
np.savez_compressed(out/'references.npz',**arrays)
(out/'cases.json').write_text(json.dumps(cases,indent=2))
print('RAW + PROJECTED UNARY REFERENCES READY',len(cases),'cases')
