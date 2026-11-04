"""One image exports raw and independent views. No host work between exports."""
from pathlib import Path
import json,sys
import numpy as np
import pyxrt
from unary_exports_support import load_host,relocate
root,references=map(Path,sys.argv[1:3]);host=load_host(root/'host.so')
data=np.load(references/'references.npz');cases=json.loads((references/'cases.json').read_text())
assert cases and {c['sources'] for c in cases}=={1,2} and {c['exports'] for c in cases}=={3,4}
device=pyxrt.device(0);image=pyxrt.xclbin(str(root/'s1_o3_n1/program.xclbin'))
device.register_xclbin(image);context=pyxrt.hw_context(device,image.get_uuid());kernel=pyxrt.kernel(context,'MLIR_AIE')
def allocate(n,instruction=False):
 return pyxrt.bo(device,max(4096,n),pyxrt.bo.cacheable if instruction else pyxrt.bo.host_only,kernel.group_id(1 if instruction else 3))
def put(bo,value):
 bo.write(value.tobytes(),0);bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
words={c['stream']:np.fromfile(root/c['stream']/'program.bin',np.uint32) for c in cases}
instruction=allocate(max(w.nbytes for w in words.values()),True)
first=cases[0]['prefix'];x=allocate(data[first+'_input'].nbytes);parameters=allocate(9216)
parent=allocate(max(c['storage']['bytes'] for c in cases)+128)
def ordered(bits):
 raw=bits.astype(np.int32);return np.where(raw&0x8000,0x8000-(raw&0x7fff),0x8000+raw)
records=[]
for case in cases:
 prefix=case['prefix'];inputs=data[prefix+'_input'];params=data[prefix+'_parameters']
 indices=data[prefix+'_indices'];expected=data[prefix+'_expected'];plan=case['storage'];size=plan['bytes']
 before=np.full(size//2+64,0x7fc1,np.uint16)
 for offset,extent,head,head_bytes,tail,tail_bytes in plan['regions']:
  assert 0<=head<=tail<=offset+extent<=size
  before[head//2:(head+head_bytes)//2]=0
  before[tail//2:(tail+tail_bytes)//2]=0
 footprint=np.zeros(len(before),bool);footprint[indices]=True
 assert len(indices)==case['exports']*8192 and footprint.sum()==len(indices)
 assert not footprint[size//2:].any()
 patched=relocate(host,words[case['stream']],x.address(),parameters.address(),parent.address(),plan['destinations'])
 put(instruction,patched);put(x,inputs);put(parameters,params);maximum=0
 for replay in range(3):
  put(parent,before)
  run=kernel(3,instruction,len(patched),x,x,x,x,x)
  state=run.wait(10000)
  if state!=pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
   raise RuntimeError('Stop after unexpected device state: '+str(state))
  parent.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
  result=np.frombuffer(parent.read(size+128,0),np.uint16).copy();got=result[indices]
  distance=np.abs(ordered(got)-ordered(expected))
  want_nan=((expected&0x7f80)==0x7f80)&((expected&127)!=0);got_nan=((got&0x7f80)==0x7f80)&((got&127)!=0)
  want_inf=(expected&0x7fff)==0x7f80;got_inf=(got&0x7fff)==0x7f80
  bad=(want_nan!=got_nan)|(~want_nan&((want_inf!=got_inf)|(distance>1)))|((expected==0)&(got!=0))
  finite=~(want_nan|got_nan|want_inf|got_inf);current=int(distance[finite].max()) if finite.any() else 0
  maximum=max(maximum,current)
  untouched=np.array_equal(result[~footprint],before[~footprint])
  record={'case':case['name'],'replay':replay,'mismatches':int(bad.sum()),'max_finite_ulp':current,'unwritten_intact':untouched}
  if bad.any() or not untouched:
   record['examples']=[{'element':int(indices[i]),'got':int(got[i]),'expected':int(expected[i])} for i in np.flatnonzero(bad)[:5]]
   if not untouched:record['unexpected_writes']=[int(i) for i in np.flatnonzero((result!=before)&~footprint)[:5]]
   (root/'failed_numerics.json').write_text(json.dumps(record,indent=2))
   raise AssertionError(record)
 for bo,source in ((x,inputs),(parameters,params)):
  bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
  assert bytes(bo.read(source.nbytes,0))==source.tobytes(),'Producer input changed'
 records.append({'case':case['name'],'replays':3,'max_finite_ulp':maximum,'exports':case['exports']})
 print(json.dumps(records[-1]),flush=True)
(root/'numerics.json').write_text(json.dumps({'cases':records},indent=2))
print('REAL RAW + PROJECTED UNARY ROW EXPORTS OK',len(records),'cases, three replays each')
