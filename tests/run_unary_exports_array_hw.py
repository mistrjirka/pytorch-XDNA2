"""One loaded full-array image, real producers, complete canonical row outputs."""
from pathlib import Path
import json,sys
import numpy as np
import pyxrt
repo=Path(__file__).resolve().parents[1];sys.path.insert(0,str(repo/'tests'))
from generic_streams import COMPLETION_BYTES
from unary_exports_support import load_host,relocate
root=Path(sys.argv[1]);host=load_host(root.parent/'host.so')
cases=json.loads((root/'references/cases.json').read_text());data=np.load(root/'references/references.npz')
expected_kinds={kind for kind in ('conv_narrow','conv_wide','copy','copy_wide','sum')
 if (kind!='copy_wide' or cases[0]['mask']==1024) and ('conv' if kind.startswith('conv') else 'materialize') in cases[0]['producers']}
assert {c['kind'] for c in cases}==expected_kinds
dev=pyxrt.device(0);image=pyxrt.xclbin(str(root/'program.xclbin'));dev.register_xclbin(image)
context=pyxrt.hw_context(dev,image.get_uuid());kernel=pyxrt.kernel(context,'MLIR_AIE')
def allocate(size,instr=False):
 return pyxrt.bo(dev,max(size,4096),pyxrt.bo.cacheable if instr else pyxrt.bo.host_only,kernel.group_id(1 if instr else 3))
def put(bo,array):
 bo.write(array.tobytes(),0);bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
def ordered(a):
 v=a.astype(np.int32);return np.where(v&0x8000,0x8000-(v&0x7fff),0x8000+v)
words={c['name']:np.fromfile(root/(c['name']+'.bin'),np.uint32) for c in cases}
first=cases[0]['name'];x=allocate(data[first+'_input'].nbytes);b=allocate(data[first+'_parameters'].nbytes)
y=allocate(max(c['storage']['bytes'] for c in cases)+128);marker=allocate(COMPLETION_BYTES)
instr=allocate(max(v.nbytes for v in words.values()),True);results=[]
for case in cases:
 name=case['name'];inputs=data[name+'_input'];params=data[name+'_parameters'];indices=data[name+'_indices'];expected=data[name+'_expected']
 plan=case['storage'];size=plan['bytes'];before=np.full(size//2+64,0x7fc1,np.uint16)
 for offset,extent,head,head_bytes,tail,tail_bytes in plan['regions']:
  before[head//2:(head+head_bytes)//2]=0;before[tail//2:(tail+tail_bytes)//2]=0
 footprint=np.zeros(len(before),bool);footprint[indices]=True
 assert len(indices)==32*8192*case['exports']==footprint.sum()
 assert not footprint[size//2:].any()
 patched=relocate(host,words[name],x.address(),b.address(),y.address(),case['offsets'],markers=marker.address())
 put(instr,patched);put(x,inputs);put(b,params);maximum=0
 for replay in range(3):
  put(y,before);put(marker,np.full(COMPLETION_BYTES//2,0x7fc1,np.uint16))
  run=kernel(3,instr,len(patched),x,x,x,x,x);state=run.wait(10000)
  if state!=pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:raise RuntimeError('Stop on device state '+str(state))
  y.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
  result=np.frombuffer(y.read(size+128,0),np.uint16).copy();got=result[indices]
  distance=np.abs(ordered(got)-ordered(expected))
  want_nan=((expected&0x7f80)==0x7f80)&((expected&127)!=0);got_nan=((got&0x7f80)==0x7f80)&((got&127)!=0)
  want_inf=(expected&0x7fff)==0x7f80;got_inf=(got&0x7fff)==0x7f80
  limit=np.ones(len(expected),np.int32);limit[:32*8192]=0
  bad=(got!=expected) if case['mask']==1024 else (want_nan!=got_nan)|(~want_nan&((want_inf!=got_inf)|(distance>limit)))|((expected==0)&(got!=0))
  finite=~(want_nan|got_nan|want_inf|got_inf);current=int(distance[finite].max()) if finite.any() else 0
  maximum=max(maximum,current);untouched=np.array_equal(result[~footprint],before[~footprint])
  if bad.any() or not untouched:
   record={'case':name,'replay':replay,'mismatches':int(bad.sum()),'max_finite_ulp':current,'untouched':untouched,
     'examples':[(int(indices[i]),int(got[i]),int(expected[i])) for i in np.flatnonzero(bad)[:8]],
     'unexpected_writes':np.flatnonzero((result!=before)&~footprint)[:8].tolist()}
   (root/'failed_numerics.json').write_text(json.dumps(record,indent=2));np.save(root/'failed_output.npy',result)
   raise AssertionError(record)
 for bo,source in ((x,inputs),(b,params)):
  bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
  assert bytes(bo.read(source.nbytes,0))==source.tobytes(),'Input or parameter mutated'
 results.append({'case':name,'workers':32,'replays':3,'max_finite_ulp':maximum,'raw_exact':True,'untouched':True})
 print(json.dumps(results[-1]),flush=True)
(root/'numerics.json').write_text(json.dumps(results,indent=2))
print('FULL ARRAY RAW AND PROJECTED EXPORTS OK',len(results),'cases',flush=True)
