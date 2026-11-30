"""Alternate real tag0 saved/dot reductions and tag7 exports on one loaded image."""
from pathlib import Path
import ctypes,json,sys
import numpy as np
import pyxrt
repo=Path(__file__).resolve().parents[1];sys.path.insert(0,str(repo/'tests'))
from generic_streams import COMPLETION_ARGUMENT, COMPLETION_BYTES
from unary_exports_support import load_host,relocate
root=Path(sys.argv[1]);host=load_host(root.parent/'host.so')
legacy_host=ctypes.CDLL(str(root.parent/'legacy_host.so'))
legacy_host.tagged_legacy_relocate.argtypes=[ctypes.POINTER(ctypes.c_uint32),ctypes.c_size_t,ctypes.c_uint64,ctypes.POINTER(ctypes.c_uint64),ctypes.c_uint,ctypes.c_uint]
legacy_host.tagged_legacy_relocate.restype=ctypes.c_int
cases=json.loads((root/'references/cases.json').read_text())
legacy=json.loads((root/'references/legacy.json').read_text())
data=np.load(root/'references/references.npz');old=np.load(root/'references/legacy.npz')
words={name:np.fromfile(root/(name+'.bin'),np.uint32) for name in [*[c['name'] for c in cases],*[c['name'] for c in legacy]]}
dev=pyxrt.device(0);image=pyxrt.xclbin(str(root/'program.xclbin'));dev.register_xclbin(image)
context=pyxrt.hw_context(dev,image.get_uuid());kernel=pyxrt.kernel(context,'MLIR_AIE')
def allocate(size,instr=False):
 return pyxrt.bo(dev,max(size,4096),pyxrt.bo.cacheable if instr else pyxrt.bo.host_only,kernel.group_id(1 if instr else 3))
def put(bo,array):
 bo.write(array.tobytes(),0);bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
def get(bo,size,dtype=np.uint16):
 bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
 return np.frombuffer(bo.read(size,0),dtype).copy()
def unchanged(bo,source):
 assert get(bo,source.nbytes,np.uint8).tobytes()==source.tobytes(),'Input or parameter mutated'
def ordered(a):
 v=a.astype(np.int32);return np.where(v&0x8000,0x8000-(v&0x7fff),0x8000+v)
instr=allocate(max(w.nbytes for w in words.values()),True)
marker=allocate(2*COMPLETION_BYTES);marker_before=np.full(COMPLETION_BYTES,0x7fc1,np.uint16)
def dispatch(patched,base):
 put(instr,patched);put(marker,marker_before)
 state=kernel(3,instr,len(patched),base,base,base,base,base).wait(10000)
 if state!=pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:raise RuntimeError('Stop on device state '+str(state))
 assert np.array_equal(get(marker,2*COMPLETION_BYTES)[COMPLETION_BYTES//2:],marker_before[COMPLETION_BYTES//2:]),'Completion guard overwritten'
first=cases[0]['name'];x=allocate(data[first+'_input'].nbytes);b=allocate(data[first+'_parameters'].nbytes)
y=allocate(max(c['storage']['bytes'] for c in cases)+128)
lx=allocate(max(old[c['reference']+'_input'].nbytes for c in legacy))
lb=allocate(max(old[c['reference']+'_parameters'].nbytes for c in legacy))
lsaved=allocate(max(old[c['reference']+'_saved'].nbytes for c in legacy));ldot=allocate(max(old[c['reference']+'_dot'].nbytes for c in legacy))
ly=allocate(max(c['margin']+c['output_bytes'] for c in legacy)+128)
sums_bytes=32*8192*2;lsums=allocate(sums_bytes+128)
results=[]
def run_export(case,replay):
 name=case['name'];inputs=data[name+'_input'];params=data[name+'_parameters'];indices=data[name+'_indices'];expected=data[name+'_expected']
 # Reject malformed stage actions before a DMA can leave the controller waiting.
 packet=params.view(np.uint32)[(case['objects']-1)*2304:case['objects']*2304]
 assert packet[775]==7 and packet[776]==case['exports']==2
 assert packet[1799]==7 and packet[1800]==case['exports']
 plan=case['storage'];size=plan['bytes'];before=np.full(size//2+64,0x7fc1,np.uint16)
 for offset,extent,head,head_bytes,tail,tail_bytes in plan['regions']:
  before[head//2:(head+head_bytes)//2]=0;before[tail//2:(tail+tail_bytes)//2]=0
 footprint=np.zeros(len(before),bool);footprint[indices]=True
 assert footprint.sum()==len(indices)==32*8192*case['exports']
 patched=relocate(host,words[name],x.address(),b.address(),y.address(),case['offsets'],markers=marker.address())
 put(x,inputs);put(b,params);put(y,before);dispatch(patched,x)
 result=get(y,size+128);got=result[indices];distance=np.abs(ordered(got)-ordered(expected))
 limit=np.ones(len(expected),np.int32);limit[:32*8192]=0
 bad=(distance>limit)|((expected==0)&(got!=0))
 untouched=np.array_equal(result[~footprint],before[~footprint])
 if bad.any() or not untouched:
  np.save(root/'tagged_failed_output.npy',result)
  raise AssertionError({'case':name,'replay':replay,'mismatches':int(bad.sum()),'untouched':untouched,
    'examples':[(int(indices[i]),int(got[i]),int(expected[i])) for i in np.flatnonzero(bad)[:8]]})
 unchanged(x,inputs);unchanged(b,params)
 record={'case':name,'replay':replay,'tag':7,'workers':32,'max_ulp':int(distance.max()),'raw_exact':True,'guards':True}
 results.append(record);print(json.dumps(record),flush=True)
def run_legacy(case):
 name=case['reference'];kind=case['kind'];inputs=old[name+'_input'];params=old[name+'_parameters'];saved=old[name+'_saved'];dot=old[name+'_dot']
 if kind!='plain':assert params[-9216:].view(np.uint32)[775]==0
 for bo,source in ((lx,inputs),(lb,params),(lsaved,saved),(ldot,dot)):put(bo,source)
 size=case['margin']+case['output_bytes'];before=np.full(size//2+64,0x7fc1,np.uint16)
 sums_before=np.full(sums_bytes//2+64,0x7fc1,np.uint16)
 put(ly,before);put(lsums,sums_before)
 targets=np.zeros((5,2),np.uint64)
 targets[0,0]=lx.address();targets[1,0]=lb.address();targets[2,0]=ly.address()+case['margin']
 if kind!='plain':targets[3,0]=lsaved.address();targets[4,0]=lsums.address()
 if kind=='dot':targets[3,1]=ldot.address()
 targets[COMPLETION_ARGUMENT,1]=marker.address()
 patched=words[case['name']].copy()
 count=legacy_host.tagged_legacy_relocate(patched.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),len(patched),lx.address(),
   targets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),0 if kind=='plain' else 2 if kind=='dot' else 1,int(kind!='plain'))
 assert count>0,'Legacy relocation rejected'
 dispatch(patched,lx)
 got=get(ly,size+128);start=case['margin']//2;end=start+case['output_bytes']//2
 expected=old[name+'_expected'];bad=got[start:end]!=expected
 guards=np.array_equal(got[:start],before[:start]) and np.array_equal(got[end:],before[end:])
 if bad.any() or not guards:
  np.save(root/'legacy_failed_output.npy',got)
  raise AssertionError({'case':name,'mismatches':int(bad.sum()),'guards':guards,
    'examples':[(int(i),int(got[start+i]),int(expected[i])) for i in np.flatnonzero(bad)[:8]]})
 s=get(lsums,sums_bytes+128);assert np.array_equal(s[sums_bytes//2:],sums_before[sums_bytes//2:]),'Sums guard overwritten'
 if kind!='plain':
  e=np.arange(512);locations=((e%64)//8)*128+(e//64)*8+e%8
  actual=np.stack([s[i*8192+locations].copy().view(np.float32) for i in range(32)])
  expected_sums=old[name+'_sums']
  if not np.array_equal(actual,expected_sums):
   np.save(root/'legacy_failed_sums.npy',actual)
   raise AssertionError({'case':name,'sum_mismatches':int((actual!=expected_sums).sum()),'max_abs':float(np.abs(actual-expected_sums).max())})
 else:assert np.array_equal(s,sums_before),'Plain stage wrote sums'
 for bo,source in ((lx,inputs),(lb,params),(lsaved,saved),(ldot,dot)):unchanged(bo,source)
 record={'case':name,'tag':0,'workers':32,'raw_exact':True,'sums_exact':True,'guards':True}
 results.append(record);print(json.dumps(record),flush=True)
for replay in range(3):
 for index,case in enumerate(cases):
  run_export(case,replay)
  if index<3:run_legacy(legacy[replay*3+index])
(root/'tagged_numerics.json').write_text(json.dumps(results,indent=2))
print('SAME IMAGE TAGGED EXPORT AND LEGACY SAVED/DOT/REDUCTION OK',len(results),'dispatches',flush=True)
