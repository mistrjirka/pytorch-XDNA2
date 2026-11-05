"""Real producer -> raw and unary row exports, using one part slot."""
from pathlib import Path
import argparse,ctypes,json,shutil,sys
from dataclasses import asdict
import numpy as np
from ml_dtypes import bfloat16
repo=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(repo),str(repo/'xdna_train/_designs')]
import conv3x3w as cw
from window_kernels import window_kernel_specs
from unary_fragments import KERNEL_SOURCE,export_kernel_specs
from kernel_declarations import KernelSpec,declare_kernels
from dma_program import ProgramDma,DmaFrame,DmaLocks
from program_resources import collect_resource_facts,verify_resource_facts,write_code_resources
from stage_storage import align_up
from aie.utils import config
from aie.dialects.aie import AIEDevice,DMAChannelDir,LockAction,WireBundle,buffer,core,device,flow,lock,tile,use_lock
from aie.dialects.aiex import runtime_sequence
from aie.dialects.arith import index_cast
from aie.ir import IntegerType
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_
from aie.utils.compile.utils import compile_external_kernel,compile_mlir_module

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory',type=Path)
parser.add_argument('sources',type=int,choices=(1,2))
parser.add_argument('exports',type=int,choices=(3,4))
parser.add_argument('narrow',type=int,choices=(0,1))
parser.add_argument('host_library',type=Path)
parser.add_argument('--mask',type=int,choices=range(8),default=7)  # forward sets: no saved window
args=parser.parse_args()
out=args.directory;sources=args.sources;exports=args.exports;narrow=bool(args.narrow)
host=ctypes.CDLL(str(args.host_library));host.unary_export_region_bytes.restype=ctypes.c_uint64
region=int(host.unary_export_region_bytes())//2
out.mkdir();project=out/'project';project.mkdir()
type_of=lambda shape,dtype:np.ndarray[shape,np.dtype[dtype]]
win=cw.WIN_ROWS;size=win*cw.K_STEP
x_type=type_of((win,cw.K_STEP),bfloat16);y_type=type_of((64,128),bfloat16)
part_type=type_of((512,),bfloat16);b_type=type_of((2304,),np.int32);control_type=type_of((4,),np.int32)
dma=ProgramDma();kernels=[]
with mlir_mod_ctx() as ctx:
 @device(AIEDevice.npu2)
 def dev():
  shim,compute=tile(0,0),tile(0,2)
  x=buffer(compute,x_type,name='x');obj=buffer(compute,b_type,name='object')
  raw=buffer(compute,y_type,name='raw');part=buffer(compute,part_type,name='part')
  controls=buffer(compute,control_type,name='controls')
  xe,xf,be,bf,ye,yf=[lock(compute,lock_id=i,init=1 if i%2==0 else 0) for i in range(6)]
  specs=[s for s in window_kernel_specs() if s.symbol=='materialize_half']
  mat=declare_kernels(cw.KERNEL_SRC,{'a':x_type,'c':y_type,'i32':np.int32},
      {'DIM_M':cw.M_CORE,'DIM_K':cw.K_STEP,'DIM_N':cw.NH,'WIN_R':win,'include':cw.default_aie_kernels()},specs)['materialize_half']
  render=declare_kernels(KERNEL_SOURCE,
      {'c':y_type,'a':x_type,'b':b_type,'part':part_type,'rtp':b_type,'i32':np.int32},{},
      export_kernel_specs(args.mask,core_word=cw.RTP_CORE,window_rows=win))['unary_export_part']
  read=declare_kernels(Path(__file__).with_name('unary_exports_hw.cc'),
      {'b':b_type,'control':control_type},{},
      [KernelSpec('unary_export_controls',('b','control'),('-I'+str(repo/'xdna_train/_native'),))])['unary_export_controls']
  for function in (mat,render,read):function.resolve();kernels.append(function)
  flow(shim,WireBundle.DMA,0,compute,WireBundle.DMA,0)
  flow(shim,WireBundle.DMA,1,compute,WireBundle.DMA,1)
  flow(compute,WireBundle.DMA,0,shim,WireBundle.DMA,0)
  @core(compute,stack_size=4096)
  def body():
   for _ in range_(4294967295):
    use_lock(bf,LockAction.AcquireGreaterEqual,value=1)
    read(obj,controls)
    for half in range_(2):
     for source in range_(controls[2]):
      use_lock(xf,LockAction.AcquireGreaterEqual,value=1)
      mat(x,raw,index_cast(IntegerType.get_signless(32),half),controls[1],index_cast(IntegerType.get_signless(32),source),1)
      use_lock(xe,LockAction.Release,value=1)
    for output in range_(controls[3]):
     for ordinal in range_(16):
      use_lock(ye,LockAction.AcquireGreaterEqual,value=1)
      render(raw,x,obj,part,obj,controls[0],index_cast(IntegerType.get_signless(32),output),
             index_cast(IntegerType.get_signless(32),ordinal))
      use_lock(yf,LockAction.Release,value=1)
    use_lock(be,LockAction.Release,value=1)
  # Virtual regions use the existing any-BO pointer ABI, not tensor shapes.
  @runtime_sequence(type_of((4*size,),bfloat16),b_type,type_of((2*exports*region,),bfloat16),
                    type_of((1,),bfloat16),type_of((1,),bfloat16))
  def sequence(inputs,parameters,output,unused0,unused1):
   stride=64 if narrow else 128
   drains=[DmaFrame(output,4096,offset=j*region,dimensions=((64,stride),(64,1))) for j in range(2*exports)]
   transfers=(
    dma.configure(compute,DMAChannelDir.S2MM,0,[DmaFrame(x,size,locks=DmaLocks(xe,xf)) for _ in range(2*sources)]),
    dma.configure(compute,DMAChannelDir.S2MM,1,[DmaFrame(obj,2304,locks=DmaLocks(be,bf))]),
    dma.configure(compute,DMAChannelDir.MM2S,0,[DmaFrame(part,512,locks=DmaLocks(yf,ye))],repeat_count=16*exports-1),
    dma.configure(shim,DMAChannelDir.MM2S,0,[DmaFrame(inputs,2*sources*size)]),
    dma.configure(shim,DMAChannelDir.MM2S,1,[DmaFrame(parameters,2304)]),
    dma.configure(shim,DMAChannelDir.S2MM,0,drains,issue_token=True))
   dma.start(*transfers);dma.retire_drained(transfers,(transfers[-1],))
 ctx.module.operation.verify()
 source=str(ctx.module);marker='stack_size = 4096 : i32'
 if source.count(marker)!=1:raise ValueError('expected one fixture stack reservation')
 for kernel in kernels:compile_external_kernel(kernel,str(project),'aie2p')
 original_project=project;budget=4096
 # Register allocation can change with the operation subset. Use the actual
 # linked call graph, then re-link the new placement before publishing it.
 for attempt in range(4):
  if attempt:
   project=out/f'project_stack{budget}';project.mkdir()
   for name in ('materialize_half.o','unary_export_part.o','unary_export_controls.o'):
    shutil.copyfile(original_project/name,project/name)
  module=source.replace(marker,f'stack_size = {budget} : i32')
  (project/'generated.mlir').write_text(module)
  compile_mlir_module(module,insts_path=str(project/'candidate.bin'),xclbin_path=str(project/'candidate.xclbin'),
                      work_dir=str(project),options=['--alloc-scheme=basic-sequential'])
  facts=collect_resource_facts(project,Path(config.peano_install_dir())/'bin/llvm-readelf')
  needed=align_up(facts.required_stack,64)
  if needed>budget:
   (out/f'probe_stack{budget}.json').write_text(json.dumps(asdict(facts),indent=2))
   if needed>65536:raise ValueError('fixture stack exceeds core data memory')
   budget=needed
   continue
  verify_resource_facts(facts)
  write_code_resources(project,out/'program.resources.json','unary-row-exports-proof')
  (out/'generated.mlir').write_text(module)
  shutil.copyfile(project/'candidate.bin',out/'program.bin')
  shutil.copyfile(project/'candidate.xclbin',out/'program.xclbin')
  break
 else:raise ValueError('fixture stack budget did not converge')
(out/'layout.json').write_text(json.dumps({'window_rows':win,'group_rows':cw.GROUP_OUT_ROWS,'core_word':cw.RTP_CORE,
 'passes_word':cw.RTP_NPASS,'sources':sources,'exports':exports,'narrow':narrow,'region_bytes':region*2}))
print('RAW + UNARY ROW EXPORTS BUILT',sources,exports,narrow,flush=True)
