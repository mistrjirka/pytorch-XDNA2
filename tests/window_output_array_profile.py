"""Full-array same-image tag0/tag7 output-controller binding."""
from pathlib import Path
from dataclasses import replace
import hashlib
import numpy as np
from ml_dtypes import bfloat16
import conv3x3w as cw
from aie.dialects.aie import LockAction,buffer,lock,use_lock
from aie.dialects.aiex import v8bfp16ebs8
from window_stage import WindowPort,TilePort,window_storage,STATE_AT,SUMS_AT,PARTS
from window_fragments import WindowPorts,TileEpilogue
from window_worker import emit_tap_walk,emit_window_transform
from window_kernels import window_kernel_specs
from unary_fragments import KERNEL_SOURCE,export_kernel_specs
from window_output import CONTROL_SOURCE,TileOutputs,control_kernel_specs
from kernel_declarations import declare_kernels
from shared_program import ImageEngine,PreparedEngine
from stage_storage import FrameStorage,StorageType
REPO=Path(__file__).resolve().parents[1]

def engine(mask):
 if mask not in (1,4):raise ValueError('tagged fixture requires mask 1/4')
 core,memory,persistent=window_storage()
 core=replace(core,frames=(*[replace(f,depth=1) if f.name=='second' else f for f in core.frames],
    FrameStorage('export_part',(512,),StorageType.BF16)),stack_bytes=64)
 files=[Path(__file__),CONTROL_SOURCE,KERNEL_SOURCE,REPO/'xdna_train/_native/unary_export_packet.h',
    *[REPO/'xdna_train/_designs'/name for name in ('window_output.py','unary_math.h','unary_bits.h','unary_tile_geometry.h','unary_fragments.py')]]
 variant=f'tagged-output-m{mask}-'+hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()[:16]
 parts={}
 def prepare():
  parts.clear()
  types={'a':np.ndarray[(cw.WIN_ROWS,64),np.dtype[bfloat16]],'b':np.ndarray[(64,16),np.dtype[v8bfp16ebs8]],
   'c':np.ndarray[(64,128),np.dtype[bfloat16]],'rtp':np.ndarray[(64,),np.dtype[np.int32]],
   'part':np.ndarray[(512,),np.dtype[bfloat16]],'control':np.ndarray[(4,),np.dtype[np.int32]],
   'est':np.ndarray[(260,),np.dtype[np.int32]],'i32':np.int32}
  symbols={'zero_kernel_bf16','matmul_window','materialize_half','epilogue_half','epilogue_begin','epilogue_emit'}
  defines={'DIM_M':64,'DIM_K':64,'DIM_N':64,'WIN_R':cw.WIN_ROWS,'include':cw.default_aie_kernels(),
   'GROUP_OUT':cw.GROUP_OUT_ROWS,'RTP_CORE':cw.RTP_CORE,'RTP_EPID':cw.RTP_EPID,'RTP_NPASS':cw.RTP_NPASS}
  kernels=declare_kernels(cw.KERNEL_SRC,types,defines,[s for s in window_kernel_specs() if s.symbol in symbols],kept=('epilogue',))
  kernels.update(declare_kernels(KERNEL_SOURCE,types,{},export_kernel_specs(mask,core_word=cw.RTP_CORE)))
  kernels.update(declare_kernels(CONTROL_SOURCE,types,{},control_kernel_specs()))
  for fn in kernels.values():fn.resolve()
  def bind(binding,placement,col,row,done):
   layout=placement.core.stage('window');base=placement.core.stack_bytes
   control=buffer(binding.tile,types['control'],name=f'output_control_{col}_{row}',initial_value=np.zeros(4,np.int32),address=base+STATE_AT)
   sums=buffer(binding.tile,types['est'],name=f'output_sums_{col}_{row}',initial_value=np.zeros(260,np.int32),address=base+SUMS_AT)
   free=lock(binding.tile,lock_id=8,init=1);full=lock(binding.tile,lock_id=9,init=0);parts[col,row]=(free,full)
   ie,iff,de,df,oe,of,_=binding.locks
   xp=WindowPort(binding.arena,layout.frame('in'),iff,ie,binding.cursors,0)
   bp=WindowPort(binding.arena,layout.frame('second'),df,de,binding.cursors,1)
   cp=TilePort(binding.arena,layout.frame('out'),oe,of,binding.cursors,2)
   pp=WindowPort(binding.arena,layout.frame('export_part'),free,full,binding.cursors,0)
   fields={'NPASS':cw.RTP_NPASS,'MODE':cw.RTP_MODE,'COUNTS':cw.RTP_COUNTS,'NTAPS':cw.RTP_NTAPS,
     'TBASE':cw.RTP_TBASE,'MSRC':cw.RTP_MSRC,'PRO':cw.RTP_PRO,'MINNER':cw.RTP_MINNER,'EPI':cw.RTP_EPI,'EPID':cw.RTP_EPID}
   raw=WindowPorts(xp,bp,cp,binding.parameters,fields)
   legacy=TileEpilogue(raw,kernels['epilogue_half'],kernels['epilogue_emit'],sums,cw.WIN_ROWS)
   def recycle(count):
    assert count==1
    use_lock(oe,LockAction.Release,value=PARTS)
   output=TileOutputs(raw,pp,kernels['window_output_control'],kernels['unary_export_part'],control,recycle,legacy)
   producer=replace(raw,tiles=output)
   transform_output=TileOutputs(raw,pp,kernels['window_output_control'],kernels['unary_export_part'],control,recycle)
   transform=replace(raw,tiles=transform_output)
   def emit():
    output.initialize();kernels['epilogue_begin'](sums)
    emit_tap_walk(producer,kernels['zero_kernel_bf16'],kernels['matmul_window'],binding.parameters[0],len(cw.TAPS))
    output.drain_epilogue(binding.parameters[cw.RTP_EPI])
    emit_window_transform(transform,kernels['materialize_half'],binding.parameters[cw.RTP_MAT],binding.parameters[cw.RTP_MAT2],binding.parameters[cw.RTP_MATR])
   return emit
  return PreparedEngine(tuple(kernels.values()),bind)
 return ImageEngine('window',variant,core,memory,persistent,63,1,prepare),parts


def build_legacy_streams(root,provider):
 import json
 from shared_program import build_program_stream
 from window_stream import create_window_stream,WindowPlacement,WindowBuffers,BufferTarget
 from broadcast_split_dataflow import lock_value_address
 from aie.dialects.aiex import npu_write32
 cases=[]
 for kind in ('plain','mask','dot'):
  options={'groups':2,'wp':18,'chunks':1,'in_cin':64,'narrow':1}
  if kind!='plain':options['epilogue']=64
  if kind=='dot':options['epi_dot']=64
  legacy=create_window_stream(**options)
  def sequence(image,dma,*buffers):
   image.select_engine('window')
   for col,cores in enumerate(image.array.cores):
    for row,binding in enumerate(cores):
     npu_write32(address=lock_value_address(col,row+2,2),value=1)
   descriptor=create_window_stream(placement=WindowPlacement(image.placement.core,image.placement.memory),**options)
   descriptor.emit(image.array,dma,image.completed,WindowBuffers(*(BufferTarget(b) for b in buffers)))
  name='legacy_'+kind
  build_program_stream(root,(provider,),legacy.argument_types,sequence,name,keep_prj=True)
  cases.append({'name':name,'kind':kind,'options':options,'frames':legacy.frames,'completion':legacy.completion,
   'sizes':{'x':int(np.prod(legacy.argument_types[0].__args__[0])),'b':int(np.prod(legacy.argument_types[1].__args__[0]))*9,
   'c':int(np.prod(legacy.argument_types[2].__args__[0])),'xe':int(np.prod(legacy.argument_types[3].__args__[0]))}})
 (root/'legacy.json').write_text(json.dumps(cases,indent=2))
