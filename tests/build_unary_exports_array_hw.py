"""Full-array exports through the real shared program builder.

Build with IRON Python. Masks 3/7 select fixture cases, not production policy.
A verified resource rejection exits with 2 and retains its compiler evidence.
"""
from pathlib import Path
import argparse,ctypes,json,shutil,sys
import numpy as np
from ml_dtypes import bfloat16
repo=Path(__file__).resolve().parents[1];sys.path[:0]=[str(repo),str(repo/'xdna_train/_designs')]
import conv3x3w as cw
from unary_exports_array_profile import engine
from shared_program import build_program_stream
from program_resources import ResourceOverflow
from dma_program import DmaFrame,DmaLocks
from broadcast_split_dataflow import PACKET_ROWS,lock_value_address
from window_stage import WINDOW,OBJ
from aie.dialects.aie import DMAChannelDir as D
from aie.dialects.aiex import npu_write32,v8bfp16ebs8

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory',type=Path)
parser.add_argument('depth',type=int,choices=(1,2))
parser.add_argument('host_library',type=Path)
parser.add_argument('mask',type=int,choices=(1,3,4,7,1024))
parser.add_argument('producers',choices=('conv','materialize','conv+materialize'))
parser.add_argument('--reuse-image',type=Path)
parser.add_argument('--tagged-controller',action='store_true')
args=parser.parse_args()
if args.tagged_controller:
 if args.depth!=2 or args.mask not in (1,4) or args.producers!='conv+materialize':
  parser.error('tagged fixture requires the production B depth 2, mask 1/4 and conv+materialize')
elif args.mask not in (3,7,1024):parser.error('export fixture requires mask 3/7/1024')
root=args.directory;depth=args.depth;mask=args.mask;producers=frozenset(args.producers.split('+'));root.mkdir()
if args.reuse_image is not None:
 reference=args.reuse_image
 for name in ('program.xclbin','program.resources.json','program.conflict.json'):
  if (reference/name).is_file():shutil.copyfile(reference/name,root/name)
host=ctypes.CDLL(str(args.host_library));host.unary_export_region_bytes.restype=ctypes.c_uint64
region=host.unary_export_region_bytes()//2
win=cw.WIN_ROWS
kind_names=tuple(kind for kind in ('conv_narrow','conv_wide','copy','copy_wide','sum')
    if (kind!='copy_wide' or mask==1024) and ('conv' if kind.startswith('conv') else 'materialize') in producers)
cases=[]
for kind in kind_names:
 for exports in ((2,) if args.tagged_controller else (3,4) if mask==7 else (3,)):
  channels=4 if kind=='conv_narrow' else 96 if kind=='conv_wide' else 35 if kind.startswith('copy') else 64
  width=128 if kind in ('conv_wide','copy_wide') else 64
  half_rows=0 if width==128 else 2048 if kind=='conv_narrow' else 64
  core_scale=2 if kind in ('copy','sum') else 1
  group_rows=2048 if width==128 else 4096
  sources=2 if kind=='sum' else 1
  inputs=2 if kind=='conv_narrow' or kind=='sum' else 1
  objects=3 if kind=='conv_narrow' else 2 if kind=='conv_wide' else 1
  cases.append({'name':f'{kind}_o{exports}','kind':kind,'exports':exports,'channels':channels,'shape':[width,group_rows,half_rows,core_scale,1],
      'sources':sources,'inputs':inputs,'objects':objects,'batch':16 if mask==1024 else 2,'height':16,'width':16,'window_rows':win,'mask':mask,'producers':sorted(producers)})

type_of=lambda shape,dtype:np.ndarray[shape,np.dtype[dtype]]
arguments=(type_of((8*2*4*win*64,),bfloat16),type_of((3*1024,),v8bfp16ebs8),
           type_of((4*region,),bfloat16),type_of((1,),bfloat16),type_of((64,),bfloat16))
if args.tagged_controller:
 from window_output_array_profile import engine as tagged_engine
 provider,part_locks=tagged_engine(mask),None
else:provider,part_locks=engine(depth,mask,producers)

def sequence(case):
 def emit(image,dma,inputs,weights,output,unused,markers):
  array=image.array
  cc=image.placement.core.stage('window');mc=image.placement.memory.stage('window')
  image.select_engine('window')
  locks=part_locks if part_locks is not None else image.engine_resources('window')['export_parts']
  if cc.frame('second').frame.depth!=depth:raise ValueError('stream B depth differs from the image')
  wp=case['width']+2
  params=[0]*63
  params[cw.RTP_NPASS]=2 if case['kind']=='conv_narrow' else 1
  params[cw.RTP_MODE]=0 if case['kind']=='conv_narrow' else 2
  params[cw.RTP_EXTRA]=1
  if args.tagged_controller:params[cw.RTP_EPI]=1
  if case['kind'].startswith('conv'):
   params[0]=1;params[cw.RTP_COUNTS+1]=1;params[cw.RTP_NTAPS+1]=1
   params[cw.RTP_TBASE+1]=cw.RTP_OFFS[1];params[cw.RTP_OFFS[1]]=wp+1
  else:
   params[cw.RTP_MAT]=1;params[cw.RTP_MAT2]=1;params[cw.RTP_MATR]=wp+1
   params[cw.RTP_MSRC]=case['sources'];params[cw.RTP_MINNER]=1 if case['kind']=='copy_wide' else 2
  for col in range(8):
   npu_write32(address=lock_value_address(col,1,10),value=mc.frame('second').frame.depth*4)
   for row,binding in enumerate(array.cores[col]):
    for index,value in enumerate(params):binding.parameters[index]=value
    binding.parameters[cw.RTP_CORE]=(col*4+row)*64
    npu_write32(address=lock_value_address(col,row+2,2),value=depth)
    if args.tagged_controller:npu_write32(address=lock_value_address(col,row+2,4),value=16)
    npu_write32(address=lock_value_address(col,row+2,8),value=1)
    npu_write32(address=lock_value_address(col,row+2,9),value=0)
    npu_write32(address=lock_value_address(col,row+2,6),value=1)
  tasks=[];drains=[]
  for col in range(8):
   mt=array.memory[col];ml=mt.locks;mi=mc.frame('in');mo=mc.frame('out')
   part_bytes=mi.frame.frame_bytes//4;tile_bytes=mo.frame.frame_bytes//4
   tasks.append(dma.configure(mt.tile,D.S2MM,4,[DmaFrame(mt.arena,mi.frame.frame_bytes,mi.offset,locks=DmaLocks(ml[0],ml[1],4,4))],repeat_count=case['inputs']-1))
   tasks.append(dma.configure(mt.tile,D.MM2S,0,[DmaFrame(mt.arena,part_bytes,mi.offset+row*part_bytes,
       packet=(0,PACKET_ROWS[row]),locks=DmaLocks(ml[1],ml[0])) for row in range(4)],repeat_count=case['inputs']-1))
   for row,binding in enumerate(array.cores[col]):
    ie,iff,de,df,*_=binding.locks
    tasks.append(dma.configure(binding.tile,D.S2MM,0,[DmaFrame(binding.arena,WINDOW,cc.frame('in').offset,
       locks=DmaLocks(ie,iff),dimensions=((win,16),(8,win*16),(16,1)))],repeat_count=case['inputs']-1))
    tasks.append(dma.configure(binding.tile,D.S2MM,1,[DmaFrame(binding.arena,OBJ,cc.frame('second').slot_offset(i%depth),
       locks=DmaLocks(de,df)) for i in range(case['objects'])]))
    empty,full=locks[col,row]
    tasks.append(dma.configure(binding.tile,D.MM2S,0,[DmaFrame(binding.arena,1024,cc.frame('export_part').offset,
       locks=DmaLocks(full,empty))],repeat_count=16*case['exports']-1))
    tasks.append(dma.configure(mt.tile,D.S2MM,row,[DmaFrame(mt.arena,tile_bytes,mo.offset+row*tile_bytes,
       locks=DmaLocks(ml[2+row*2],ml[3+row*2]))],repeat_count=case['exports']-1))
   tasks.append(dma.configure(mt.tile,D.MM2S,1,[DmaFrame(mt.arena,tile_bytes,mo.offset+row*tile_bytes,
       locks=DmaLocks(ml[3+row*2],ml[2+row*2])) for row in range(4)],repeat_count=case['exports']-1))
   count=4*win*64
   tasks.append(dma.configure(array.shims[col],D.MM2S,0,[DmaFrame(inputs,count,(col*2+i)*count) for i in range(case['inputs'])]))
   stride,_,half_rows,scale,_=case['shape']
   half_stride=half_rows*stride if stride==64 else 64
   # The pinned lowering wrapped virtual byte offsets above 4 GiB. Use one
   # region per output, with column placement inside that bounded region.
   for export in range(case['exports']):
    task=dma.configure(array.shims[col],D.S2MM,0,[DmaFrame(output,8192,export*region+(wp+1+col*4*64*scale)*stride,
        dimensions=((4,64*scale*stride),(2,half_stride),(64,stride),(64,1)))],repeat_count=3,issue_token=True)
    tasks.append(task);drains.append(task)
  mt=array.memory[0];ms=mc.frame('second');ml=mt.locks
  tasks.append(dma.configure(mt.tile,D.S2MM,5,[DmaFrame(mt.arena,OBJ,ms.slot_offset(i%ms.frame.depth),
      locks=DmaLocks(ml[10],ml[11],4,4)) for i in range(case['objects'])]))
  tasks.append(dma.configure(mt.tile,D.MM2S,2,[DmaFrame(mt.arena,OBJ,ms.slot_offset(i%ms.frame.depth),
      locks=DmaLocks(ml[11],ml[10],4,4)) for i in range(case['objects'])]))
  tasks.append(dma.configure(array.shims[0],D.MM2S,1,[DmaFrame(weights,1024*case['objects'])]))
  dma.start(*tasks);dma.retire_drained(tasks,drains)
  image.complete_stage('window',dma,markers,0,element_bytes=2)
 return emit

for case in cases:
 try:
  build_program_stream(root,(provider,),arguments,sequence(case),case['name'],keep_prj=True)
 except ResourceOverflow as error:
  (root/'verified-conflict.json').write_text(json.dumps(error.conflict.to_dict(),indent=2))
  print('VERIFIED PROFILE CONFLICT',depth,error,flush=True)
  raise SystemExit(2)
if args.tagged_controller:
 from window_output_array_profile import build_legacy_streams
 build_legacy_streams(root,provider)
(root/'cases.json').write_text(json.dumps(cases,indent=2))
print('FULL ARRAY EXPORT PROGRAM READY',depth,len(cases),'streams',flush=True)
