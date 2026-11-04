"""Full-array same-image tag0/tag7 streams on the production window engine."""
import numpy as np


def engine(mask):
 """The production window engine with the legacy epilogue and one unary export."""
 from engine_catalogue import ProgramSelection
 from shared_engines import window_engine
 names={1:'tanh',4:'clamp'}
 if mask not in names:raise ValueError('tagged fixture requires mask 1/4')
 return window_engine(ProgramSelection(('conv','materialize'),('epilogue',names[mask])))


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
