"""Guarded whole bias-table publication across worker and relocation fringes."""
import ast
from pathlib import Path
import sys

import numpy as np
import pyxrt

from generic_streams import Program, Stream, REGION, STREAM_ABI
from parameter_pack import CHUNK, OBJECT_BYTES, STATE_WORDS, ParameterBias


def run(root):
    tree=ast.parse(Path(__file__).with_name('run_adam_hw.py').read_text())
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('f32','pack_objects')]
    oracle={'np':np,'OBJ':OBJECT_BYTES}
    exec(compile(ast.Module(body=functions,type_ignores=[]), 'existing_pack_reference', 'exec'),oracle)
    for channels in (640,4481):
        spec=ParameterBias(channels,4,16,bias_all=1)
        stream=Stream(next(root.rglob(spec.key+'.bin')).parent,spec.key)
        program=Program(pyxrt,pyxrt.device(0),stream.directory)
        state=np.full(spec.source_view.bytes//2+64,0xa55a,np.uint16)
        values=np.resize(np.array([0x3e80,0x3f00,0x3f80,0xbf80,0xbe00,0x3d80,0x0000],np.uint16),channels)
        for k,value in enumerate(values):
            chunk,lane=divmod(k,CHUNK)
            state[chunk*STATE_WORDS+2*CHUNK+lane]=value
        padded=np.zeros((spec.blocks*128,64,9),np.uint16)
        padded[:channels,0,4]=values
        packed=oracle['pack_objects'](padded,spec.blocks*128,64)[:,0,4]
        stride=spec.bias_objects*OBJECT_BYTES
        staging=program.bo(spec.blocks*stride)
        source=program.bo(state.nbytes)
        program.put(source,state)
        guard=np.full(stride+128,0xa5,np.uint8)
        targets=[(staging,0)]
        for k in range(spec.blocks*spec.bias_targets):
            bo=program.bo(guard.nbytes)
            program.put(bo,guard)
            targets.append((bo,64))
        bound={0:[(source,0)],2:targets}
        # Independent raw-XRT consumer of instruction_binding.h's virtual
        # port ABI, without importing the managed compiler's MLIR modules.
        ports=STREAM_ABI['arguments']
        wide_base=ports*(1+(4096//64)*2)
        for region in range((1<<32)//REGION,len(targets)):
            bound[wide_base+ports*region+2]=[targets[region]]
        program.run(stream,bound,staging)
        observed=np.stack([program.get(bo,guard.size,np.uint8) for bo,_ in targets[1:]])
        wanted=np.repeat(guard[None,:],spec.blocks,axis=0)
        wanted[:,64:-64]=0
        wanted[:,64:64+OBJECT_BYTES]=packed
        wanted=np.repeat(wanted,spec.bias_targets,axis=0)
        state_after=program.get(source,state.size,np.uint16)
        np.savez_compressed(root/(stream.key+'.npz'),observed=observed,expected=wanted,state=state,state_after=state_after)
        np.testing.assert_array_equal(observed,wanted)
        np.testing.assert_array_equal(state_after,state)
        print(stream.key,'bit-exact objects, guards and immutable P',flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
