"""Bounded coefficient inputs preserve records at real BO origins above256MiB."""
import argparse
import ast
from dataclasses import fields
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'xdna_train/_designs')]
from flat_weight_pack import CHUNK, STATE_WORDS, INPUT_WORDS, GatherTile
from parameter_pack import ParameterPack
from program_catalogue import ParameterPackRequest, ProgramRequest
from generic_streams import Session, Stream
from xdna_tools.design_sources import program_source_identity
from xdna_tools.toolchain import managed_python

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,required=True)
parser.add_argument('--prepare-only',action='store_true')
args=parser.parse_args()
request=ProgramRequest((ParameterPackRequest(),))
large=ParameterPack(2048,2048,3,count=1)
specs=(ParameterPack(2048,2048,3,first=large.tile_count-1,count=1),
       ParameterPack(128,128,3,first=1000,count=1,projection='channels',objects=1,
                     part_channels='128',state_order=1))
source=program_source_identity(ROOT/'xdna_train/_designs')
directory=args.root/source/request.identity
if args.prepare_only:
    python=managed_python()
    if python is None:raise RuntimeError('managed IRON is not installed')
    command=[sys.executable,str(ROOT/'xdna_tools/_run_iron.py'),'--python',str(python),
             str(ROOT/'xdna_train/_designs/program_streams.py'),'--out',str(args.root),
             '--request',json.dumps(request.to_dict()),'parameter_pack']
    for spec in specs:
        flags=[item for field in fields(spec) if getattr(spec,field.name)!=''
               for item in ('--'+field.name.replace('_','-'),str(getattr(spec,field.name)))]
        subprocess.run(command+flags,check=True)
    print('PARAMETER SOURCE VIEWS PREPARED',flush=True)
    raise SystemExit(0)

reference=ast.parse((ROOT/'tests/run_adam_hw.py').read_text())
nodes=[node for node in reference.body if isinstance(node,ast.FunctionDef) and node.name in ('f32','pack_objects')]
namespace={'np':np,'OBJ':9216}
exec(compile(ast.Module(body=nodes,type_ignores=[]),'existing_pack_reference','exec'),namespace)
pack=namespace['pack_objects']
streams={str(i):Stream(directory,spec.key) for i,spec in enumerate(specs)}
if any(not stream.path.is_file() for stream in streams.values()):raise RuntimeError('prepare the actual source-view keys first')
session=Session(streams)

def pattern(ordinal):
    return (0x3d00+np.asarray(ordinal,dtype=np.uint64)%127).astype(np.uint16)

for index,spec in enumerate(specs):
    view=spec.source_view
    if index==0:assert view.offset>1<<28 and view.bytes<1<<28
    program=session.program(str(index))
    window=np.full(view.bytes//2,0xa55a,np.uint16)
    for tile in spec.tiles:
        for part in tile.inputs:
            positions=np.arange(part.source,part.source+part.values,dtype=np.uint64)
            assert np.all((positions%STATE_WORDS>=2*CHUNK)&(positions%STATE_WORDS<3*CHUNK))
            ordinals=positions//STATE_WORDS*CHUNK+positions%STATE_WORDS-2*CHUNK
            first=part.source-view.offset//2
            window[first:first+part.values]=pattern(ordinals)
    guard=np.full(64,0xa7,np.uint8)
    sbo=session.bo(program,nbytes=view.offset+view.bytes+64)
    sbo.write(window.tobytes(),view.offset)
    sbo.write(guard.tobytes(),view.offset-64)
    sbo.write(guard.tobytes(),view.offset+view.bytes)
    sbo.sync(session.pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    headers=session.bo(program,np.frombuffer(spec.headers(),np.uint8))
    output=np.full(spec.result_bytes+128,0xa5,np.uint8)
    obo=session.bo(program,output)
    scratch=session.bo(program,np.zeros(spec.scratch_bytes,np.uint8))
    marker=session.bo(program,np.zeros(128,np.uint8))
    targets={0:[(sbo,view.offset)],1:[(headers,0)],2:[(obo,0)],3:[(scratch,0)],4:[(marker,0)]}
    expected=[]
    for tile in spec.tiles:
        matrix=np.zeros((128,64,9),np.uint16)
        if isinstance(tile,GatherTile):
            frame=np.zeros(INPUT_WORDS,np.uint16)
            for part in tile.inputs:
                begin=part.source-view.offset//2
                frame[part.target:part.target+part.values]=window[begin:begin+part.values]
            indices=np.asarray(tile.indices)
            selected=np.zeros(128,np.uint16)
            valid=indices!=0xffff
            selected[valid]=frame[160+indices[valid]]
            matrix[:16,:8,0]=selected.reshape(8,16).T
            expected.append(pack(matrix,128,64)[0,0,0,:144])
        else:
            _,_,_,_,co,ci,nco,nci,tap,ntaps,*_=tile.header
            for c in range(min(nco,spec.cout-co)):
                for i in range(min(nci,spec.cin-ci)):
                    for t in range(tap,tap+ntaps):
                        matrix[(co+c)%128,(ci+i)%64,t]=pattern(((co+c)*spec.cin+ci+i)*spec.kernel**2+t)
            packed=pack(matrix,128,64)
            records=[]
            for band in tile.records:
                first=((band.n%128)//16*8+band.k_group%8)*16*9+(band.n%16)*9
                records.append(packed[0,0,band.tap,first:first+band.length])
            expected.append(np.concatenate(records))
    for replay in range(2):
        program.put(obo,output)
        session.run(str(index),targets)
        got=program.get(obo,len(output),np.uint8)
        for tile,record in enumerate(expected):
            assert np.array_equal(got[tile*spec.output_bytes:tile*spec.output_bytes+len(record)],record),('record',index,replay)
        assert np.array_equal(got[-128:],output[-128:]),('output guard',index,replay)
        sbo.sync(session.pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        assert bytes(sbo.read(view.bytes,view.offset))==window.tobytes(),'immutable source'
        assert bytes(sbo.read(64,view.offset-64))==guard.tobytes(),'source prefix'
        assert bytes(sbo.read(64,view.offset+view.bytes))==guard.tobytes(),'source suffix'
    print('PARAMETER SOURCE VIEW EXACT',index,view.offset,view.bytes,flush=True)
print('PARAMETER SOURCE VIEWS COMPLETE',flush=True)
