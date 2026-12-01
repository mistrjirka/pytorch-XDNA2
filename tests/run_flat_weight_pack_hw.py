#!/usr/bin/env python3
"""Tensor-order P to BFP16 records, using the production quantizer and DMA path."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'xdna_train/_designs')]
from flat_weight_pack import CHUNK,STATE_WORDS,INPUT_WORDS,GatherTile
from parameter_pack import ParameterPack
from program_catalogue import ParameterPackRequest,ProgramRequest
from xdna_tools.design_sources import program_source_identity
from xdna_tools.toolchain import managed_python
from generic_streams import Session,Stream

parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,required=True)
parser.add_argument('--prepare-only',action='store_true')
parser.add_argument('--case',choices=('records','mapped','mapped_one','pixels','spatial'),default='records')
args=parser.parse_args()
request=ProgramRequest((ParameterPackRequest(),))
if args.case=='pixels':
    specs=[]
    for channels,pixels in ((3,6),(65,4)):
        for transpose in (0,1):
            options=dict(cin=channels*pixels,cout=4,kernel=1,transpose=transpose,
                         projection='pixels',pixel_channels=channels,pixels=pixels,objects=1)
            total=ParameterPack(**options,count=1).tile_count
            specs.extend(ParameterPack(**options,first=first,count=min(32,total-first)) for first in range(0,total,32))
elif args.case=='spatial':
    specs=[ParameterPack(32,32,k,transpose,count=8,objects=1,slot=9 if transpose else 10)
           for k in (2,4) for transpose in (0,1)]
elif args.case=='mapped_one':
    specs=[ParameterPack(3,17,5,projection='columns',objects=1,count=1)]
elif args.case=='mapped':
    # One dense control protects the original header branch. Earlier six-case
    # record evidence remains retained rather than repeated wholesale.
    specs=[ParameterPack(3,17,3,count=3)]
    for projection,kernel,transpose,phase in [('columns',5,0,0),('stem',7,0,0),('four',4,0,7),('four',4,1,1)]:
        options=dict(cin=3,cout=17,kernel=kernel,transpose=transpose,projection=projection,objects=1,
                     stride2=phase,stride=2 if projection=='stem' else 1,padding=3 if projection=='stem' else 0)
        total=ParameterPack(**options,count=1).tile_count
        specs.extend(ParameterPack(**options,first=first,count=min(32,total-first)) for first in range(0,total,32))
else:
    specs=[ParameterPack(c,o,k,t,count=n) for c,o,k,t,n in
           [(3,17,3,0,3),(3,17,3,1,2),(65,17,3,0,15),(65,17,3,1,18),
            (3,4,4,0,1),(8,8,17,1,1)]]
source=program_source_identity(ROOT/'xdna_train/_designs')
directory=args.root/source/request.identity
if args.prepare_only:
    python=managed_python()
    if python is None:
        raise RuntimeError('managed IRON is not installed')
    command=[sys.executable,str(ROOT/'xdna_tools/_run_iron.py'),'--python',str(python),
             str(ROOT/'xdna_train/_designs/program_streams.py'),'--out',str(args.root),
             '--request',json.dumps(request.to_dict()),'parameter_pack']
    def build(spec):
        flags=[item for name in ('cin','cout','kernel','transpose','first','count','objects','slot','stride2','projection','stride','padding','pixel_channels','pixels')
               if getattr(spec,name)!='' for item in ('--'+name.replace('_','-'),str(getattr(spec,name)))]
        log=args.root/'compiler'/f'{spec.key}.log'
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('w') as stream:
            done=subprocess.run(command+flags,stdout=stream,stderr=subprocess.STDOUT,text=True)
        if done.returncode:
            raise RuntimeError(f'parameter pack build exited {done.returncode}; see {log}')
        result=json.loads(log.read_text().strip().splitlines()[-1])
        assert result['key']==spec.key and Path(result['directory'])==directory,result
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(build,specs))
    print('PARAMETER PACK PREPARED',len(specs),str(directory),flush=True)
    raise SystemExit(0)

# Reuse the established independent host-packer reference without executing
# that script's device setup or Adam tests.
tree=ast.parse((ROOT/'tests/run_adam_hw.py').read_text())
nodes=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('f32','pack_objects')]
namespace={'np':np,'OBJ':9216}
exec(compile(ast.Module(body=nodes,type_ignores=[]),'existing_pack_reference','exec'),namespace)
pack_objects=namespace['pack_objects']
streams={str(i):Stream(directory,spec.key) for i,spec in enumerate(specs)}
if not (directory/'program.xclbin').is_file() or any(not stream.path.is_file() for stream in streams.values()):
    raise RuntimeError('prepare the actual parameter-pack keys before hardware')
session=Session(streams)
rng=np.random.default_rng(19)
for i,spec in enumerate(specs):
    program=session.program(str(i))
    values=spec.cin*spec.cout*spec.kernel**2
    words=((values+CHUNK-1)//CHUNK)*STATE_WORDS
    state=np.full(words,0xA55A,np.uint16)
    weights=((rng.standard_normal(values).astype(np.float32)*.1).view(np.uint32)>>16).astype(np.uint16)
    weights[::41]=0x8000
    weights[::43]=1
    for w,bits in enumerate(weights):
        chunk,lane=divmod(w,CHUNK)
        state[chunk*STATE_WORDS+2*CHUNK+lane]=bits
    # Source envelopes may include allocated P padding, but never G/M/V.
    tail=values%CHUNK
    if tail:
        state[(values//CHUNK)*STATE_WORDS+2*CHUNK+tail:(values//CHUNK)*STATE_WORDS+3*CHUNK]=0
    headers=np.frombuffer(spec.headers(),np.uint8)
    sbo=session.bo(program,state)
    hbo=session.bo(program,headers)
    output=np.zeros(spec.result_bytes+128,np.uint8)
    output[:32*spec.output_bytes]=0xA5
    output[-128:]=0xA5
    obo=session.bo(program,output)
    scratch=np.zeros(spec.scratch_bytes,np.uint8)
    xbo=session.bo(program,scratch)
    base=session.bo(program,np.zeros(128,np.uint8))
    targets={0:[(sbo,spec.source_view.offset)],1:[(hbo,0)],2:[(obo,0)],3:[(xbo,0)],4:[(base,0)]}
    tensor=weights.reshape(spec.cout,spec.cin,spec.kernel**2)
    if spec.projection=='pixels':
        # Independent logical coefficient scatter, not the gather index table.
        padded_channels=(spec.pixel_channels+63)//64*64
        pixel_matrix=np.zeros((spec.cout,padded_channels*spec.pixels,9),np.uint16)
        for channel in range(spec.pixel_channels):
            for pixel in range(spec.pixels):
                pixel_matrix[:,pixel*padded_channels+channel,4]=tensor[:,channel*spec.pixels+pixel,0]
        tensor=pixel_matrix
    if spec.transpose:
        tensor=tensor.transpose(1,0,2)
    n,k,taps=tensor.shape
    npad,kpad=((n+127)//128)*128,((k+63)//64)*64
    references=[]
    for tap in range(0,taps,9):
        padded=np.zeros((npad,kpad,9),np.uint16)
        take=min(9,taps-tap)
        padded[:n,:k,:take]=tensor[:,:,tap:tap+take]
        references.append(pack_objects(padded,npad,kpad))
    # Two replays protect cursor/lock reuse, not a performance measurement.
    for replay in range(2):
        program.put(obo,output)
        session.run(str(i),targets)
        got=program.get(obo,len(output),np.uint8)
        assert np.array_equal(got[-128:],output[-128:]),('output guard',i,replay)
        expected_objects=np.zeros(spec.object_layout().bytes,np.uint8) if spec.objects else None
        for j,tile in enumerate(spec.tiles):
            if isinstance(tile,GatherTile):
                frame=np.zeros(INPUT_WORDS,np.uint16)
                for part in tile.inputs:
                    frame[part.target:part.target+part.values]=state[part.source:part.source+part.values]
                selected=np.zeros(128,np.uint16)
                indices=np.asarray(tile.indices)
                valid=indices!=0xffff
                selected[valid]=frame[160+indices[valid]]
                matrix=np.zeros((128,64,9),np.uint16)
                matrix[:16,:8,0]=selected.reshape(8,16).T
                expected=pack_objects(matrix,128,64)[0,0,0,:144]
                if spec.projection=='pixels':
                    band=tile.records[0]
                    chunk=(band.slot-5)//spec.slot if spec.transpose else (band.slot-1)//2
                    at=((band.n%128)//16*8+band.k_group%8)*16*9+(band.n%16)*9
                    expected=references[0][band.n//128,chunk,4,at:at+144]
                actual=got[j*spec.output_bytes:(j+1)*spec.output_bytes]
                assert np.array_equal(actual,expected),('mapped record',i,replay,j)
                band=tile.records[0]
                at=spec.object_layout().band_offset(band)
                expected_objects[at:at+band.length]=expected
                continue
            for band in tile.records:
                at=((band.n%128)//16*8+band.k_group%8)*16*9+(band.n%16)*9
                expected=references[band.tap//9][band.n//128,band.k_group//8,band.tap%9,at:at+band.length]
                actual=got[j*spec.output_bytes+band.source:j*spec.output_bytes+band.source+band.length]
                assert np.array_equal(actual,expected),('record',i,replay,j,band,actual.tolist(),expected.tolist())
                if expected_objects is not None:
                    offset=spec.object_layout().band_offset(band)
                    expected_objects[offset:offset+band.length]=expected
        if spec.objects:
            assert np.array_equal(got[spec.packed_offset:spec.result_bytes],expected_objects),('object scatter',i,replay)
            assert not got[len(spec.tiles)*spec.output_bytes:32*spec.output_bytes].any(),('inactive core',i,replay)
        assert np.array_equal(program.get(sbo,len(state)),state),('state changed',i,replay)
        assert np.array_equal(program.get(hbo,len(headers),np.uint8),headers),('header changed',i,replay)
        assert not program.get(xbo,INPUT_WORDS*2,np.uint8).any(),('zero template changed',i,replay)
    print('PARAMETER PACK PASS',i,spec.cin,spec.cout,spec.kernel,spec.transpose,
          sha256(got[:spec.result_bytes]).hexdigest(),flush=True)
