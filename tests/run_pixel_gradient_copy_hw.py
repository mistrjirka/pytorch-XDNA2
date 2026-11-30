"""Original dense-gradient order through the existing raw-FP32 DMA mover."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'xdna_train/_designs')]
from dw_flat_output import FlatOutput
from raw_flat_copy import RawFlatCopy
from program_catalogue import OptimizerRequest,ProgramRequest
from generic_streams import Session,Stream
from xdna_tools.design_sources import program_source_identity
from xdna_tools.toolchain import managed_python

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,required=True)
parser.add_argument('--prepare-only',action='store_true')
parser.add_argument('--case',choices=('partial3','partial65','chunk_crossing'),action='append')
args=parser.parse_args()
cases={'partial3':(3,6,4),'partial65':(65,4,17),'chunk_crossing':(64,32,9)}
cases={name:shape for name,shape in cases.items() if not args.case or name in args.case}
request=ProgramRequest((OptimizerRequest(),))
directory=args.root/program_source_identity(ROOT/'xdna_train/_designs')/request.identity
specs={}
for name,(channels,pixels,cout) in cases.items():
    physical=((channels+63)//64)*64*pixels
    specs[name]=[RawFlatCopy(channels*pixels,cout,1,ci,co,pixel_channels=channels,pixels=pixels)
                 for ci in range((physical+127)//128) for co in range((cout+127)//128)]
if args.prepare_only:
    iron=managed_python()
    if iron is None:raise RuntimeError('managed IRON is not installed')
    command=[sys.executable,str(ROOT/'xdna_tools/_run_iron.py'),'--python',str(iron),
             str(ROOT/'xdna_train/_designs/program_streams.py'),'--out',str(args.root),
             '--request',json.dumps(request.to_dict()),'adam']
    def build(spec):
        flags=[item for name,value in vars(spec).items() for item in ('--raw-'+name.replace('_','-'),str(value))]
        try:
            result=subprocess.run(command+flags,check=True,capture_output=True,text=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f'{spec.key}: {error.stderr}') from error
        published=json.loads(result.stdout.strip().splitlines()[-1])
        assert published['key']==spec.key and Path(published['directory'])==directory,published
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(build,[spec for group in specs.values() for spec in group]))
    print('PIXEL GRADIENT COPY PREPARED',sum(map(len,specs.values())),flush=True)
    raise SystemExit(0)

streams={spec.key:Stream(directory,spec.key) for group in specs.values() for spec in group}
if not (directory/'program.xclbin').is_file() or any(not stream.path.is_file() for stream in streams.values()):
    raise RuntimeError('prepare the actual pixel-gradient keys before hardware')
session=Session(streams)
raw=np.arange(6*4*6144,dtype=np.uint32)^np.uint32(0x7F800001)
def pass_tag(ci,co):return np.uint32(ci*0x01000000)^np.uint32(co*0x10000000)
for name,(channels,pixels,cout) in cases.items():
    group=specs[name]
    program=session.program(group[0].key)
    output=FlatOutput(channels*pixels,cout,1,pixel_channels=channels,pixels=pixels)
    state_words=output.state_words(1024,2560)
    initial=np.full(state_words+32,0xDEADBEEF,np.uint32)
    expected=initial.copy()
    padded=(channels+63)//64*64
    # Independent original-coordinate oracle. No drain or gather table is read.
    for co in range(cout):
        row,cob=co%128//32,co%32//8
        for channel in range(channels):
            for pixel in range(pixels):
                physical=pixel*padded+channel
                column=physical%128//64*3+1
                ci=physical%64
                source=column*4*6144+row*6144+2048+(ci//8)*256+cob*64+(ci%8)*8+co%8
                logical=co*channels*pixels+channel*pixels+pixel
                chunk,lane=divmod(logical,1024)
                expected[chunk*2560+lane]=raw[source]^pass_tag(physical//128,co//128)
    state=session.bo(program,initial)
    source=session.bo(program,raw)
    unused=session.bo(program,np.zeros(16,np.uint32))
    marker=session.bo(program,np.zeros(128,np.uint8))
    targets={0:[(state,0)],1:[(unused,0)],2:[(source,0)],3:[(unused,0)],4:[(marker,0)]}
    for replay in range(2):
        program.put(state,initial)
        for spec in group:
            payload=raw^pass_tag(spec.ci_pass,spec.co_pass)
            program.put(source,payload)
            session.run(spec.key,targets)
            assert np.array_equal(program.get(source,len(raw),np.uint32),payload),(name,replay,'raw source changed')
        actual=program.get(state,len(initial),np.uint32)
        assert np.array_equal(actual,expected),(name,replay,'G/original column order/P/M/V/guards')
    print(name,'PIXEL GRADIENT DMA BIT-EXACT',flush=True)
print('ALL OK',flush=True)
