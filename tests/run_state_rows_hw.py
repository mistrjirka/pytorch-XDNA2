"""Bounded exact field-to-row copies, with no host pass between their phases."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'xdna_train/_designs')]
from generic_streams import Session, Stream, join
from state_rows import StateRows
from test_state_rows import expected_rows, state_bits, tag


def cases():
    flat=StateRows(2,65,2,3,57,1,count=16,first=3)
    native=StateRows(128,128,3,3,3217,2,1,count=16)
    first=((native.wp+1+31*(native.row_height+2)*native.wp)*native.row_stride)//256
    return {'flat':flat,'native':replace(native,first=first)}


def phases(spec):
    return (replace(spec,row_phase='init'),
            *(replace(spec,row_phase='gather',row_window=i) for i in range(len(spec.gathers))),
            spec)


parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--directory',type=Path)
parser.add_argument('--describe',action='store_true')
args=parser.parse_args()
if args.describe:
    print(json.dumps([{'key':phase.key,'options':asdict(phase)} for spec in cases().values() for phase in phases(spec)]))
    raise SystemExit(0)
if args.directory is None:parser.error('--directory is required for hardware')
streams={phase.key:Stream(args.directory,phase.key) for spec in cases().values() for phase in phases(spec)}
if any(not stream.path.is_file() for stream in streams.values()):
    raise RuntimeError('prepare the actual state-row keys before hardware')
session=Session(streams)
for name,spec in cases().items():
    program=session.program(spec.key)
    sbo=session.bo(program,np.zeros(spec.state_bytes,np.uint8))
    headers=np.frombuffer(spec.headers(),np.uint8)
    hbo=session.bo(program,headers)
    original=np.full(spec.total_words+64,0xa55a,np.uint16)
    rows=session.bo(program,original)
    initial_staging=np.full(spec.staging_bytes+128,0xa5,np.uint8)
    staging=session.bo(program,initial_staging)
    scratch=session.bo(program,np.zeros(spec.scratch_bytes,np.uint8))
    marker=session.bo(program,np.zeros(128,np.uint8))
    words=[]
    for phase in phases(spec):
        targets={0:[(sbo,phase.source_view.offset)],1:[(hbo,0)],
                 2:[(staging,0),(rows,spec.target_view.offset)],3:[(scratch,0)],4:[(marker,0)]}
        words.append(session.words(phase.key,targets))
    joined=join(words)
    if joined.nbytes>2<<20:raise RuntimeError('state-row fixture exceeds the normal instruction bound')
    for replay in range(2):
        encode=lambda logical:tag(logical)^(0xa951 if replay else 0)
        source=np.asarray(state_bits(spec,encode),dtype=np.uint16)
        expected=original.copy();start=spec.target_view.offset//2;words_count=spec.target_view.bytes//2
        expected[start:start+words_count]=np.asarray(expected_rows(spec,encode),dtype=np.uint16)[start:start+words_count]
        program.put(sbo,source);program.put(rows,original);program.put(staging,initial_staging)
        program.dispatch(joined,sbo)
        np.testing.assert_array_equal(program.get(rows,len(expected),np.uint16),expected)
        np.testing.assert_array_equal(program.get(sbo,len(source),np.uint16),source)
        np.testing.assert_array_equal(program.get(hbo,len(headers),np.uint8),headers)
        got=program.get(staging,len(initial_staging),np.uint8)
        np.testing.assert_array_equal(got[spec.staging_bytes:],initial_staging[spec.staging_bytes:])
        np.testing.assert_array_equal(got[spec.count*spec.output_bytes:spec.staging_bytes],0)
    print(name,'two changed-value replays, exact field bits/row zeros, immutable source/controls and guards',flush=True)
print('STATE ROW HARDWARE OK',flush=True)
