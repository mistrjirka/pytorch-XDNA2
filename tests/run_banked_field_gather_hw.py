"""Check native-to-flat banked field gathers, including untouched state words."""
import json
from pathlib import Path
import sys

import numpy as np
import pyxrt

from generic_streams import Program, Stream, join
from bf16_gradient import VALUES
from field_gradient import FieldGradient
from flat_weight_pack import CHUNK, STATE_WORDS


def run(root):
    records=[json.loads(line) for line in (root/'build.log').read_text().splitlines()]
    device=pyxrt.device(0)
    for cin in sorted({r['cin'] for r in records}):
        group=[r for r in records if r['cin']==cin]
        first=group[0]
        program=Program(pyxrt,device,Path(first['directory']))
        spec=FieldGradient(**first['options'])
        logical=np.random.default_rng(42).integers(0,65536,spec.values,dtype=np.uint16)
        physical=np.full(spec.source_bytes//2,0x8888,np.uint16)
        physical[np.fromiter(map(spec.source_word,range(spec.values)),np.int64,spec.values)]=logical
        controls=np.frombuffer(spec.headers(),np.uint8)
        guard=np.full(physical.size,0xa5a5,np.uint16)
        expected=guard.copy()
        i=np.arange(spec.count*VALUES)+spec.first*VALUES
        expected[(i//CHUNK)*STATE_WORDS+(2+spec.destination_field)*CHUNK+i%CHUNK]=logical[i]
        src,header,dst=(program.bo(v.nbytes) for v in (physical,controls,guard))
        stage,scratch=program.bo(spec.staging_bytes),program.bo(spec.scratch_bytes)
        for b,v in ((src,physical),(header,controls),(dst,guard)):
            program.put(b,v)
        streams=[]
        for record in group:
            phase=FieldGradient(**record['options'])
            ports={0:[(src,phase.source_view.offset)],1:[(header,0)],
                   2:[(stage,0),(dst,phase.target_view.offset)],3:[(scratch,0)]}
            streams.append(program.words(Stream(Path(record['directory']),record['key']),ports,src))
        bound=join(streams)
        program.dispatch(bound,src)
        actual=program.get(dst,expected.size)
        np.savez(root/f'cin{cin}.npz',source=physical,actual=actual,expected=expected,
                 instruction_words=len(bound),phase_words=[len(words) for words in streams])
        np.testing.assert_array_equal(actual,expected)
        print(cin, len(bound), [len(words) for words in streams], 'words; exact with guards',flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
