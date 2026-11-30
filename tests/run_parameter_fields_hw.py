"""Exact FP32 parameter fields preserve surrounding consumer-object bytes."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'xdna_train/_designs')]
from flat_weight_pack import CHUNK, STATE_WORDS
from parameter_pack import ParameterField
from generic_streams import Session, Stream

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--directory', type=Path, required=True)
args = parser.parse_args()
specs = [ParameterField(64, 64, 2, 0, count=1), ParameterField(128, 128, 2, 1024, count=1)]
streams = {str(i): Stream(args.directory, spec.key) for i, spec in enumerate(specs)}
if any(not stream.path.is_file() for stream in streams.values()):
    raise RuntimeError('prepare the actual field keys before hardware')
session = Session(streams)
for i, spec in enumerate(specs):
    program = session.program(str(i))
    state = np.full(STATE_WORDS, 0xA55A, np.uint16)
    values = (np.arange(spec.values, dtype=np.uint32) * 251).astype(np.uint16)
    values[:8] = [0, 0x8000, 0x7F80, 0xFF80, 0x7FC1, 0xFF81, 1, 0x007F]
    state[2 * CHUNK:2 * CHUNK + spec.values] = values
    headers = np.frombuffer(spec.headers(), np.uint8)
    original = np.full(spec.result_bytes + 128, 0xA5, np.uint8)
    expected = original.copy()
    field = (values.astype(np.uint32) << 16).view(np.uint8)
    for target in range(spec.targets):
        start = spec.packed_offset + target * spec.blocks * 9216 + spec.offset
        expected[start:start + len(field)] = field
    sbo = session.bo(program, state)
    hbo = session.bo(program, headers)
    obo = session.bo(program, original)
    scratch = session.bo(program, np.zeros(spec.scratch_bytes, np.uint8))
    marker = session.bo(program, np.zeros(128, np.uint8))
    targets = {0: [(sbo, spec.source_view.offset)], 1: [(hbo, 0)],
               2: [(obo, 0)], 3: [(scratch, 0)], 4: [(marker, 0)]}
    for replay in range(2):
        program.put(obo, original)
        session.run(str(i), targets)
        got = program.get(obo, len(original), np.uint8)
        np.testing.assert_array_equal(got[spec.packed_offset:], expected[spec.packed_offset:])
        np.testing.assert_array_equal(program.get(sbo, state.size, np.uint16), state)
        np.testing.assert_array_equal(program.get(hbo, headers.size, np.uint8), headers)
    print(f'FIELD C{spec.width} offset{spec.offset}: exact values, two targets, guards and replays OK', flush=True)
print('PARAMETER FIELD HARDWARE OK', flush=True)
