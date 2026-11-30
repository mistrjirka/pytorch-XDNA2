"""Pack device P into guarded bias objects through real consumer BO regions."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'xdna_train/_designs')]
from flat_weight_pack import CHUNK, STATE_WORDS, INPUT_WORDS
from parameter_pack import ParameterBias, OBJECT_BYTES
from program_catalogue import ProgramRequest
from xdna_tools.design_sources import program_source_identity
from xdna_tools.toolchain import managed_python
from generic_streams import Session, Stream

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--prepare-only', action='store_true')
args = parser.parse_args()
specs = [ParameterBias(4, count=1),
         ParameterBias(129, bias_targets=4, bias_objects=4, bias_slot=2, first=16, count=1)]
request = ProgramRequest.from_dict(dict(schema=1, target='npu2', profile='broadcast_split_one_hot_v1',
                                      engines=[dict(engine='state'), dict(engine='parameter_pack')]))
directory = args.root / program_source_identity(ROOT / 'xdna_train/_designs') / request.identity
if args.prepare_only:
    iron = managed_python()
    if iron is None:
        raise RuntimeError('managed compiler unavailable')
    command = [sys.executable, str(ROOT / 'xdna_tools/_run_iron.py'), '--python', str(iron),
               str(ROOT / 'xdna_train/_designs/program_streams.py'), '--out', str(args.root),
               '--request', json.dumps(request.to_dict()), 'parameter_pack']
    def prepare(spec):
        flags = [item for name, value in vars(spec).items() if name in
                 ('bias_values', 'bias_targets', 'bias_objects', 'bias_slot', 'first', 'count')
                 for item in ('--' + name.replace('_', '-'), str(value))]
        result = subprocess.run(command + flags, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout[-4000:] + result.stderr[-4000:])
        record = json.loads(result.stdout.strip().splitlines()[-1])
        assert record['key'] == spec.key and Path(record['directory']) == directory, record
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(prepare, specs))
    print('BIAS STREAMS PREPARED', directory, flush=True)
    raise SystemExit(0)

tree = ast.parse((ROOT / 'tests/run_adam_hw.py').read_text())
functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('f32', 'pack_objects')]
namespace = {'np': np, 'OBJ': OBJECT_BYTES}
exec(compile(ast.Module(body=functions, type_ignores=[]), 'existing_pack_reference', 'exec'), namespace)
pack_objects = namespace['pack_objects']
streams = {str(i): Stream(directory, spec.key) for i, spec in enumerate(specs)}
if any(not stream.path.is_file() for stream in streams.values()):
    raise RuntimeError('prepare the actual bias keys before hardware')
session = Session(streams)
for i, spec in enumerate(specs):
    program = session.program(str(i))
    headers = np.frombuffer(spec.pack.headers(), np.uint8)
    state = np.full(((spec.bias_values + CHUNK - 1) // CHUNK) * STATE_WORDS, 0xA55A, np.uint16)
    prefix = session.bo(program, np.zeros(spec.pack.result_bytes, np.uint8))
    hbo = session.bo(program, headers)
    scratch = session.bo(program, np.zeros(spec.pack.scratch_bytes, np.uint8))
    marker = session.bo(program, np.zeros(128, np.uint8))
    original = np.full(64 + spec.bias_objects * OBJECT_BYTES + 128, 0xA5, np.uint8)
    destinations = [session.bo(program, original) for _ in range(spec.bias_targets)]
    sbo = session.bo(program, state)
    for replay in range(2):
        values = np.full(spec.bias_values, 0x3F00 + replay * 16, np.uint16)
        if spec.bias_values > 4:
            values[-1] = 0x8000 if replay == 0 else 1
        for ordinal, value in enumerate(values):
            chunk, lane = divmod(ordinal, CHUNK)
            state[chunk * STATE_WORDS + 2 * CHUNK + lane] = value
        tail = spec.bias_values % CHUNK
        if tail:
            state[(spec.bias_values // CHUNK) * STATE_WORDS + 2 * CHUNK + tail:
                  (spec.bias_values // CHUNK) * STATE_WORDS + 3 * CHUNK] = 0
        program.put(sbo, state)
        padded = np.zeros(((spec.bias_values + 127) // 128 * 128, 64, 9), np.uint16)
        padded[:spec.bias_values, 0, 4] = values
        reference = pack_objects(padded, padded.shape[0], 64)[spec.first // 16, 0, 4]
        expected = original.copy()
        expected[64:-128] = 0
        begin = 64 + spec.bias_slot * OBJECT_BYTES
        expected[begin:begin + OBJECT_BYTES] = reference
        for destination in destinations:
            program.put(destination, original)
        targets = {0: [(sbo, spec.source_view.offset)], 1: [(hbo, 0)],
                   2: [(prefix, 0), *[(destination, 64) for destination in destinations]],
                   3: [(scratch, 0)], 4: [(marker, 0)]}
        session.run(str(i), targets)
        for destination in destinations:
            np.testing.assert_array_equal(program.get(destination, original.size, np.uint8), expected)
        np.testing.assert_array_equal(program.get(sbo, state.size, np.uint16), state)
        np.testing.assert_array_equal(program.get(hbo, headers.size, np.uint8), headers)
        assert not program.get(scratch, INPUT_WORDS * 2, np.uint8).any(), 'zero template changed'
    print(spec.key, 'exact objects, guards, immutable inputs and two changed-value replays OK', flush=True)
print('PARAMETER BIAS HARDWARE OK', flush=True)
