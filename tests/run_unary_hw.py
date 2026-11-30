"""Numerical and padding checks for selected unary arithmetic. No timing output."""
import json
from pathlib import Path
import sys
import numpy as np
import pyxrt

artifact, references = map(Path, sys.argv[1:3])
data = np.load(references / 'references.npz')
cases = json.loads((references / 'cases.json').read_text())
mask = json.loads((artifact / 'operations.json').read_text())['mask']
cases = [case for case in cases if mask & (1 << case['mode'])]
device = pyxrt.device(0)
image = pyxrt.xclbin(str(artifact / 'program.xclbin'))
device.register_xclbin(image)
context = pyxrt.hw_context(device, image.get_uuid())
kernel = pyxrt.kernel(context, 'MLIR_AIE')

def allocate(bytes, instruction=False):
    return pyxrt.bo(device, max(4096, bytes), pyxrt.bo.cacheable if instruction else pyxrt.bo.host_only,
                    kernel.group_id(1 if instruction else 3))

def put(buffer, array):
    buffer.write(array.tobytes(), 0)
    buffer.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

words = np.fromfile(artifact / 'program.bin', dtype=np.uint32)
instruction = allocate(words.nbytes, True)
put(instruction, words)
object_values = 2080 if mask & 64 else 1056
x, obj, output, dummy = allocate(2048), allocate(object_values*2), allocate(2048), allocate(4096)
failures = []

def ordered(bits):
    raw = bits.astype(np.int32)
    return np.where(raw & 0x8000, 0x8000 - (raw & 0x7fff), 0x8000 + raw)

for case in cases:
    prefix = case['prefix']
    inputs, saved, expected = (data[prefix + '_' + name] for name in ('input','saved','expected'))
    mismatches = 0
    maximum = 0
    examples = []
    for first in range(0, len(inputs), 1024):
        block = np.zeros(object_values, np.uint16)
        header = block[:32].view(np.uint32)
        header[:5] = [case['mode'], case['rows'], case['channels'], case['lower_bits'], case['upper_bits']]
        header[5] = case.get('inclusive', 0)
        header[6] = case.get('present', 3)
        block[32:1056] = saved[first:first+1024]
        if case['mode'] == 6:
            block[1056:2080] = data[prefix+'_buffer'][first:first+1024]
        put(x, inputs[first:first+1024])
        put(obj, block)
        put(output, np.full(1024, 0x7fc1, np.uint16))
        run = kernel(3, instruction, len(words), x, obj, output, dummy, dummy)
        state = run.wait(10000)
        if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError('Stop hardware verification after unexpected run state: ' + str(state))
        output.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        got = np.frombuffer(output.read(2048,0), np.uint16).copy()
        want = expected[first:first+1024]
        want_nan = ((want & 0x7f80) == 0x7f80) & ((want & 0x7f) != 0)
        got_nan = ((got & 0x7f80) == 0x7f80) & ((got & 0x7f) != 0)
        want_inf = (want & 0x7fff) == 0x7f80
        got_inf = (got & 0x7fff) == 0x7f80
        distance = np.abs(ordered(got)-ordered(want))
        bad = (want_nan != got_nan) | ((~want_nan) & ((want_inf != got_inf) | (distance > 1)))
        if case['mode'] == 6:
            bad |= ((want & 0x7fff) == 0) & (got != want)
            x.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
            obj.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
            assert bytes(x.read(2048,0)) == inputs[first:first+1024].tobytes(), 'gradient input changed'
            assert bytes(obj.read(object_values*2,0)) == block.tobytes(), 'saved input or buffer changed'
        if case['mode'] == 0:
            zero_input = (inputs[first:first+1024] & 0x7fff) == 0
            bad |= zero_input & (got != want)
        if case['rows'] != 16 or case['channels'] != 64:
            valid = (np.arange(16)[:,None] < case['rows']) & (np.arange(64)[None,:] < case['channels'])
            bad |= (~valid.reshape(-1)) & (got != 0)
        mismatches += int(bad.sum())
        finite = ~(want_nan | got_nan | want_inf | got_inf)
        if finite.any(): maximum = max(maximum,int(distance[finite].max()))
        for index in np.flatnonzero(bad)[:max(0,5-len(examples))]:
            examples.append({'index':int(first+index),'got':int(got[index]),'expected':int(want[index])})
    record = {'case':case['name'],'values':len(inputs),'mismatches':mismatches,'max_finite_ulp':maximum,'examples':examples}
    print(json.dumps(record),flush=True)
    if mismatches: failures.append(record)
(artifact / 'numerics.json').write_text(json.dumps({'failures':failures,'cases':len(cases)},indent=2))
assert not failures, 'Unary numerical/padding failures retained in numerics.json'
print('UNARY NUMERICS AND PADDING OK',flush=True)
