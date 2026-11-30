#!/usr/bin/env python3
"""Isolated NPU2 controls for a repeated V/I shim S2MM BD chain.

System Python runs each dispatch in a separate pyxrt process. A pinned IRON
subprocess builds the memtile-only cases, without importing the backend.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PREFERRED_IRON = Path.home()/'.cache/torch-xdna2/toolchains/9a51d1dd76956aa7/env/bin/python'
CASES = {
    'single-bd-1': (1, 1),
    'chain-1': (2, 1),
    'chain-2': (2, 2),
    'chain-64': (2, 64),
    'sheet-2': (2, 2),
}
WIDTH = 64
VALUE = (16, 128, 8448)  # payload/pixel, pixel stride, row pitch, in bytes
INDEX = (64, 512, 33792)
SENTINEL = 0xa5


def geometry(case):
    bds, rows = CASES[case]
    outputs = (VALUE, INDEX)[:bds]
    height = 32 if case == 'sheet-2' else 1
    sheet_bytes = height*WIDTH*sum(n for n, _, _ in outputs)
    return outputs, rows, height, sheet_bytes


def sheet_stride(height, pitch):
    return (height+2)*pitch if height>1 else pitch


def generate(case):
    import numpy as np
    from aie.extras.context import mlir_mod_ctx
    from aie.dialects.aie import AIEDevice, DMAChannelDir as D, WireBundle, buffer, device, flow, lock, tile
    from aie.dialects.aiex import runtime_sequence
    # Reuse the proven launch path from build_dma_program_hw.py. Import the
    # transport modules directly, not the xdna_train package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
    from dma_program import DmaFrame, DmaLocks, ProgramDma

    def array(n):
        return np.ndarray[(n,), np.dtype[np.int8]]

    specs, rows, height, sheet_bytes = geometry(case)
    total = rows*sheet_bytes
    assert total <= 512*1024 and total % 4 == 0
    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2)
        def loopback():
            shim, mem = tile(0, 0), tile(0, 1)
            slot = buffer(mem, array(total), name='loopback_payload', address=0)
            free = lock(mem, lock_id=0, init=1)
            ready = lock(mem, lock_id=1, init=0)
            flow(shim, WireBundle.DMA, 0, mem, WireBundle.DMA, 4)
            flow(mem, WireBundle.DMA, 1, shim, WireBundle.DMA, 0)

            @runtime_sequence(array(total), *(array(rows*sheet_stride(height,pitch)) for _, _, pitch in specs))
            def probe(payload, *outputs):
                # No repeated producer BDs and no cycling credit. Fill writes
                # exactly `total` bytes and transfers the sole credit from
                # free to ready; relay returns it after sending the payload.
                dma = ProgramDma()
                fill = dma.configure(mem, D.S2MM, 4, [DmaFrame(slot,total,locks=DmaLocks(free,ready))])
                relay = dma.configure(mem, D.MM2S, 1, [DmaFrame(slot,total,locks=DmaLocks(ready,free))])
                source = dma.configure(shim, D.MM2S, 0, [DmaFrame(payload,total)])
                # The pinned queue lowering can truncate odd memtile channel
                # BD IDs (24+). ProgramDma.start writes the six-bit memtile
                # queue ID directly; shim starts still use dma_start_task.
                frames = [DmaFrame(bo,height*WIDTH*n,dimensions=(
                              (rows,sheet_stride(height,pitch)),(height,pitch if height>1 else 0),
                              (WIDTH,pixel),(n,1)))
                          for bo, (n,pixel,pitch) in zip(outputs,specs)]
                assert rows*sum(f.length for f in frames) == total
                sink = dma.configure(shim, D.S2MM, 0, frames, repeat_count=rows-1, issue_token=True)
                tasks = (fill,relay,sink,source)
                dma.start(*tasks)
                dma.retire_drained(tasks,[sink])

        return str(ctx.module)


def build(path):
    from aie.utils.compile.utils import compile_mlir_module

    for case in CASES:
        out = path.resolve()/case
        work = out/'compile'
        work.mkdir(parents=True, exist_ok=True)
        text = generate(case)
        (out/'probe.mlir').write_text(text)
        compile_mlir_module(text, xclbin_path=out/'program.xclbin', insts_path=out/'program.bin', work_dir=work)
        if not all((out/name).stat().st_size for name in ('program.xclbin','program.bin')):
            raise RuntimeError(f'{case}: missing image or instructions')


def dispatch(path, case):
    import numpy as np
    import pyxrt

    path = path/case
    specs, rows, height, sheet_bytes = geometry(case)
    print(f'{case}: send={rows*sheet_bytes}B; sheet={height}x{WIDTH}; memtile fill/relay=1/1; '
          f'sink={len(specs)} BD(s) x {rows}; shim fence=S2MM 0 only',flush=True)
    dev = pyxrt.device(0)
    image = pyxrt.xclbin(str(path/'program.xclbin'))
    dev.register_xclbin(image)
    context = pyxrt.hw_context(dev,image.get_uuid())
    kernel = pyxrt.kernel(context,'MLIR_AIE')

    def upload(group, data, instruction=False):
        flags = pyxrt.bo.cacheable if instruction else pyxrt.bo.host_only
        bo = pyxrt.bo(dev,max(4096,data.nbytes),flags,kernel.group_id(group))
        bo.write(data.tobytes(),0)
        bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        return bo

    logical = np.arange(rows*sheet_bytes,dtype=np.uint32).reshape(rows,sheet_bytes)
    payload = ((logical*11 + (logical>>8)*7 + (logical>>16)*19) & 255).astype(np.uint8)
    expected = [np.full(rows*sheet_stride(height,spec[2]),SENTINEL,np.uint8) for spec in specs]
    outputs = [upload(4+i,data) for i,data in enumerate(expected)]
    words = np.fromfile(path/'program.bin',np.uint32)
    instructions, source = upload(1,words,True), upload(3,payload)
    state = kernel(3,instructions,len(words),source,*outputs).wait(6000)
    if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
        raise RuntimeError(f'dispatch: {state}')
    prefix = 0
    for name, bo, want, (n,pixel,pitch) in zip(('value','index'),outputs,expected,specs):
        bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        actual = np.frombuffer(bo.read(want.nbytes,0),np.uint8)
        for sheet in range(rows):
            for row in range(height):
                for x in range(WIDTH):
                    dst = sheet*sheet_stride(height,pitch)+row*pitch+x*pixel
                    src = prefix+(row*WIDTH+x)*n
                    want[dst:dst+n] = payload[sheet,src:src+n]
        bad = np.flatnonzero(actual!=want)
        if len(bad):
            at = int(bad[0])
            raise AssertionError(f'{name}: {len(bad)} mismatches; first byte {at}: {actual[at]} != {want[at]}')
        prefix += height*WIDTH*n
    print(f'PASS {case}: all payload bytes and stride gaps exact',flush=True)


def run_all(path):
    failed = []
    for case in CASES:
        try:
            subprocess.run([sys.executable,Path(__file__).resolve(),'--run-only',path,'--case',case],
                           check=True,timeout=12)
        except subprocess.CalledProcessError:
            failed.append(case)  # child prints the failure with the case name
        except subprocess.TimeoutExpired:
            failed.append(case)
            print(f'FAIL {case}: case process exceeded 12 seconds',file=sys.stderr,flush=True)
    print('FAIL: '+', '.join(failed) if failed else 'PASS: all controls',flush=True)
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iron-python',type=Path,default=PREFERRED_IRON)
    parser.add_argument('--case',choices=CASES,help='select one case for --emit or --run-only')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--emit',action='store_true',help='emit MLIR without building')
    mode.add_argument('--build-only',type=Path,help='build into this directory without dispatching')
    mode.add_argument('--run-only',type=Path,help='dispatch previously built artifacts')
    options = parser.parse_args()
    try:
        if options.emit:
            print(generate(options.case or 'chain-64'))
        elif options.build_only:
            build(options.build_only)
        elif options.run_only:
            if options.case:
                dispatch(options.run_only, options.case)
            else:
                return run_all(options.run_only)
        else:
            path = Path(tempfile.mkdtemp(prefix='xdna-two-bd-'))
            print(f'probe directory: {path}',flush=True)
            env = dict(os.environ,PATH=f'{options.iron_python.parent}:{os.environ.get("PATH", "")}')
            subprocess.run([options.iron_python,Path(__file__).resolve(),'--build-only',path],
                           cwd=path,env=env,check=True,timeout=60)
            return run_all(path)
    except Exception as error:
        print(f'FAIL {options.case or "probe"}: {error}',file=sys.stderr,flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
