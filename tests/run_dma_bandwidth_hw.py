"""Run a built DMA case under the shared NPU lock, journal watch and 8 GiB scope."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

LOCK = Path.home() / '.cache/torch-xdna2/gates/npu-serial.lock'
BUDGET = '90s'  # BO setup, warm-up, five dispatches and full copy verification
FAULT = re.compile(r'fault|timeout|timed out|\btdr\b', re.IGNORECASE)


def journal(*args):
    return subprocess.check_output(['journalctl', '-k', '--no-pager', *args],
                                   text=True, timeout=5)


def guarded(art, *, command=None, budget=BUDGET):
    if command is None:
        command = [sys.executable, str(Path(__file__).resolve()), str(art), '--worker']
    # Open the existing lock file without creating or truncating it.
    with LOCK.open('r+') as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.25)
        before = journal('--show-cursor')
        cursor = before.rsplit('-- cursor: ', 1)[1].strip()
        (art / 'journal-before.log').write_text('\n'.join(
            line for line in before.splitlines() if 'amdxdna' in line.lower()) + '\n')
        unit = f'xdna-dma-bandwidth-{os.getpid()}.scope'
        proc = subprocess.Popen(['systemd-run', '--user', '--scope', '-q', '--unit', unit,
                                 '-p', 'MemoryMax=8G', 'timeout', '-k', '3s', budget, *command])

        def check():
            lines = [line for line in journal('--after-cursor', cursor).splitlines()
                     if 'amdxdna' in line.lower()]
            (art / 'journal-after.log').write_text('\n'.join(lines) + '\n')
            bad = [line for line in lines if FAULT.search(line)]
            if bad:
                raise RuntimeError('New amdxdna fault; stop, do not retry:\n' + '\n'.join(bad))

        try:
            while proc.poll() is None:
                check()
                try:
                    proc.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    pass
            check()
            if proc.returncode:
                raise RuntimeError(f'hardware scope exited {proc.returncode}; stopping')
        finally:
            if proc.poll() is None:
                subprocess.run(['systemctl', '--user', 'stop', unit], timeout=8, check=False)
                proc.wait(timeout=5)


def run(art):
    import numpy as np
    import pyxrt

    config = json.loads((art / 'config.json').read_text())
    size = config['mib'] * 1024**2
    mode = config.get('mode', 'copy')
    run_bytes = config.get('run_bytes') or size
    stride = config.get('stride_bytes') or size
    span = size // run_bytes * stride
    dev = pyxrt.device(0)
    image = pyxrt.xclbin(str(art / 'program.xclbin'))
    dev.register_xclbin(image)
    ctx = pyxrt.hw_context(dev, image.get_uuid())
    kernel = pyxrt.kernel(ctx, 'MLIR_AIE')
    todev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    fromdev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def bo(group, data, flag=pyxrt.bo.host_only):
        result = pyxrt.bo(dev, max(4096, len(data)), flag, kernel.group_id(group))
        result.write(data, 0)
        result.sync(todev)
        return result

    ingress, egress = mode != 'write', mode != 'read'
    src = pyxrt.bo(dev, span if ingress else 4096, pyxrt.bo.host_only, kernel.group_id(3))
    dst = pyxrt.bo(dev, span if egress else 4096, pyxrt.bo.host_only, kernel.group_id(4))
    unused = bo(5, bytes(4096))
    rows = size // run_bytes
    if ingress:
        expected = np.frombuffer(np.random.default_rng(123).bytes(size), np.uint32).reshape(rows, -1)
        src_view = np.frombuffer(src.map(), np.uint32).reshape(rows, stride//4)
        src_view[:, :run_bytes//4] = expected
        src.sync(todev)
    else:
        expected = config['fill_word']
    sentinel = 0xA5A5A5A5
    if egress:
        dst_view = np.frombuffer(dst.map(), np.uint32).reshape(rows, stride//4)
        dst_view.fill(sentinel)
    code = (art / 'program.bin').read_bytes()
    instr = bo(1, code, pyxrt.bo.cacheable)
    times = []
    for i in range(6):
        if egress:
            if i:
                dst_view[:, :run_bytes//4] = sentinel
            dst.sync(todev)
        start = time.perf_counter_ns()
        state = kernel(3, instr, len(code)//4, src, dst, unused).wait(20000)
        elapsed = time.perf_counter_ns() - start
        if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f'dispatch returned {state}; stopping')
        if egress:
            dst.sync(fromdev)
            # Bound comparison temporaries even for the 2 GiB strided BO.
            for row in range(0, rows, 8192):
                band = dst_view[row:row+8192]
                want = expected if mode == 'write' else expected[row:row+8192]
                payload = band[:, :run_bytes//4]
                if not np.all(payload == want):
                    r, w = np.argwhere(payload != want)[0]
                    word = want if mode == 'write' else want[r, w]
                    raise ValueError(f'{mode} verification failed on dispatch {i}, row {row+r}, word {w}: '
                                     f'{payload[r,w]:#010x} != {word:#010x}')
                if not np.all(band[:, run_bytes//4:] == sentinel):
                    raise ValueError(f'{mode} overwrote a stride gap on dispatch {i}, row band {row}')
        if i:
            times.append(elapsed)
    median = statistics.median(times)
    print(json.dumps(dict(config, median_us=median/1000, gbps=size/median,
                          samples_ns=times, verified_bytes=size*6 if egress else 0)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifact', type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    (run if args.worker else guarded)(args.artifact.resolve())
