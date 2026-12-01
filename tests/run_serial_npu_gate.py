#!/usr/bin/env python3
"""Run one NPU fixture under a serial lock and a killable cgroup.

Run the supervisor outside the worker scope. Do not wrap it with an outer
SIGKILL timeout: it owns cleanup and its own elapsed/compile budgets.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import psutil

LOCK = Path.home() / '.cache/torch-xdna2/gates/npu-serial.lock'
DEVICES = tuple(Path('/dev/accel').glob('accel[0-9]*'))
FAULT = re.compile(r'\btdr\b|IO_PAGE_FAULT|aie2_set_cmd_timeout|ERT_CMD_STATE_TIMEOUT|command state TIMEOUT|hwctx_restart|Resume failed|Init hwctx failed|amdxdna_drm_create_hwctx_ioctl.*failed', re.I)


def journal(*args):
    return subprocess.check_output(['journalctl', '-k', '-b', '0', '--no-pager', *args],
                                   text=True, timeout=8)


def holders():
    result = subprocess.run(['fuser', *map(str, DEVICES)], capture_output=True, text=True, timeout=5)
    if result.returncode not in (0, 1):
        raise RuntimeError(f'fuser failed: {result.stderr}')
    return result.stdout.strip()


def systemctl(*args):
    return subprocess.run(['systemctl', '--user', *args], capture_output=True, text=True, timeout=10)


def drain_scope(unit, proc):
    # Ignore further SIGTERM/INT during cleanup; a second interrupt must not
    # bypass the holder check and release the lock ahead of worker teardown.
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)
    while True:
        try:
            systemctl('kill', '--kill-whom=all', '--signal=SIGKILL', unit)
            systemctl('stop', unit)
            state = systemctl('show', '-p', 'ActiveState', '--value', unit)
            live = holders()
            if state.returncode == 0 and state.stdout.strip() in ('inactive', 'failed') and not live:
                proc.wait(timeout=5)
                print(f'{unit}: stopped; no accelerator holders', flush=True)
                return
            print(f'Waiting for {unit}: {state.stdout.strip()}, holders={live!r}', flush=True)
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            print(f'Retrying scope cleanup under lock: {exc}', flush=True)
        time.sleep(0.25)


def check_journal(out, cursor):
    lines = [line for line in journal('--after-cursor', cursor).splitlines() if 'amdxdna' in line.lower()]
    (out / 'kernel-delta.log').write_text('\n'.join(lines) + '\n')
    if bad := next((line for line in lines if FAULT.search(line)), None):
        raise RuntimeError(f'new device/context error: {bad}')


def watch(proc, out, cursor, args):
    started = last_progress = time.monotonic()
    previous_size = 0
    compiler_s = 0.0
    last_check = started
    while True:
        now = time.monotonic()
        check_journal(out, cursor)
        if proc.poll() is not None:
            elapsed = now - started
            (out / 'supervisor-timing.json').write_text(json.dumps({
                'fixture_elapsed_s': elapsed, 'compiler_active_s': compiler_s,
                'compiler_poll_wait_s': 0.25, 'exit_status': proc.returncode,
            }, indent=2) + '\n')
            print(f'Fixture elapsed {elapsed:.2f}s; compiler active {compiler_s:.2f}s', flush=True)
            return proc.returncode
        compilers = []
        try:
            for child in psutil.Process(proc.pid).children(recursive=True):
                try:
                    cmd = child.cmdline()
                    if any(x.endswith('program_streams.py') for x in cmd):
                        limit = 420 if 'image' in cmd else 60
                        if time.time() - child.create_time() > limit:
                            raise RuntimeError(f'compiler child exceeded {limit}s: {cmd!r}')
                        compilers.append(child.pid)
                except psutil.NoSuchProcess:
                    continue
        except psutil.NoSuchProcess:
            pass
        if compilers:
            compiler_s += now - last_check
            last_progress = now
        last_check = now
        size = (out / 'run.log').stat().st_size
        if size != previous_size:
            last_progress = now
            previous_size = size
        if compiler_s > args.compile_seconds:
            raise RuntimeError(f'aggregate compiler budget {args.compile_seconds}s exhausted')
        if now - started - compiler_s > args.run_seconds:
            raise RuntimeError(f'non-compiler budget {args.run_seconds}s exhausted')
        if now - last_progress > args.idle_seconds:
            raise RuntimeError(f'no fixture output or compiler for {args.idle_seconds}s')
        try:
            proc.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compile-seconds', type=int, required=True)
    parser.add_argument('--run-seconds', type=int, required=True)
    parser.add_argument('--idle-seconds', type=int, default=120)
    parser.add_argument('--memory-max-bytes', type=int, default=16 << 30)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or not DEVICES or os.environ.get('NPU_DISPATCH_TIMEOUT_MS') is not None:
        parser.error('need a command and an accelerator; custom dispatch timeouts are not allowed')
    if min(args.run_seconds, args.idle_seconds, args.memory_max_bytes) <= 0 or args.compile_seconds < 0:
        parser.error('invalid budget')
    args.output.mkdir(parents=True, exist_ok=True)
    unit = f'xdna-gate-{os.getpid()}.scope'

    def cancel(sig, _):
        raise InterruptedError(f'supervisor received signal {sig}')

    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if live := holders():
            raise RuntimeError(f'preflight refused: accelerator already held by {live}')
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, cancel)
        before = journal('--show-cursor')
        cursor = before.rsplit('-- cursor: ', 1)[1].strip()
        (args.output / 'kernel-before.log').write_text(before)
        with (args.output / 'run.log').open('wb') as log:
            run = ['systemd-run', '--user', '--scope', '--quiet', '--unit', unit,
                   '-p', f'MemoryMax={args.memory_max_bytes}', '-p', 'MemorySwapMax=2G', *command]
            proc = subprocess.Popen(run, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                status = watch(proc, args.output, cursor, args)
            finally:
                drain_scope(unit, proc)
                check_journal(args.output, cursor)
        print(f'{unit}: fixture exit {status}', flush=True)
        return status


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
