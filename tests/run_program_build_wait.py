"""A pipe-held compiler proves native jobs join the public build-wait barrier."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile

from xdna_train import device
from xdna_train._designs.engine_catalogue import WINDOW_STREAM_FIELDS
from test_program_compiler import ProgramCompilerTest, SOURCE

C = device._C
ProgramCompilerTest.setUpClass()
try:
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        blocker = root / "block.py"
        blocker.write_text("""import os,sys
os.write(int(sys.argv[1]), b'R')
assert os.read(int(sys.argv[2]), 1) == b'G'
os.execv(sys.executable, [sys.executable, *sys.argv[3:]])
""")
        ready, signal = os.pipe()
        release, go = os.pipe()
        try:
            os.set_inheritable(signal, True)
            os.set_inheritable(release, True)
            command = [sys.executable, str(blocker), str(signal), str(release), str(ProgramCompilerTest.script), "prepare"]
            C.configure_program_compiler(str(root), SOURCE, command)
            fields = dict.fromkeys(WINDOW_STREAM_FIELDS, 0)
            streams = [{"family": "conv3x3w", "key": "window_a", "arguments": "--key window_a", "selectors": fields},
                       {"family": "adam", "key": "adam:state", "arguments": "--key state", "selectors": {}}]
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(C.compile_program_streams, streams)
                second = pool.submit(C.compile_program_streams, streams)
                try:
                    assert os.read(ready, 1) == b'R'
                    assert C.iron_builds_pending() == 1, "deduplicated native job missing from shared pending count"
                    assert C.iron_wait_builds(0.01) == 1
                    assert device.wait_for_builds(0.0) is False
                finally:
                    # All bounded follow-up compositions can pass the same gate.
                    os.write(go, b'G' * 16)
                a, b = first.result(timeout=45), second.result(timeout=45)
                assert a["status"] == b["status"] == "ready"
                assert len(a["boundaries"]) == len(b["boundaries"]) == 2
                assert C.iron_wait_builds(45) == 0 and C.iron_builds_pending() == 0
                assert device.wait_for_builds(0.0) is True
            jobs = [tuple(json.loads(line)) for line in (root / "calls").read_text().splitlines()]
            assert len(jobs) == len(set(jobs)), jobs
            assert len(list((root / SOURCE).glob("*/program.conflict.json"))) == 1
        finally:
            for fd in (ready, signal, release, go):
                os.close(fd)
finally:
    ProgramCompilerTest.tearDownClass()
print("NATIVE QUEUE DEDUPLICATION, VERIFIED CONFLICT REPLAN AND PUBLIC BUILD WAIT OK", flush=True)
