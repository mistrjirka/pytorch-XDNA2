"""Window streams on generic program images, for system-Python hardware tests.

A test names each stream by its conv3x3w.stream_schedule options. prepare()
asks the production catalogue compiler (xdna_train/_designs/program_streams.py)
for every image and stream the test needs: streams that run in one submission
share one image, built for the union of their needs. Program then loads an
image with pyxrt and dispatches streams with the production five-pointer ABI,
including the private completion region (argument 4, region 1).

Compile with --prepare-only in performance mode first; hardware runs in
power-saver then find every stream already built.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "xdna_train" / "_designs")]
from engine_catalogue import ENGINES, FRAGMENT_KERNELS, ProgramSelection, window_stream_requirements  # noqa: E402
from program_catalogue import STREAM_ABI, ProgramRequest, WindowRequest  # noqa: E402
from xdna_tools.design_sources import program_source_identity  # noqa: E402
from xdna_tools.toolchain import cache_root, managed_python  # noqa: E402

REGION = STREAM_ABI["completion"]["region_bytes"]
COMPLETION_ARGUMENT = STREAM_ABI["completion"]["argument"]
COMPLETION_BYTES = STREAM_ABI["completion"]["bytes"]


def default_root():
    return cache_root() / "programs"


def stream_needs(options):
    """(engine, fragments) of one stream, as conv3x3w.stream_schedule derives
    them: statistics of a sum are the reduce fragment, of a conv the stats one."""
    selectors = {name: int(options.get(name, 0)) for name in (
        "merge", "split", "fold", "unfold", "coef", "phase", "pool", "combine", "add", "mat", "maxp", "prologue",
        "epilogue", "tanh", "sigmoid", "clamp", "tanh_backward", "sigmoid_backward", "clamp_backward", "abs", "sgn", "divide", "channel_sum", "log_sigmoid", "channel_layout")}
    stats = int(options.get("stats", 0))
    selectors["stats"] = stats if not selectors["add"] else 0
    selectors["reduce"] = stats if selectors["add"] else 0
    return window_stream_requirements(selectors)


def request_for(streams):
    """The smallest window request that runs every stream of one image."""
    engines, fragments = set(), set()
    for options in streams:
        engine, attachments = stream_needs(options)
        engines.add(engine)
        fragments.update(attachments)
    selection = ProgramSelection(tuple(e for e in ENGINES if e in engines),
                                 tuple(f for f in FRAGMENT_KERNELS if f in fragments))
    return ProgramRequest((WindowRequest(selection),))


def _flags(options):
    return [part for name, value in options.items()
            for part in ("--" + ("max" if name == "maxp" else name.replace("_", "-")), str(value))]


@dataclass(frozen=True)
class Stream:
    directory: Path
    key: str

    @property
    def path(self):
        return self.directory / f"{self.key}.bin"


def _manifest_path(source):
    return cache_root() / "hardware_test_streams" / f"{source}.json"


def prepare(images, root=None, jobs=None):
    """images: {image name: {stream name: stream_schedule options}}.
    Returns {stream name: Stream}. Builds only what is missing."""
    root = Path(root) if root else default_root()
    source = program_source_identity(REPO / "xdna_train" / "_designs")
    manifest_path = _manifest_path(source)
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError):
        manifest = {}
    plan, result = [], {}
    for streams in images.values():
        request = request_for(streams.values())
        directory = root / source / request.identity
        for name, options in streams.items():
            if name in result:
                raise ValueError(f"stream name {name!r} is used twice")
            entry = request.identity + "|" + json.dumps(options, sort_keys=True)
            key = manifest.get(entry)
            if key and (directory / f"{key}.bin").is_file() and (directory / "program.xclbin").is_file():
                result[name] = Stream(directory, key)
            else:
                plan.append((name, entry, request, options))
    if plan:
        python = managed_python()
        if python is None:
            raise RuntimeError("the managed IRON compiler is not installed (python -m xdna_tools.toolchain)")
        command = [sys.executable, str(REPO / "xdna_tools" / "_run_iron.py"), "--python", str(python),
                   str(REPO / "xdna_train" / "_designs" / "program_streams.py"), "--out", str(root)]

        def build(item):
            name, entry, request, options = item
            done = subprocess.run([*command, "--request", json.dumps(request.to_dict()), "conv3x3w", *_flags(options)],
                                  capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError(f"stream {name} failed to build:\n{done.stdout[-4000:]}{done.stderr[-4000:]}")
            built = json.loads(done.stdout.strip().splitlines()[-1])
            return name, entry, Stream(Path(built["directory"]), built["key"])

        with ThreadPoolExecutor(max_workers=jobs or os.cpu_count() or 1) as pool:
            for name, entry, stream in pool.map(build, plan):
                result[name] = stream
                manifest[entry] = stream.key
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = manifest_path.with_name(manifest_path.name + f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(manifest, indent=1, sort_keys=True))
        temporary.replace(manifest_path)
    return result


def bind(words, targets, base):
    """Relocate every DDR patch: argument region -> (bo, byte shift)."""
    result = words.copy()
    i = 4
    while i + 11 < len(result):
        if int(result[i]) & 0xFF == 0x81 and int(result[i + 1]) == 48:
            arg = int(result[i + 8])
            offset = int(result[i + 10]) | int(result[i + 11]) << 32
            region, within = divmod(offset, REGION)
            # An argument the test does not bind keeps its own buffer (every
            # argument is the base buffer), as the dispatch ABI passes it.
            try:
                bo, shift = targets.get(arg, [(base, 0)])[region]
            except IndexError:
                raise ValueError(f"the stream patches argument {arg} region {region}, the test gave no buffer for it")
            address = (bo.address() + shift + within - base.address()) & ((1 << 64) - 1)
            result[i + 8], result[i + 10], result[i + 11] = 0, address & 0xFFFFFFFF, address >> 32
            i += 12
        else:
            i += 1
    return result


def join(streams):
    """One submission of several bound streams: header counts summed."""
    header = streams[0][:4].copy()
    header[2] = sum(int(s[2]) for s in streams)
    header[3] = 16 + sum(s.nbytes - 16 for s in streams)
    return np.concatenate((header, *(s[4:] for s in streams)))


class Program:
    """One loaded image. run() adds the private completion region to the
    caller's argument-4 targets."""

    def __init__(self, pyxrt, device, directory):
        self.pyxrt, self.device, self.directory = pyxrt, device, Path(directory)
        image = pyxrt.xclbin(str(self.directory / "program.xclbin"))
        device.register_xclbin(image)
        self.context = pyxrt.hw_context(device, image.get_uuid())
        self.kernel = pyxrt.kernel(self.context, "MLIR_AIE")
        self.completion = self.bo(COMPLETION_BYTES)
        self.put(self.completion, np.zeros(COMPLETION_BYTES, np.uint8))

    def bo(self, nbytes, instruction=False):
        flag = self.pyxrt.bo.cacheable if instruction else self.pyxrt.bo.host_only
        return self.pyxrt.bo(self.device, max(4096, int(nbytes)), flag, self.kernel.group_id(1 if instruction else 3))

    def put(self, bo, data):
        bo.write(np.ascontiguousarray(data).view(np.uint8).tobytes(), 0)
        bo.sync(self.pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

    def get(self, bo, count, dtype=np.uint16):
        bo.sync(self.pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        return np.frombuffer(bo.read(count * np.dtype(dtype).itemsize, 0), dtype).copy()

    def words(self, stream, targets, base):
        if stream.directory != self.directory:
            raise ValueError(f"stream {stream.key} belongs to another image")
        regions = list(targets.get(COMPLETION_ARGUMENT, [(base, 0)]))
        if len(regions) > 1:
            raise ValueError("argument 4 region 1 is the private completion region")
        targets = {**targets, COMPLETION_ARGUMENT: [*regions, (self.completion, 0)]}
        return bind(np.fromfile(stream.path, np.uint32), targets, base)

    def dispatch(self, words, base, timeout_ms=20000):
        instructions = self.bo(words.nbytes, instruction=True)
        self.put(instructions, words)
        state = self.kernel(3, instructions, len(words), *([base] * STREAM_ABI["arguments"])).wait(timeout_ms)
        if state != self.pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"dispatch failed: {state}")

    def run(self, stream, targets, base):
        self.dispatch(self.words(stream, targets, base), base)


class Session:
    """The hardware side of one test: images loaded on first use, buffers,
    and runs by stream name. The first buffer of argument 0 is the base."""

    def __init__(self, streams):
        import pyxrt
        self.pyxrt, self.streams, self.programs = pyxrt, streams, {}
        self.device = pyxrt.device(0)

    def program(self, name):
        directory = self.streams[name].directory
        if directory not in self.programs:
            self.programs[directory] = Program(self.pyxrt, self.device, directory)
        return self.programs[directory]

    def bo(self, program, data=None, nbytes=0):
        if data is not None:
            nbytes = max(nbytes, np.ascontiguousarray(data).nbytes)
        b = program.bo(nbytes)
        if data is not None:
            program.put(b, data)
        return b

    def get(self, b, nbytes, dtype=np.uint16):
        b.sync(self.pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        return np.frombuffer(b.read(nbytes, 0), dtype).copy()

    def words(self, name, targets):
        return self.program(name).words(self.streams[name], targets, targets[0][0][0])

    def run(self, name, targets):
        self.program(name).dispatch(self.words(name, targets), targets[0][0][0])


def arguments(add=None):
    """--root and --prepare-only, plus the test's own arguments (add)."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, help="program root (default: the production cache)")
    parser.add_argument("--prepare-only", action="store_true", help="compile the streams, do not open the NPU")
    if add is not None:
        add(parser)
    return parser.parse_args()


def session(images, args):
    """Prepare the test's streams; exit after that on --prepare-only."""
    streams = prepare(images, args.root)
    if args.prepare_only:
        print("PREPARED", len(streams), "streams", flush=True)
        sys.exit(0)
    return Session(streams)
