#!/usr/bin/env python3
"""Selected programs: a sum without conv code, and sum/copy -> conv stages
sharing one program and one joined submission. Repeated runs check barrier and
runtime-parameter reset. Compare real arithmetic, not only kernel declarations.

System Python with pyxrt: run_window_program_hw.py ARTIFACT_DIR
See the build cases in the refactor verification script for stream arguments.
"""
import json
from pathlib import Path
import sys
import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
import conv3x3w_host as h
from engine_catalogue import select_window_program

art = Path(sys.argv[1])
REGION = 1 << 28
B, H, W, C = 8, 16, 16, 64
wp, total, groups = h.geometry(B, H, W)
rng = np.random.default_rng(0)
bf = lambda x: h.bf16_value(h.bf16_bits(np.asarray(x, np.float32)))
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


def direct(x, nrows):
    b, c, hh, ww = x.shape
    rows = np.zeros((nrows, c), np.uint16)
    grid = rows[:b * (hh + 2) * (ww + 2)].reshape(b, hh + 2, ww + 2, c)
    grid[:, 1:hh + 1, 1:ww + 1] = h.bf16_bits(x.transpose(0, 2, 3, 1))
    return rows


class Program:
    def __init__(self, engines, fragments):
        self.selection = select_window_program(engines, fragments)
        self.suffix = "__" + self.selection.identity
        self.dev = pyxrt.device(0)
        self.xb = pyxrt.xclbin(str(art / f"conv3x3w-{self.selection.identity}.xclbin"))
        self.dev.register_xclbin(self.xb)
        self.ctx = pyxrt.hw_context(self.dev, self.xb.get_uuid())
        self.kernel = pyxrt.kernel(self.ctx, "MLIR_AIE")

    def bo(self, gid, data, instr=False):
        data = np.ascontiguousarray(data)
        result = pyxrt.bo(self.dev, max(4096, data.nbytes), pyxrt.bo.cacheable if instr else pyxrt.bo.host_only,
                          self.kernel.group_id(gid))
        result.write(data.view(np.uint8).tobytes(), 0)
        result.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        return result

    def run(self, stages):
        base = stages[0][1][0][0][0]
        joined = None
        for key, targets in stages:
            words = np.fromfile(art / f"{key}{self.suffix}.bin", np.uint32).copy()
            i = 4
            while i + 11 < len(words):
                if (words[i] & 0xff) == 0x81 and words[i + 1] == 48:
                    arg = int(words[i + 8])
                    if arg in targets:
                        region, off = divmod(int(words[i + 10]) | (int(words[i + 11]) << 32), REGION)
                        target, extra = targets[arg][region]
                        value = (target.address() + extra - base.address() + off) & ((1 << 64) - 1)
                        words[i + 8], words[i + 10], words[i + 11] = 0, value & 0xffffffff, value >> 32
                    i += 12
                else:
                    i += 1
            if joined is None:
                joined = words
            else:
                header = joined[:4].copy()
                header[2], header[3] = int(joined[2]) + int(words[2]), int(joined[3]) + int(words[3]) - 16
                joined = np.concatenate([header, joined[4:], words[4:]])
        instr = self.bo(1, joined, instr=True)
        state = self.kernel(3, instr, len(joined), base, base, base, base, base).wait(20000)
        if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"dispatch ended with {state}")

    @staticmethod
    def get(buffer, shape):
        buffer.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        return np.frombuffer(buffer.read(int(np.prod(shape)) * 2, 0), np.uint16).reshape(shape).copy()


a, b = (bf(rng.standard_normal((B, C, H, W), dtype=np.float32)) for _ in range(2))
nrows = 4096 + h.WIN_ROWS + 64
margin = (wp + 1) * C * 2
for engines, fragments, pro in (("sum", "none", False), ("conv+sum+copy", "prologue", True)):
    program = Program(engines, fragments)
    xa, xb = program.bo(3, direct(a, nrows)), program.bo(3, direct(b, nrows))
    summed = program.bo(5, np.zeros((nrows, C), np.uint16))
    if pro:
        pa = h.prologue_object(np.full(C, .5, np.float32), np.full(C, .125, np.float32), 1., B, H, W)
        pb = h.prologue_object(np.full(C, .25, np.float32), np.full(C, -.0625, np.float32), 1., B, H, W)
        weights = program.bo(4, np.concatenate([pa, pb]))
        expected = bf(bf(a * .5 + .125) + bf(b * .25 - .0625))
    else:
        weights = program.bo(4, np.zeros(9216, np.uint8))
        expected = bf(a + b)
    stages = [("g1_w18_c1_s1x64-1x64" + ("_p" if pro else "") + "_a2",
               {0: [(xa, 0), (xb, 0)], 1: [(weights, 0)], 2: [(summed, margin)]})]
    if pro:
        w = np.zeros((128, C, 3, 3), np.float32)
        w[np.arange(C), np.arange(C), 1, 1] = 1
        packed = h.pack_weights(w, 1)
        center = packed[4 * h.PROLOGUE_OBJ:5 * h.PROLOGUE_OBJ]
        identity = h.prologue_object(np.ones(C, np.float32), np.zeros(C, np.float32), 1., B, H, W)
        bw = program.bo(4, np.concatenate([identity, center]))
        output = program.bo(5, np.zeros((groups * 2048, 128), np.uint16))
        stages.append(("g2_w18_c1_i64_t0-1-0-0-0_p2", {0: [(summed, 0)], 1: [(bw, 0)], 2: [(output, 0)]}))
    for repetition in range(3):
        program.run(stages)
        rows = Program.get(summed, (nrows, C))
        got = h.bf16_value(rows[:total].reshape(B, H + 2, wp, C)[:, 1:H + 1, 1:W + 1]).transpose(0, 3, 1, 2)
        check(f"{engines} sum repeat {repetition}", np.array_equal(got, expected))
        if pro:
            got = h.unpack_output(Program.get(output, (groups * 2048, 128)).reshape(-1), B, H, W, 128)[:, :C]
            error = float(np.linalg.norm(got - expected) / np.linalg.norm(expected))
            check(f"joined sum -> conv repeat {repetition}", error < .02, f"relative error {error:.4g}")
    report = json.loads((art / f"conv3x3w-{program.selection.identity}.resources.json").read_text())
    if not pro:
        check("sum binary has no conv or coef kernel", all(
            not any("matmul_window" in s or "coef_chunk" in s for s in core["symbols"]) for core in report["cores"]))
    else:
        # A DMA-only fold must not leave cores waiting on nonexistent input
        # before the next engine stage. Only the first pixel's channel group
        # is read by this identity conv (the fold is tested fully elsewhere).
        xx = bf(rng.standard_normal((B, C, 2, 2), dtype=np.float32))
        source = program.bo(3, direct(xx, B * 16 + 64))
        folded = program.bo(5, np.zeros((2048 + h.WIN_ROWS + 64, 256), np.uint16))
        identity = h.prologue_object(np.ones(C, np.float32), np.zeros(C, np.float32), 1., B, 1, 1)
        bw = program.bo(4, np.concatenate([identity, center]))
        output = program.bo(5, np.zeros((2048, 128), np.uint16))
        stages = [("g8_w4_c1_i64_o256_h2", {0: [(source, 5 * C * 2)], 2: [(folded, 0)]}),
                  ("g1_w3_c1_i256_t0-1-0-0-0_p2", {0: [(folded, 0)], 1: [(bw, 0)], 2: [(output, 0)]})]
        for repetition in range(3):
            program.run(stages)
            got = h.unpack_output(Program.get(output, (2048, 128)).reshape(-1), B, 1, 1, 128)[:, :C, 0, 0]
            reference = xx[:, :, 0, 0]
            error = float(np.linalg.norm(got - reference) / np.linalg.norm(reference))
            check(f"joined fold -> conv repeat {repetition}", error < .02, f"relative error {error:.4g}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
