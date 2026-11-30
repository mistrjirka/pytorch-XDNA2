## Verification (each step)

- New stream: standalone hardware test outside torch first (as `tests/run_conv3x3w_*_hw.py`), conv before/after bit-equal.
- Torch: `tests/run_conv3x3w_torch.py`, `run_conv_prologue.py`, `run_dw_on_conv.py`, a new test per step that checks the pack/unpack counter dropped and results match, then `tests/quick_check.py`.
- lab04: `tl04.py` per-layer timeline and ABBA step time, power-saver, `XDNA_NPU_MODE=2`.
- A conv core change rebuilds ~330 streams (~53 s each): warn, prebuild in parallel before tests.
- Commit per finished step (stage commits approved), message ends with the Co-Authored-By line.

