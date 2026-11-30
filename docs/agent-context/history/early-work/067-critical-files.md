## Critical files

- `xdna_train/_designs/conv3x3w.py`, `conv3x3w_kernel.cc` (P1 tee, P2 multi-source fills, P3 phase classes, P5 stats).
- `xdna_train/_designs/conv3x3w_dw.py` (P9, P10).
- `xdna_train/_native/torch_xdna_device.cpp`: forward plan/run and the `keep` gate, `conv_prologue_input`, `write_prologue_object`, DDR_PATCH rewriting, `Conv3x3wDwPlan`, the dW thread loop (P8), unpack/sync paths (P4).
- Reuse: spike14 `patch_ov.py`, DDR_PATCH arg_plus probes (layout step 3), stride-2 tap classes (`TAPS`, `stride2_phases`), stage 8 spike (scratchpad spike8/), stage 9 spike (spike9/).

