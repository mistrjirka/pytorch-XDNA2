## Coverage census of the deleted full-frame shapes (2026-11-07, B4 bf16, 3x3 s1 p1; tests: scratch coverage_run.py, npu_tolerance)
- fwd/dX/dW 128->128 @146x141: NPU chains, ok (1.1 % vs bound 4 %).
- fwd/dX/dW 256->128 @292x282: NPU chains, ok.
- fwd/dX/dW 256->128 @584x564: NPU after the executor patches one-target arguments past 256 MiB as one buffer (patch_targets); was "address patch outside the stage's buffers" (an error, not a fallback).
- dX/dW 195<-64 @584x564 (conv11 dX): NPU, ok.
- fwd 195->64 @584x564: HOST. Design assert conv3x3w.py stream_schedule "wide grid: too many chunks per group" (wide + narrow, one source, 4 chunks x ROWS BDs > 8). Fix = design: parts for wide single-source (a_parts like srcs). KERNEL BATCH.
- multi-source streams with a source > 256 MiB (full-frame cats, e.g. style 195 = cat at 584): executor refuses (SourceRegionOverflow -> host). Fix = design: larger SRC_REGION. KERNEL BATCH.
Kernel batch (one rebuild): exact division, NaN-aware ReLU mask, 128-channel fp32 sum, wide single-source parts, SRC_REGION.
- 63ace6c: coverage census; one-target patches past 256 MiB; multi-source overflow -> host. Gate cov_a OK. Next: kernel batch (design changes, one rebuild).
- aa3f0ab: design: wide one-source chunk parts; fwd 195->64 @584 on NPU; all deleted full-frame shapes on NPU. Identities legacy a4adb38d, window e0615411, generic fed6144e; usage cache_usage_fed6.json. Gate wparts OK.
- 1040eed: full-frame cats with a part > 256 MiB read as one materialized tensor (planner + cat_parts), conv on NPU. Gate cov_b OK. Coverage task done; next: hw scripts off the legacy cache, then step 7 host crossings.
- c919367: tests/run_fullframe_coverage.py (manual, before step 8): all 5 cases OK.
- TODO(test harness): the ten run_conv3x3w_*_hw.py, run_window_dw_hw.py, run_shared_program_hw.py still build/load the legacy conv3x3w cache's fixed xclbins (kernel/stream checks via pyxrt); move them to whole-step images, then drop the legacy family from prebuild/gate. Revisit: next design change that touches those streams.
- step 7 census (2026-11-07, unet warm step): host phases: chain prepare fwd+bwd ~78 ms (speed, step 8), dw.pack 8 ms / 22 calls, conv bias backward 5.7 ms + 2.9 ms rows writes, adam host_fill 31. dW packs: X lazy affine+act of rows 12; chain rows with junk padding 8 (dW reads only per-op rows: relaxing gave wrong dW, reverted); wide-grid rows vs dW strips; host input image / loss dY.
  Engine work to remove them: (1) zero padding positions where stages write rows (or a dW prologue), (2) dW prologue (affine+act) or a materialize stage for lazy X, (3) dW reading wide-grid rows (window data path, plan A1). Next: (1) first (it also lifts the grad_rows host-rows TODO).

