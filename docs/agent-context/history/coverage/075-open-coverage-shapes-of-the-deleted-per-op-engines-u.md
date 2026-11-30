## Open coverage: shapes of the deleted per-op engines (user, 2026-11-07: must come back as catalogue engines or be covered by one)
Deleted in step 6 D1 (fullframe_conv, fast_dx584, fast_conv11; all B4 bf16, 3x3 s1 p1 unless noted):
- fwd 256->128 @ 292x282 and 584x564 (segmentation full-frame decoder; was fullframe_strix_b4_m96 fwd292 / fwd584)
- fwd 128->128 @ 146x141 (res146; was the q4 resident family)
- dX of the 292 and 584 stripes (decoder dX; q4 resident dx292 / dx584s73)
- dX 195->64 @ 584x564 (style-transfer conv11; conv11_dx_q4_resident_k576_m96)
They now run as one-node plans when the window catalogue accepts the shape, else on the CPU.
Task: run benchmarks/style_net.py and the segmentation full-frame workload, list each conv's placement
(catalogue stage or host), and add or extend catalogue engines (wide-W strips, 195-channel multi-source
input) until none of these runs on the CPU. Revisit trigger: before step 8 (speed), or any full-frame run.
- 38dfab2: D1 deleted fullframe / fast_dx584 / fast_conv11 (coverage TODO). Gate del_d1 OK. Next D2: per-op conv3x3w entry points.
- 662cd43: D2a: no per-op NPU conv fwd/dX (host-left conv -> CPU), channel_view host inputs, tests/npu_tolerance.py. Gate del_d2a OK. Next D2b: delete the dead per-op code.
- a79e186: D2b deleted per-op conv runtime dead code (~1790 lines). Gate del_d2b OK. Next D3: fixed-program mode (set_program_selection, program_for, gate fixed fingerprints).

