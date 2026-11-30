## Step 6 D3 design (2026-11-07, before implementation)
Fixed programs = ready_program (chain_executor.inc ~93): per-fragment-set xclbins conv3x3w-<set>.xclbin
and their window streams, built by the conv3x3w runtime's builder (window_shared family dir);
step_plan::program_for names the set (sub.program / c.program). Selected = select_step_programs ->
selected_kernels -> selected_chain_program (generic program images).
Users of the fixed path: (1) set_program_selection(False) in run_lowered_programs (the gate's
fingerprint stage vs baseline_aeaab40), run_unary_planner, run_combine_hw/unary_head_hw (set True);
(2) the fallback when a whole-step choice fails (run_selection_fallback) or a selected stream
cannot build; (3) first steps while selected images compile?
D3 plan: a chain without a selected program skips (host / CPU, like any skipped chain); delete
ready_program, program_for and Fragment naming of programs (keep the fragment *needs* bits if the
partition uses them), g_program_selection / set_program_selection, the planner's
"fixed programs have no exports" branches; gate: the fingerprint stage records selected runs,
new reviewed baseline (fingerprints change: other stream keys); drop the window_shared fixed xclbins
from prebuild if nothing else reads them (D4: then the legacy conv3x3w family b5d4).
Check first: does the chain path need fixed programs before images are compiled (cold cache)?
- 4e07309: D3a removed fixed programs + selection switch; gate fingerprints re-accepted from selected runs; build_observed_extra iterates jobs. Gate del_d3a OK. Next D3b: program_for in the planner; fixed weight-update image.
- 2d23b30: D3b removed program_for (planner program names / fragment resource splits); plans re-accepted (labels only). Gate del_d3b OK. Next D4: hw scripts on fixed window_shared/legacy xclbins; fixed weight-update compatibility image.
- 09a7ca7: D4a conv runtime -> constants + enable flag; no conv stream cache. Gate del_d4a OK. Next: hw scripts on fixed xclbins (--selected), fixed weight-update compatibility image.
- 4888e26: one-node optimizer steps choose whole-step images; compatibility_weight_update stat (0 lazy and eager). Gate wu_single OK. Next: remove the fixed weight-update image (no choice -> host).
- 7c8fb42: fixed weight-update image removed (dW/Adam need an image choice, else CPU); no family stream caches; compiler prepares toolchain. Gate wu_fixed OK. Step 6 runtime removals done. Left: hw scripts on legacy cache (test harness), IronStreamBuilder (gemm?), coverage task.

