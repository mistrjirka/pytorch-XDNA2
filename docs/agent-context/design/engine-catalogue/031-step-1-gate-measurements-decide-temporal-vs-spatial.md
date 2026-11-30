## Step 1: gate measurements (decide temporal vs spatial staging)

Standalone hardware spikes in scratch, no repository change:
- In-stream core image reload: one full-ELF container with two core images (the conv image and a trivial elementwise image), `LOAD_PDI` (or its control-packet expansion) inside one instruction stream. Measure reload cost, check RTP/lock reset handling (rewrite RTPs after reload), BD ID collisions (issue 3906).
- In-stream stage barrier: two conv layers in one instruction stream with the same core image, layer 2 reading layer 1's rows directly. Measure vs two host dispatches.
- `xrt::runlist` dispatch of N small runs vs N separate runs (interim bridge only).
- Decision rule: reload well below 2.6 ms => temporal staging (full array per stage). Otherwise spatial stage groups. Report numbers to the user before step 2.

