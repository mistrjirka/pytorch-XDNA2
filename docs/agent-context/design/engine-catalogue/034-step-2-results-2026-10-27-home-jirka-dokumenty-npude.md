### Step 2 results (2026-10-27): `/home/jirka/Dokumenty/npudesign/engine_catalogue.md`

- Conv program 14.2 KB = 8.1 KB IRON control code (36 unrolled matmul call sites) + ~6 KB kernels. Compact control spike (runtime tap loop from an RTP table, one pass loop, RTP_LEN 48, stack 0xA00): 8.8 KB, hardware-correct (plain, prologue), same speed. Script `~/.cache/torch-xdna2/p3_prototype_sources/compact/prepare.py`.
- Rule: engines in one program share routing/FIFOs (A window, B broadcast 9 KB, C output); a two-tensor elementwise engine uses A + B.
- Estimate: conv + elementwise engine (BN backward, grad add, pool, upsample backward, loss pieces) ~13-14 KB => one program for forward and backward chains, dW its own phase.
- Next (needs the user's go, full ~330-stream rebuild): integrate compact control, then spike the elementwise engine (grad add first).

