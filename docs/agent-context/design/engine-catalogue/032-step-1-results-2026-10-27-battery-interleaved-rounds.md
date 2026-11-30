### Step 1 results (2026-10-27, battery, interleaved rounds; scripts in `~/.cache/torch-xdna2/p3_prototype_sources/gate`)

- Toolchain works: mlir-aie 1.3.4 `aiecc --generate-full-elf` (+ `aiebu-asm` from `/home/jirka/programy/aiebu-src/build-attn`), XRT 2.21 `pyxrt.elf` / `pyxrt.ext.kernel(ctx, "main:sequence")`. Upstream `reconfigure_loadpdi` test correct on this NPU.
- Conv image (32 cores, 14.2 KB text each, PDI ~590 KB) + tiny 1-core image, one dispatch:
  - conv once, image already loaded: 275 us (conv compute ~180 us + ~90 us fixed dispatch).
  - two conv runs in one stream: 454 us => chaining saves ~90 us per stage vs a host dispatch.
  - firmware `load_pdi` switch tiny <-> conv: ~4.2 ms per pair (slower than the 2.6 ms hw_context switch).
  - `--expand-load-pdis` (configuration as explicit writes in the stream, 636 KB): ~1.1 ms per conv image load (~590 MB/s), always paid (no same-image skip).
- Implication: a full 32-core image reload is ~1 ms => fine per program phase (forward / backward / dW / optimizer), too expensive per layer. Per-layer engines (BN, activation, grad add) must live in the conv image (prologue/epilogue) or on cores the conv does not use. Open: code-only reload of a few cores (estimate ~25 us per core at 590 MB/s if routing/DMA config is shared), runlist.

