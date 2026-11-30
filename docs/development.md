# Development

[Back to the README](../README.md)

## Build a local checkout

Use the [runtime prerequisites](../README.md#requirements) and a Python environment
with the supported PyTorch build and Ninja installed.

```bash
uv build
uv pip install --no-deps .
python -m xdna_train
```

`uv build` requires the uv tool. The native extension is compiled against the
active PyTorch ABI when loaded. `--no-deps` preserves the installed PyTorch build
but skips dependency installation and resolution.

## Setup tests without an NPU

The setup helpers live in `xdna_tools`, separate from the backend's auto-registering
import. These standard-library tests mock missing packages, paths and downloads:

```bash
python -m unittest discover -s tests -p 'test_setup_diagnostics.py'
python -m unittest discover -s tests -p 'test_toolchain_setup.py'
python -m unittest discover -s tests -p 'test_setup_integration.py'
```

An installed wheel must contain the compiler lock file and the doctor/setup entry
points. Test the isolated managed compiler on hardware before changing its pins.

## Correctness tests

From the repository root on an XDNA2 machine:

```bash
PYTHONPATH=. python tests/quick_check.py
```

This runs the existing CPU/NPU training oracle and three safety scripts, not the
full regression. Use `--case SCRIPT.py` for the changed behavior and `--full` only
for final acceptance. Focused runs have a five-minute total budget and retain logs.
See [verification](verification.md) for build preparation, case arguments, evidence
reuse and the final main-step-7 gate. Hardware checks require matching program
caches. Do not add the smoke check after every focused case.

Run NPU tests one at a time. Concurrent processes can exhaust hardware contexts.
For a focused convolution check:

```bash
PYTHONPATH=. python tests/run_conv3x3w_torch.py
```

Other [test scripts](../tests/) cover hardware kernels, weight-gradient dispatch,
output layouts and cost policy. Some force specific paths and compile new programs.

The `tests/run_conv3x3w_*_hw.py` scripts and `tests/run_window_dw_hw.py` run on
generic program images, the same compiler and five-pointer ABI as training.
Each script names its streams by `conv3x3w.stream_schedule` options;
`tests/generic_streams.py` compiles one image per group of streams that must
share a submission. Compile first in performance mode, then run in power-saver:

```bash
python3 tests/run_conv3x3w_pool_hw.py --prepare-only   # builds, no NPU
python3 tests/run_conv3x3w_pool_hw.py
```

Outputs are checked against numpy references, not against another image.

With pytest installed (pytest is not installed with the package; run `pip install pytest`):

```bash
PYTHONPATH=. python -m pytest
XDNA_TRAIN_PHYSICAL=1 PYTHONPATH=. python -m pytest
```

The first command leaves hardware-marked tests skipped. Importing the package can
still attempt native compilation and device registration; an import test is not
proof that hardware initialization succeeded.

## Training coverage

The installed coverage command trains smaller MLP, residual CNN, U-Net-like,
Transformer, depthwise, embedding and style-transfer motifs:

```bash
torch-xdna2-coverage --motif all --steps 2 --threads 8
torch-xdna2-coverage --motif style-mini --steps 5 --threads 16
torch-xdna2-coverage --motif transformer --json
```

`style-mini` keeps the style-transfer graph while reducing its image size to 72x68. Many
convolutions then run on the CPU, so it checks compatibility at that size rather
than reproducing full-frame acceleration. The command reports whole-step timing,
CPU fallback operations and mapped-CPU handlers.

For backend changes, compare the affected workload and unrelated motifs. Check
numerical agreement and dispatch counts as well as wall time. See
[performance methodology](performance.md#reproducing-the-measurements).

## Dense layers

A bf16 `nn.Linear` on xdna runs as a 1x1 convolution of its input viewed as
`[B, K, 1, 1]` (`xdna_train/dense_layers.py`, an `AutogradPrivateUse1`
kernel for `aten::linear`). Autograd then records `convolution_backward`, so
dX, dW and dB use the conv engine. Other dtypes keep the composite
`addmm` / `matmul` decomposition. Elementwise ops of the `[*, N]` result
(ReLU, dropout products, their backward) are recorded on the same 4-D views
(`_native/dense_views.inc`), so the chain between two Linears joins the NPU
submissions. Dropout's backward is recorded as `grad * mask` then `* scale`,
the CPU kernel's arithmetic (`native_dropout_backward_xdna`).

Spatial `mean.dim` over H and W reuses the DMA fold and a constant 1x1
convolution, then exact division (`_native/pixel_views.inc`). Native mean
autograd remains in charge. Its expanded-gradient division runs on the compact
`[B, C, 1, 1]` gradient first, then a DMA broadcast writes the full grid.
Both movers declare their kernel needs before source binding. Folded rows
are pixel-major with adjacent channel blocks, not separate 128-channel planes.
`xdna::_unfold_pixels` is their inverse layout, unlike the mean-gradient
broadcast. Its explicit `pixel_stride` stream argument selects each pixel's
channel group without changing the copy engine or the five-buffer ABI. Both
functional movers have shape-only autograd rules (`pixel_layout.py`), using
PyTorch2.14.1's `torch.library.register_autograd` contract. Inverse output tail
channels are not claimed zero when the caller supplied arbitrary padded values.
Matrix-gradient channel blocks first use a 1x1 fold to form one wide input row.
TODO(B3): route that demanded format from the matrix producer and retire the
extra DMA pass when its output-layout ownership can preserve all readers.
This does not yet enable a channel-major flatten/Linear handoff.
The activation is materialized on the NPU before DMA reads it. Standalone
activation gradients retain their supported epilogue engine, with an identity
prologue masking incoming padding instead of a host pack.

A broadcast writes only valid pixels. Its allocation initializes the unwritten
border, unused group tail and unused tail channels before dispatch (`_native/row_padding.h`), then
flushes those ranges. It never clears or reads a valid tensor element. Rows can
therefore declare zero padding and feed dW directly, even without an activation
between the convolution and mean. `run_mean_dw_rows.py` checks that only the
external image is packed, including a partial last channel block.

The copy path leaves memory-tile lock10 counting two whole slots. dW restores
that lock to its declared second-input depth times `INPUT_PARTS` before dispatch.
Otherwise a following split dY transfer can wait forever for four row parts.
This is a runtime entry contract, not a numerical-kernel change.

This lowering needs whole contiguous BF16 images, height at most64,
`H * W * ceil(C / 64) * 64 <= 4096`, and whole256-element DMA transfers
for EACH physical block. Partial logical chunks fold explicit zero channels.
The constant matrix excludes those channels, and backward broadcasts only the
logical gradient. DMA requires declared zero channels before reading padding.
Other dtypes, axes and shapes keep their existing fallback. Frozen 1x1 weight
objects use a bounded, weak-storage cache with full content/view tags. They
repack after writes, not every step. Tests `run_pixel_fold_hw.py` and
`run_spatial_mean_hw.py` cover exact DMA payloads, forward tolerance, exact
gradient values, cache reuse and explicit weight mutation.

Stage handoffs carry up to `kMaxStageChannels` (4096) channels. Open:
- flatten of a feature map into a Linear: torch's order is channel-major
  (`c * H * W + p`), the DMA fold moves pixel-major; the consumer's weight
  needs permuted columns (and dW the inverse), so that handoff is a host pass;
- spatial means outside the constraints above, direct `mean.out`, and adaptive
  average pools with output larger than 1x1;
- inputs wider than 4096 (VGG's 25088-wide classifier input).

`tests/run_dense_head_hw.py` checks placement and gradients for ResNet-style,
3-D and flatten heads, and dropout against the CPU kernels.

## Compiler source dependencies

The window design keeps kernel declarations in `window_kernels.py`, FIFO allocation
in `window_dataflow.py`, chained DMA tasks in `dma_tasks.py`, and compatibility
program selection in `window_program.py`. `conv3x3w.py` emits stage streams.
`engine_catalogue.py` declares kernel dependencies and supported fragment
attachments. `window_fragments.py` holds the per-chunk input prologue, tile
epilogue and output statistics, each with its own kernels and saved state.
`window_worker.py` has one emitter per engine loop and attaches only the selected
fragments to them. Without an explicit engine set it preserves the existing
shared worker, instruction for instruction. These modules do
not yet compose dW and Adam into the same program.

`core_stages.py` binds compatible chunk stages to one worker and captures all
runtime parameters before releasing its dispatch barrier. `dw_engine.py` and
`adam_engine.py` supply the weight-gradient, optimizer and weight-pack stage
bodies. Adam and packing reuse the same FIFO handles through this composer.
Their numerical C++ kernels and full-tensor dependency barriers are unchanged.
Physical data-path allocation still lives in the family generators.

All three generators use `program_build.py` to bootstrap a verified image once
and lower later streams without recompiling cores. A per-image lock protects
concurrent bootstrap builds without serializing later stream-only compilation.
An image without its resource report is not reused. Full and stream-only
builds must retain identical allocator flags: they determine runtime-parameter
addresses even when no core code is compiled. The kernel declaration code is
shared in `kernel_declarations.py`; conflicting declarations fail rather than
silently replacing a shared helper.

For example, `conv3x3w.py --engines sum --program none` builds only the sum's
worker and kernels. `--engines conv+sum --program prologue` builds both engines
with their shared input transform. Other shape/stream arguments are unchanged.
The generator rejects streams which need an engine or attachment absent from
the selected program. Selected programs and their streams have distinct cache
identities because removing code can change static buffer addresses.

A full build writes a `.resources.json` (schema 2) beside its xclbin before
removing the linker artifacts. Per core it records the linked sections and
symbols, the 16 KB code check, the worst-case stack and the own-tile data
placement:

- Stack: the call graph of the linked code from `__start`, with each function's
  frame from its `paddxm [sp], #N` prologue. The linked ELF keeps a
  `.stack_sizes` entry only for `_main_init`, so it cannot be used. An indirect
  call, recursion or another write to `sp` fails the build: such stack use is
  not bounded, so it is not reported as small.
- Data: buffers and the stack reservation from the core linker script, plus the
  linked data sections. Overlap or a placement past 64 KB fails the build.

It does not verify data-path (DMA, route) compatibility; the program builders
check that.

The whole-step image partition reads these reports when it chooses images: a
kernel set that overflows code, data or stack is an image boundary, and the
partition reports which resource overflowed. The step planner does not split
submissions by fragments (plan step 6 removed `program_for`).

The catalogue's `PROFILES` and `EXECUTORS` give each executor's data-path
profile and the image a shared-profile family is built into (`shared_image`).

The planner's engine catalogue is `xdna_train/planner_catalogue.py`, loaded with
`set_planner_catalogue` before any family is configured. Each entry maps graph
ops to a named check in the planner, the stage kinds it makes, the program
fragments it adds, and for the activation backward the order of gradient
producers its epilogue can follow. The catalogue is not a compiler input, so
editing it does not invalidate built programs.

Every transitive local compiler source must appear in
`xdna_tools/design_sources.py`. The runtime hashes these sources before choosing
a cache directory. Missing an imported module can pair a new stream with a stale
program. Source or compiler changes require a new cache, not edits inside an old
cache. The dependency check runs without PyTorch or IRON:

```bash
python -m unittest discover -s tests -p 'test_design_sources.py'
```

## Kernel inlining and unrolling (Peano)

Peano at `-O2` inlines helpers and unrolls loops aggressively. Inside a hot
loop this often exceeds the vector registers. The compiler then spills to the
stack, so code size, stack and run time all grow. Each core has only 16 KB of
program memory and 64 KB of data memory, shared with the engine's buffers.

- Example: tanh math inlined into the 512-value export loop grew that frame
  from 704 to 4,416 bytes and the code by about 700 bytes. The image then did
  not fit core data. `noinline` on `unary_math::forward` fixed it.
- Measure each kernel object before you trust a design. Compile it alone with
  the same flags and `-Rpass-analysis=prologepilog`. This prints the stack
  bytes per function. `llvm-readelf -S` gives the `.text` size.
- Keep heavy math out of line in per-element loops (`noinline`).
- The opposite case: a small vector helper that two callers share can be
  outlined. The call then forces every live vector to the stack. With both
  tanh and sigmoid compiled, the outlined `negative_exp` grew their frames
  from 576 / 256 to 1,280 / 1,088 bytes, and a prologue conv image missed core
  data by 128 bytes. Mark such helpers `always_inline`, and give each heavy
  operation its own `noinline` function, so that frames take the maximum of
  the operations, not their sum.
- Code is the other budget (16 KB per core). Inlined into both operations,
  exp and reciprocal pushed a prologue conv with tanh and sigmoid to 17,632
  bytes. Share such a core as one `noinline` function that takes and returns
  only pointers, and keep vector work before the call, so no vector is live
  across it (`unary_math::logistic`: code 10,160 -> 8,608, frame 576 kept).
  A shared core that leaves vectors live across its call spilled them all
  (tanh frame 2,304 with the polynomial after the call).
- Generated core loops count too. Emit each kernel call once and select its
  arguments before it (a duplicated export loop added 1.9 KB). Avoid `%` on
  runtime values in the core: it becomes a `__modsi3` call per site (frame
  cursors compare and reset instead). Vector `aie::select` beats a masking
  lane loop. These took the prologue conv with tanh and sigmoid from
  18,032 to 16,256 bytes.
- Add `#pragma clang loop unroll(disable)` on loops whose body is large or
  whose unrolled copies only add code.
- Then confirm with a linked image. Its resource report has the real stack
  path (`stack.deepest_path`, `stack.frames`) and code size.
- Global `-fno-inline-functions` is not a fix: `aie_api` relies on inlining,
  and code grows up to 15 times. `-fno-unroll-loops` changes almost nothing,
  because the kernels already disable unrolling where it mattered.

Audit of every production kernel object (2026-11-04, default flags):

| Kernel | Frame (bytes) | Cause |
|---|---|---|
| `adam_chunk` | 2,752 | Mostly constant pieces: the fp32 multiply emulation splits each constant into bf16 pieces once, before the loop. The loop reloads them. |
| `pack_half` | 1,216 | Its own arrays (the concat miscompile workaround). No stack traffic inside loops. |
| `coef_chunk` | 960 | Mostly its local arrays. `t1`/`t2` alias its scratch rows (128 bytes less, 48 code bytes more). |
| `epilogue_half` | 768 | Small real spill: 3 stores and 15 loads inside its loops. |
| `unary_export_part` tanh+sigmoid | 576 | Export loop 128 plus `forward_tanh` 448 (`logistic_shared` 0). Was 1,344 before the math helpers became `always_inline`. |
| `unary_export_part` backwards | 576 | Export loop 192 plus `backward` 384. |
| others | 0 to 320 | No action. |

Read a frame together with where its stores happen. Stores before a loop and
reloads inside it are hoisted constants. Those reloads are cheaper than
recomputing the pieces each iteration. Stores inside the loop are real spills.

AIE2P has no native fp32 vector multiply. `aie::mul` on floats splits both
operands into three bf16 pieces and always works on 32 lanes
(`muls_per_mul`). A 16-lane float loop therefore wastes half of every
multiply.

`adam_chunk` now runs 32 lanes with exact `aie::select` for the two decay
modes. Its P, M and V are bit-identical to the 16-lane kernel on hardware,
and `run_adam_hw.py`'s warm dispatch fell from about 2.47 to 1.89 ms (ABBA,
two rounds), for 272 more code bytes and 256 more stack bytes. In-loop
branches on 32-lane vectors crash Peano (RegBankSelect "Why do we split?").
A loop per decay mode costs about 15 KB of code. A bf16-piece rewrite needed
fewer multiplies but more conversions, and was slower as written.

## Shared stage storage

`stage_storage.py` proposes one aligned byte arena for stages separated by full
DMA drains. Frames and alternating slots cannot overlap inside a stage. Different
stages reuse the arena, so reserve the largest stage and stack, not their sum.
`arena_offset` includes any padding required after the stack and persistent
storage. `StorageOverflow` is a partition result, not a reason to omit an engine.
These are storage proposals. Linked globals, actual stack use, routes, channels,
descriptors and queues still need their own checks.

`dma_resources.py` owns XDNA2 descriptors per tile and limits live queues to
four tasks per channel/direction. Memtile even channels use IDs 0..23 and odd
channels use 24..47. Opposite directions share those descriptor banks, but not
their queues. Failed reservations and starts do not consume partial capacity.

`dma_program.py` emits finite runtime tasks from these reservations. It preserves
all six memtile descriptor-ID bits and the repeat count, working around the
pinned compiler's incorrect bank allocation and four-bit queue-ID mask. Transfer
length is measured in buffer elements and excludes the fourth, iteration
dimension. The pinned dimension builder requires a list of dimension tuples at
the compiler boundary.

Use one allocator for every descriptor in a program. Do not mix it with an
independently allocated static FIFO graph. `retire_drained` waits before freeing
and reusing reservations. Its caller must supply terminal shim output drains
that cover every retired task. Ownership checks do not prove that dependency
closure. Internal completion tokens need controller setup and are not supported
yet. These helpers do not choose routes or program boundaries.

Every DMA lock acquire needs a count of at least one. The pinned lowering encodes
`>=` by negating the count, so a zero acquire becomes "wait until the lock equals
zero". It also emits no lock at all unless a descriptor has both an acquire and a
release. Count shared locks in parts instead: a memtile input group holds four
row parts, each split row takes one, and a group fill or broadcast takes four.
A zero acquire passes small tests and deadlocks once the producer refills a slot
before the split finishes the previous group.

`tests/build_dma_program_hw.py` and `tests/run_dma_program_hw.py` check the
full-array routing path with this same allocator: two-input broadcast on 24
cores, per-core split on 32 cores, and a three-frame DMA-only copy. The test
reserves low odd-bank IDs so actual transfers exercise IDs above 31. It also
checks repeated memtile tasks and a four-dimensional shim output. The arithmetic
here is a routing check, not full-array dW/Adam. The real numerical test below
also uses the shared allocator.

`arena_port.py` binds the existing kernels' acquire/release interface to typed
views over that arena. Pass low-level AIE buffer and lock handles. Views change
shape and element type without a copy. Use the low-level `memref.ViewOp` for byte
offsets: the extras `memref.view` helper interprets its shift in target elements.
Reset each core cursor to the same slot as its DMA chain. After a full drain,
restore free-lock counts when the next stage changes buffer depth. Input gating
alone is insufficient at a dispatch boundary: dW acquires and zeroes output
before reading input, so gate the dispatch before that output acquire.

The pure storage and port contracts run without IRON:

```bash
python -m unittest discover -s tests -p 'test_stage_storage.py'
```

`tests/build_stage_storage_hw.py OUTPUT` builds a numerical check with the
managed IRON Python through `xdna_tools/_run_iron.py`. Run it with system Python
and pyxrt using `python3 tests/run_stage_storage_hw.py OUTPUT`. It uses the
unchanged dW, Adam and packing callbacks, one shared arena, one program and one
submission per replay. One dW core writes six canonical gradient chunks. Adam
and both weight packs process the complete 128x128 parameter. It checks three
steps, Adam/AdamW, state rounding, exact packed weights and untouched prologue
slots.

`broadcast_split_dataflow.py` allocates one compatible full-array profile. Core
input 0 takes packets from the column's memory tile: a broadcast that all four
rows read, or one frame per row (dW's dY slices, state splits, windows). Core
input 1 takes one object broadcast from memory tile (0, 1) to all 32 cores, so a
weight object is read from DDR once. Outputs return through a per-row gather. It owns buffers, locks
and routes, not arithmetic or scheduling. `tests/build_mixed_array_hw.py` runs the
complete 128x128 3x3 dW on 24 cores into canonical gradient state, Adam on all 32
cores and both weight packs, in one image and one submission. Grid size and stage
counts are runtime parameters: the 8x8 and 16x16 builds link identical core ELFs.
`tests/run_mixed_array_hw.py OUT8 OUT16` loads only the first image and replays
both streams.

`weight_update.py` is the production program on this path. One core image runs
the dW engine (columns 0-5), Adam and both weight packs (all 32 cores). Each stream
enables only its stages through runtime parameters. dW streams keep
`conv3x3w_dw.py`'s arguments and layouts, Adam streams keep `adam.py`'s state order
and buffers, so the backend binds them as before. The backend no longer loads
this program itself (plan step 6): dW and Adam streams run on whole-step images
that hold the same engines, so a step's dW passes and its Adam submission need no
program switch when one image covers them. `weight_update.py --out DIR dw|adam
...` still builds `dw_<key>.bin` and `adam_<key>.bin` for the hardware checks. `split_transfers.py` holds the shared stage transfers.
Check the streams with `tests/run_conv3x3w_dw_hw.py DIR SHAPES --combined` and
`tests/run_adam_hw.py DIR ... --combined`. The old `conv3x3w_dw.py` and `adam.py`
generators remain as layout references and stand-alone programs.

Parameters without a packed 3x3 layout (biases, norms, other kernel shapes) step
in one flat arena per optimizer call: an Adam stream with `--cin 0 --cout 0`
(key `n<chunks>_i0_o0_f0_d0`) runs only the Adam stage. Each parameter owns whole
1024-value chunks in torch order, so one dispatch covers every small parameter.
The arena's F/D arguments remain small placeholders for the Adam stream.
A declared `parameter_pack` stage can separately read updated P and write real
consumer objects for partial3x3 and1x1 weights. Direct native3x3,
stride-two3x3, center1x1, ordinary/transposed4x4, column and stem dWs supply
original-weight FP32 G by a producer tee or an explicit immutable-raw mover.
Other G inputs still use the host boundary. P, M and V repack only when their
tensors changed on the host (`adam_layout::flat_layout`, the `adam_engine` flat
arena in `torch_xdna_device.cpp`). One stream runs at most255 rounds (the state
rings' BD repeat count), so a larger arena runs as several streams over windows
of one S buffer (`adam_layout::flat_windows`, `kFlatMaxChunks` =8160 chunks).
The step schedule declares one Adam kernel for the arena after the packed
parameters' kernels. Every window runs on that chosen program.

Only the actual reader-owned typed result and projection can bypass host G.
Shared job prerequisites are not unchanged-value proof. Pending targets bind
before any read can launch their batch, without precreating moment state.
Immutable raw C serves saved reads, ready producers and multiple consumers.
The flat packing stage follows Adam in the same whole-step schedule and owns
its selected image. The existing integer quantizer is unchanged. Aligned P
envelopes avoid odd-BF16 DMA offsets, and the core selects original values.
The window's actual channel padding controls object slots, including129->256.
Readiness requires the exact parameter shape, allocation generation and epoch,
and publishes only after the joined submission succeeds. Host P/M/V read
callbacks retain only their state slice, not packing buffers.

TODO(B3/B4/D3): finish4x4/stem/composite coefficient gathers, bounded large
parameter views, saved device versions and opaque dependencies before main
step7 completion. Different consumer exponent groups require requantization,
not a permutation of existing packed records. See `gradient_layouts.md` for
contracts, focused proof and the temporary extra NPU layout passes.

The window port is tested separately before the production switch.
`conv3x3w.stream_schedule()` records runtime-parameter writes and shim transfers
without creating workers or FIFOs. The compatibility builder replays that same
schedule through IRON. The shared-versus-compatibility replay tests were
retired once training stopped running compatibility programs: the hardware
tests now run every mode on generic program images (`tests/generic_streams.py`)
against numpy oracles. Coefficient streams use `Xe` only as scratch, so its
contents are not an output contract.

The retired shared test covered plain/direct and multi-source conv, prologue, epilogue
and dot sums, statistics, coefficients forward/backward, narrow and wide grids,
materialize/sum, phase, pool, selected max and the DMA-only merge/split/fold/unfold
movers. Standing rings keep descriptors stable across long stages. Terminal
output drains bound their queue occupancy. Long copy patterns are sliced into
drained rectangular transfers within the shim's descriptor bank. Keep adjacent
complete rows in one rectangle: expanding each row into a descriptor can bloat
a single stream beyond the instruction-buffer limit.

Each worker emits a completion marker after its tail, including dummy B reads.
The stream awaits all 32 markers before the next stage writes parameters. The
reusable builder, `window_shared.py`, declares the markers in region one of `S`
(the existing 256 MiB address-region ABI). Its resource report's
`stream_contract.completion` describes the argument, region and 128-byte scratch
extent. The runtime binds that region to private scratch, not to a saved tensor
or its sub-buffer. The five-buffer instruction ABI stays unchanged. Explicit
shared-profile caches also select the matching builder for any missing keys.
A stream's existence is its ready signal, so lowering writes a hidden temporary
file and publishes it only after metadata succeeds. Resource reports also use
atomic replacement. `tests/run_window_shared_build.py`, run through the managed
IRON Python, checks these publication boundaries without hardware.
The old standalone proofs appended marker storage to `Xe`; their runner still
accepts those artifacts.

The reusable profile has passed a full 943-stream / 23-image prebuild, 25
mode/shape comparisons and joined copy/conv, phase/pool and dummy-B/conv checks
in both orders. The large copy case needs its own test budget: its virtual
multi-source argument spans 1 GiB, so fixture creation and snapshots can dominate
a whole batch. Full lazy regression and quick_check pass. Four training steps
of all five conv-zoo models in one process preserve baseline losses exactly.
Their numerical buffer sizes, offsets and aliases also match after removing
only the declared private scratch targets and restoring first-use numbering.
The known unsupported wide three-source U-Net stream still falls back on both
paths. This is port verification, not full NPU coverage or a speed result.

Copy and object broadcasts share memory-tile input 5 but count its locks
differently, so each drained dispatch restores that path's free count. The same
applies to the memory-tile output free locks 2/4/6/8: parameter packing and the
optimizer leave them at depth 2, and a depth-1 window stream that kept that count
let a fast core overwrite a slot before the shim read it. The symptom was
intermittent wrong rows in a combine stream after field-gradient packing. Queue a
whole task group's demand at once: separate starts for a narrow iteration's two
B fills can exhaust four queue slots at an odd geometry-object boundary.
Use `--joined` on the runner with identical core images to check changed modes
and shapes without a host boundary between stages. It also accepts a shared
cache's `KEY.layout.json` instead of a test-artifact directory.

`window_stage.py` exposes storage, kernel declarations and bound core bodies
without owning an array or a runtime sequence. A program can call
`BoundWindowCore.emit()` under its normal ready gate, or pass `EnteredDispatch`
when its dispatcher already consumed ready. Input cursors still reset after
that gate. `stage_barriers.worker_completion()` gathers all worker tails using
the caller's core/memory layouts and private marker region. It does not infer
completion from numerical output locks.

`window_stream.create_window_stream()` describes shape-specific transfers
without creating an image. Its emitter takes the caller's array, DMA allocator,
completion locks and `WindowBuffers`. Each `BufferTarget` has an origin in the
runtime argument's elements. The origin applies to compute and DMA-only copy
transfers, so a producer can write a consumer's padded rows without a host pass.
Private completion markers retain their separate reserved address region.
`window_shared.py` owns standalone image compilation and atomic publication.

`tests/build_window_dw_hw.py` composes these bindings with the unchanged dW
engine on one array. It checks that the cached window stream's entire arena
layout stays compatible. A prefix selects the window engine and restores its
input-depth counts. dW selects its own mode and depth-two inputs. The selector
uses the checked spare RTP word after the window's owned fields, without
shifting their addresses. The linked base-window/dW image uses 13536 B code,
65408 B local data end and 1024 B worst-case stack of 2560 reserved. The paired
runner passes three changed-input/weight steps in both orders: window output
is bit-equal to compatibility and dW relative RMS is 0.00475-0.00791 against
FP32 on its actual inputs. The larger stats+coef+max/dW union is rejected for
program-memory overflow before its image is published. The extraction also
preserves all 943 streams and every core ELF/data placement of all 23 existing
images exactly; full regression, quick_check and five-model equivalence pass.
These remain explicit hardware integration entry points,
not the production partition or cold-cache selection mechanism.
The builder also emits window -> dW and dW -> window directly in one runtime
sequence using one DMA allocator. Their Y argument is shared: window writes
with the consumer's front margin, and dW reads it without an origin shift.
The runner alternates these generated sequences with the separately joined,
checked cached window stream. This checks descriptor reuse and stream ABI
compatibility without a host tensor conversion.

### Generic shared program construction

`shared_program.place_program()` proposes storage from `ImageEngine` adapters.
`emit_program()` owns the array, dispatch loop and completion locks. The adapters
in `shared_engines.py` bind the existing window, dW and optimizer/pack computations.
Only requested adapters declare numerical kernels. Engine selection uses one
int32 one-hot RTP word. Decode it with explicit integer shifts and masks: the
pinned scalar wrapper does not implement Python shifts, and an i1-to-index
conversion can turn true into a negative loop count.

`build_program_stream()` first links a non-executable small-stack probe. It
observes the linked call stack, re-links with that reservation and verifies
code, data placement and stack before publishing the image or stream. An old
oversized reservation is not proof that engines cannot share memory.
`program_resources.collect_resource_facts()` returns observations without
claiming verification. `verify_resource_facts()` creates the verified report.
Unknown call stacks still fail rather than count as zero.

Every generic report stores source/toolchain identity and the final static ABI
identity. The latter includes engine variants, dispatch order, frame placement
and stack budget. Cached streams must match both. Different placements need
separate directories and regenerated streams, not reused compatibility blobs.
The builder uses hidden temporary artifacts and publishes streams last.
Each invocation owns its compiler workspace and temporary stream. Same-key
lowerings may overlap after bootstrap without replacing each other's partial
files. Failed jobs retain their own ELFs for diagnostics, never as inputs to
a later compile.

Selected window variants without statistics or backward epilogues can reserve
only the sum header. Compatibility keeps the full sum block and its existing
addresses. This saved 1 KiB in the three-engine compile probe: selected conv,
dW and Adam/packing link at 12768 B code, 64704 B data end and 2944 B measured
and reserved stack. Base window plus dW links at 13312 B code, 63872 B data end
and 1024 B stack. These are placement results, not training performance results.

`tests/build_shared_program_hw.py` builds through this constructor. Its paired
`tests/run_shared_program_hw.py` reuses the independent changed-order window/dW
check, then checks a joined window -> canonical G -> Adam/pack submission.
The source rows, gradient and optimizer state do not cross the host between
stages. `tests/build_shared_image_hw.py` builds dW-only, optimizer-only and
combined images to check that unrequested computations are absent.
`tests/run_shared_program_build.py` checks stack rebudgeting, rejected-resource
publication, failed stream replacement and static-ABI rejection without hardware.
The generic constructor is not yet the native partition or cold-cache default.

The three-engine hardware check passes three changed-input/scalar steps with
persistent optimizer state: gradient relative RMS 0.00547-0.00565, P/M/V within
one bf16 ulp and both packs byte-exact. Full regression and quick_check pass.
All existing cached streams and linked core resources remain exact.

Earlier verification found intermittent `style_net` drift on byte-identical
programs, including an isolated run. State reads first localized it before
`upconv1.conv.weight` dW, but also changed whether it occurred. The later
standalone reproduction identified a prologue write into a prefetched
coefficient slot. See [prologue store ownership](#prologue-store-ownership).
The corrected kernel passes the unchanged exact five-model comparator. Preserve
the earlier failures as diagnostic evidence, not as current unresolved gates.
No training-step performance result follows from this correction.

### Native program candidate selection

`program_partition.h` supplies the pure whole-step chooser exposed as
`_C.choose_programs`. It uses catalogue capabilities and compiler outcomes,
not forward/backward/optimizer labels. It minimizes switches among the supplied
candidates, including the final -> first transition. A host flush does not by
itself require a different program. Cuts are allowed only at supplied barriers.

An unbuilt candidate can trigger a build request, never execution. A limited
candidate pool cannot justify a cut: the chooser requests the missing union.
Every ready boundary includes a verified resource overflow of that union or of
a union inside it.
Equal-switch ties prefer verified images. `run_program_partition.py` exercises
the native boundary through schema-checked catalogue requests. The standalone
C++ test also compares the chooser with exhaustive small schedules.
`planner_catalogue.load_program_candidate()` reads source/request-bound outcomes.
A missing or half-published image remains unbuilt. A ready report must cover all
32 cores and verify code, data and stack. Malformed reports fail rather than
turning into a resource split. The native check can consume real image and
conflict reports without loading another NPU context.

`partition_program_requests()` forms canonical unions of distinct stage requests,
not shapes or layers. It removes proposals whose stage coverage is already
provided by a better candidate, then calls the native chooser. Exact conflicts
remain available as boundary evidence. Equal-cost verified programs avoid
unnecessary compilation. Request generation has no forward/backward/dW cases.

The unions number 2^fragments, so `program_coordination::choose` bounds what it
compiles. An earlier top-down search compiled the largest unbuilt unions first
and needed 147 images for lab04's output head. Now:
- The whole union builds first. One build suffices when everything fits.
- Code, core data and memory-tile data grow with capabilities. An unbuilt
  superset of a rejected union is rejected with the subset's evidence, which
  also serves as its split proof.
- Built images that reach two switches (the minimum without one image) end the
  search.
- Otherwise greedy maximal runs over forced blocks (stages joined by a
  forbidden cut) start at every block. Each chain's first unknown union is
  compiled, all chains in parallel. A rejected block makes the plan infeasible.
- The switch DP then runs over built images only.

The training executor now carries typed stream descriptors: family, key,
unchanged build arguments and fixed-size window selector values. The compiler
and native resolver read the same mode/attachment rules exported by
`engine_catalogue.py`. Requirements come from each emitted stream, including
copy, phase and pool pre-runs, not the graph stage's Conv/Epi label. dW and
optimizer entries retain their own family build arguments.

`_C.record_program_streams()` records this ordered schedule beside the existing
submission fingerprints. It copies native data only during execution. Python
objects and cold request dictionaries are made after taking the records out of
the log, outside graph/runtime locks. Recording is off by default.
`partition_lowered_streams()` validates those requests against the compiler
catalogue and sends the whole observed schedule to the native chooser. A host
flush stays a submission boundary, not a mandatory program switch.
`tests/run_lowered_programs.py` checks real zoo streams and cold proposals.
The verified steady-step traces contain 398 streams for ResNet18, 101 for
VGG11, 51 for U-Net, 46 for the autoencoder and 145 for StyleNet. Each stream's
selectors agree with its build arguments. Full regression and quick_check pass.
All five losses and numerical bindings match the baseline in this run. This
passing run does not close the intermittent multi-model drift recorded above.

Active image selection and execution still use the existing fixed-profile
path. Moving cold build/result transport and loading into graph execution,
then running selected streams at their final ABI, remains integration work.
No Python callback under the lazy-graph lock is permitted as a shortcut.

Verification covers actual ready and rejected compiler manifests, cyclic native
selection, cold whole-step build proposals and cached rejection without another
compile. All 19 managed build checks pass. Existing cached instructions and core
resources remain exact. Full regression and quick_check pass. The original
five-model exact-loss check recorded the pre-fix `style_net` drift. All
five models retain exact numerical submission bindings.

### Native cold-result transport

`program_outcome.py` owns source/request-bound resource validation for both the
planner and compiler entry point. The catalogue compiler publishes
`program.outcome` only after checking a ready image or a persisted verified
conflict. Missing and half-published images have no ready transport. Concurrent
warm lowerings use owned temporary files and atomic replacement.

The versioned little-endian transport is bounded to 16 KiB. It includes source
and request identities, the exact canonical request bytes, sorted engine
capabilities, and either the final static identity plus all 32 code/data/stack
observations or a typed resource overflow. Version 2 adds capabilities for
native cache discovery. The coordinator re-encodes those capabilities through
the catalogue and checks exact agreement with the canonical request. `program_outcome.h` checks lengths, identities, capacities, unique core
coordinates and agreement with image publication. Unknown versions, truncated
or trailing bytes and malformed results fail rather than create a program cut.
The image path comes from its cache directory, never from transport data.

This lets the native loader read checked compiler facts without adding a JSON
library or invoking Python under graph/runtime locks. The pybind reader tests
the same pure decoder that native graph loading will use. Graph integration of cold jobs, active whole-step selection and the generic
executor/scheduler replacements remain open. The fixed-profile compatibility path is not the final architecture.

Verification covers real ready images, code overflows and measured final-link
data overflows through the native loader. The cross-language tests reject
foreign requests, malformed lengths, duplicate cores, invented capacities and
inconsistent publication. All 20 managed build checks, mixed-engine numerics,
full regression, six-step ResNet18 and quick_check pass. That verification predates the
prologue ownership correction and its exact five-model check.

### Native cold coordination

`program_coordination.h` lowers the actual typed streams to canonical requests,
forms unions of distinct requirements, prunes dominated coverage and calls the
cyclic chooser. It reads source-bound native outcomes directly. A cache header
supplies only a lookup key, never executable facts. Selected results must pass
the complete decoder and image-publication checks.

Known compatible images can contain extra engines. A later submission can
reuse one at equal switch cost without rebuilding a smaller image. A larger
rejected image does not prove that a smaller composition fails. Each ready
boundary still needs a verified conflict of its exact union or of a union
inside it. A missing union becomes another build proposal, not an invented cut. Build work carries a real
emitted stream's family and shape arguments plus the selected canonical request.
New registered image families do not need native coordinator cases.

The pybind entry point tests this native service. The compiler service is described below. The active graph caller, generic
executor and unified scheduling are still open.
The Python coordinator is an equivalence reference during migration, not a
second permanent policy. Kernel/context and in-flight instruction ownership
must be preserved when active loading switches.

### Forward prerequisite lowering

Forward `lower()` creates both main streams and phase/pool prerequisite streams
before this submission loads a program. `load_programs()` only obtains compatibility
programs. `run_prerequisites()` then binds and executes prerequisites before the
main submission. This separates numerical lowering from loading and dispatch,
without changing stream keys, bindings or execution order.

TODO(B5): the compatibility `phase+pool` assignment remains until whole-step
selection consumes the lowered schedule. Shapes and actual prerequisite
selectors must drive that choice, not a containing Conv label. Metadata-only
whole-graph lowering, term-based stages, unified scheduling and safe context
retirement still remain integration work. No active program selector changed.

Verification: full native regression, six-step ResNet18 and quick_check pass.
A fresh four-step five-model run keeps exact baseline losses and numerical
bindings, with unchanged typed streams and native cold coordination. Offline
checks retain only the two known missing-pytest imports. The existing U-Net
fallback remains. This check predates the prologue ownership correction.

### Prologue store ownership

The window prologue writes only its acquired A frame. B slot zero follows that
frame and DMA may refill B while the core still transforms A using B slot one.
Every A base and channel-block stride is 32-byte aligned, as are the even row
offsets used by the prologue. Keep that alignment explicit in vector stores.

In the pinned mlir-aie 1.3.4 API, a 256-bit unaligned store preserves and writes
the next 32 bytes even at an aligned address. A 16-byte alignment hint therefore
allowed the final A store to restore an old coefficient prefix over a prefetched
B frame. The captured bad gradient matches the previous channel chunk's first
32 scale bytes exactly. A cached standalone sum also reproduced the error
without PyTorch, graph replay, dW or Adam. A true 32-byte hint avoids the
preserving stores without a guard buffer, host pass or changed arithmetic.
The compile-time even-window assertion protects the channel-block stride.

`tests/sum_buffer_hw.cpp` checks this ownership contract with distinct integer
coefficient tags, immutable inputs and two joined stages over three replays.
Build its host probe with `tests/build_sum_buffer_hw.py OUTPUT`, then run
`tests/run_sum_buffer_hw.py OUTPUT CACHE...` against prebuilt legacy/shared
caches. It never compiles an NPU key during a test. The fixture needs the
`g15_w38_c2_s2x128-2x128_p_a2` stream and its `coef+epilogue` image.

### Catalogue stage handlers

Forward stream lowering, host-object setup and result publication dispatch
through registered stage handlers selected by `stage_handlers.fwd`. Each
handler owns those phases for its engine or fragment role. Shape and tap
variants reuse the existing numerical methods in unchanged order. The native
loader rejects unknown, missing or wrong-kind handlers before replacing the
live catalogue. Chain stages retain stable registry pointers, not per-step
callback allocations or Python objects.

Forward handlers now also own primary declarations, allocation, normal source
preparation and normal buffer bindings. Prerequisite preparation/binding,
remaining prerequisite controllers, legacy matching policies and optimizer
scheduling still need to move to the common stage protocol. This is not a unified executor. Whole-step program
selection remains inactive. No numerical kernel or stream-cache source changes.

The handler gate checks captured-plan equivalence, registry validation, full
regression and exact five-model losses, streams and numerical bindings. Binding
equivalence alone does not establish numerical correctness.

### Retained gradient decomposition

The planner decomposes an activation gradient once into ordered term reads
and add origins. Dense dX and prerequisite terms retain their original
reader/operand, as finished terms already do. Catalogue form keys sort a copy
of the term kinds, never the execution reads. The source-form matcher
consumes this same decomposition. `gradient_reads` and `gradient_adds` in the
pure plan report expose those origins for equivalence and dependency checks.

The Grad enum is retired, but Kind and source-form matching remain. A failed speculative match still resets
its legacy form label. Retained origins survive independently, without changing
that fallback or placement policy. Selected primitive inputs are now retained
separately at matching, as described below. They drive input projection, while
prerequisite controllers still need full operand recipes.

Verification preserves every old plan-report field on the five captured zoo
graphs. Nested and in-place-add origin tests, full native regression, six-step
ResNet18, quick_check and retained-trace native coordination pass. Offline
discovery passes 156 of 158 tests, with the two known missing-pytest imports.
This metadata increment did not itself clear the pre-fix StyleNet failures.

### Pooled device-view ownership

`packed_buffer.h` owns common packed-buffer metadata and cached sub-BOs.
`device_view` retains the pooled parent as well as its native sub-BO. An XRT
sub-BO keeps device storage alive, but does not keep our parent object out of
the reuse pool. F/D layout changes and expired parameter state must therefore
not recycle a buffer while an executor still holds one of its views.

A compiled CPU regression covers live and nested views, last-strong-reference
pool return, weak handles, cached sub-BO release and invalid extents. The
old production constructor independently reproduced parent reuse changing a
saved view from 0x42 to 0x19. No live-view replacement occurred in the
instrumented five-model trace. Its exact losses/bindings do not establish a
StyleNet fix or clear any parked increment. Temporary diagnostics were removed
before final verification. The diagnostic-free native build passed the compiled
ownership tests, host-view regression, full hardware/lazy regression, six-step
ResNet18, quick_check and native coordination over retained five-model traces.
Offline discovery ran 158 tests: 156 passed, with only the two known missing
pytest imports failing. The later prologue ownership correction addresses the reproduced StyleNet cause.

### Program-context ownership foundation

`program_kernel.h` caches an owned context by image, source, request and final
static ABI. A dispatch retains a shared lease through completion. Idle
retirement closes only entries held by the cache alone. Concurrent callers
share a load, failed loads are not cached, and a lease remains valid after its
cache is destroyed. CPU-only tests check those lifetime contracts.

`instruction_binding.h` supplies the existing DDR relocation logic to the
native submission service and the context-lifetime probe. It preserves missing
argument behavior and checked 256-MiB virtual buffer regions.

The hardware probe uses a DMA-only fold stream from a measured generic image.
It retains data BOs and one uploaded instruction BO across context retirement,
reloads the image and repeats without repatching or rewriting instructions.
This must pass before runtime migration can retire compatibility contexts.

The foundation alone did not migrate production holders. The production leases
below now cover window/dW/Adam/submission execution. TODO(B5): verify actual
capacity failure reporting and add safe idle reclamation under pressure before
activating arbitrary generic images alongside compatibility images. Older
GEMM/full-frame/region holders still follow their own lifetime rules. Do not
invent a context limit or add a new environment switch.

Verified with installed XRT 2.21.75: the fold result and untouched padding are
exact before and after three context retire/reload cycles, retaining the same
device addresses and once-uploaded instruction BO. Native full regression,
six-step ResNet18, quick_check and fresh four-step five-model loss/binding/
stream equivalence pass. Offline checks have 155 passes and the same two
missing-pytest imports. The later prologue ownership section records the pre-fix StyleNet cause.

### Production context leases

Window, dW, Adam and shared submissions now retain image identities instead
of raw context pointers. They acquire physical leases through instruction
allocation and dispatch completion. Escaping asynchronous materializations
keep their lease in the completion object until every run ends. Window and
weight-update metadata caches use image identity, not a reused kernel address.
Instruction replay checks that same image contract, independent of a reload.

Compatibility is an explicit contract variant, never invented cold-result
source/request/ABI values. The native `retire_idle_program_contexts` operation
releases only unleased entries. A timed-out poisoned device cannot use it.
`run_program_contexts.py` compares untouched and forcibly retired execution in
serial per-op and graph-mode processes, including optimizer state and replay.

Verification on the corrected prologue keeps exact six-step losses and
model/optimizer state in per-op and graph modes (12 and 22 retired contexts,
9 graph replays), including retirement before backward and after the optimizer.
The standalone three-reload proof, full native regression and unchanged strict
five-model loss/binding/stream gate pass. The retirement check is registered in
quick_check, and that updated list passes too.

TODO(B5): older GEMM/full-frame/region holders still have their own lifetime
rules and do not join this cache.
Automatic capacity-pressure recovery and active whole-step image selection
remain unfinished. No guessed firmware limit or new runtime switch is added.
The B4 parameter hazards and B2/B3 term/handler work remain open.

### Planned deferred batch starts

The pure step plan owns after-node batch-start actions. Lowerings declare
`deferred_batch`, and executors declare `consumes_batches`. A non-consuming
flush starts each batch after its last producer. A submission that consumes
the batch owns its execution instead. Runtime handlers supply the effect,
without another operator-schema scan or `plan_wu` scheduling policy.

The plan report includes `batch_starts` as engine ids and graph sequence
numbers. `run_step_planner.py` checks backward-only flushes, host tails,
consuming submissions and changed catalogue metadata. Unknown runtime handlers
are rejected at catalogue loading.

This preserves current dW-after-last-dX ordering. Deferred jobs remain execution
details. TODO(B4): move per-parameter optimizer dependencies, mutation,
accumulation, clipping and host-read deadlines into the same schedule and
retire the separate optimizer hook as a scheduling authority. The learned
per-op K policy remains until C1 retires that compatibility path. Batch actions do not choose programs. Whole-step program selection remains
unfinished.
This batch-action increment alone did not clear the then-parked runtime gates.

Verification: the catalogue-driven scheduling checks, full native regression,
six-step ResNet18 and quick_check pass. A fresh four-step five-model run has
exact baseline losses, numerical bindings and stream counts. Native cold
coordination also passes. Offline checks have 153 passes and the same two
missing-pytest imports. This successful run does not close the earlier
intermittent StyleNet failures or clear either parked WIP.

### Host row-cache identity

The chain's host row cache keys packed data by the existing tensor content/view
tag, source storage identity, dtype and destination row geometry. Different
whole zero-offset views of one storage can have different channel widths and
must not share a packed row layout. A weak source-storage handle rejects an
expired source without extending tensor lifetime. Packing retains the existing host-materialization boundary. Cache lookup
must not resolve additional pending writers. Inference inputs use their allocation epoch
without requiring a TensorImpl version counter.

`tests/run_host_rows_cache.py` uses a 256-channel input and its 128-channel
prefix in one planned submission. Identity convolutions must sum to constant
0.625. The old storage-only cache instead returns 0.5..1.0 on replay. The test
also checks a source update and inference inputs. This is a confirmed cache
correctness defect, not proof of the cause of intermittent StyleNet drift.

The direct case, source update and inference-input check pass after repair.
Full native regression, six-step ResNet18 and quick_check pass. Offline checks
retain only the two known missing-pytest imports. Diagnostic tracing finds no
old-key collisions in the five-model zoo, so this is not the observed StyleNet
cause. Its strict loss failures remain recorded. Active selector changes and
the parked explicit-value/progress increments are not cleared by this repair.
The alias-view case is part of quick_check.

### Finished gradient source records

`gradient_sources.h` carries each finished gradient term as one record: its
reader node and operand, plus either an outside tensor or a producer-stage
channel slice. Outside means outside the current submission, not CPU placement.
Planner dependencies, fused-add bookkeeping and the executor's input list use
that record. The parallel `extras` / `extra_src` / `extra_c0` arrays are gone.

When a producer belongs to another submission, lowering keeps the original
tensor read and drops the stage-relative slice. That tensor already represents
the slice, so applying its offset again would be wrong. Stage zero is a valid
producer. `tests/test_gradient_sources.py` checks both cases without an NPU.

Verification: full native regression, six-step ResNet18 and quick_check pass.
Fresh four-step runs of all five zoo models keep exact baseline losses and
numerical bindings, unchanged streams and valid native coordination. Offline
checks have 152 passes and the same two missing-pytest import errors. The known
U-Net fallback remains. This check predates the prologue ownership correction.

Finished terms and selected dense/prerequisite-result inputs now retain their
source records through input projection. Prerequisite-producing computations,
generic handlers and the single B4 schedule remain open.

### Explicit row-value bindings

The corrected-prologue verification passes full native regression and the
unchanged strict five-model loss/binding/stream gate. Earlier uninstrumented
runs failed despite exact row-view resolution. Instrumentation masked the
later-proven coefficient-slot overwrite, so those passing diagnostics alone
were not sufficient to accept the migration.

Backward inputs name producer-stage rows, retained tensor rows or a
prerequisite-buffer value. There is no implicit `OwnRows` reference or
Grad-dependent lookup while binding. A merged buffer carries its block width,
while a split buffer can expose one contiguous multi-phase view. Prerequisite
values resolve after their handlers allocate them, before dispatch.

The value table refers to fixed per-stage buffer slots owned by the current
executor. It does not borrow an allocation that can disappear before completion.
Tensor-row values retain their owners. The four-class transposed-dX handler uses
an explicit buffer value too, but its control/weights are not generalized here.
Selected planner inputs now replace the composition adapter in input
projection. Prerequisite controllers still need complete operand recipes.

### Shared backward window inputs

The normal backward window path has one typed input list per stage. Stream
arguments, weight-object counts and buffer bindings consume the same list.
Each input names its rows, channel block, chunk count, row stride, dense or
identity weights and padding prologue. A four-phase upsample identity retains
four times the chunks and row stride. A lone identity source remains a source
list, not the lone-dense direct-input ABI.

`window_inputs.h` checks source order and the existing controller's class-wide
prologue contract. `tests/test_window_inputs.py` checks weight spans, source
order, phases and invalid layouts without an NPU.

Verification: a fresh four-step run of all five zoo models has exact baseline
losses and numerical buffer bindings. Typed stream counts and cold coordination
also match. Full native regression, six-step ResNet18 and quick_check pass.
Offline discovery has 151 passes and the same two missing-pytest imports.
The known U-Net wide three-source fallback remains unchanged. This passing
StyleNet run does not resolve its previously reproduced intermittent drift.

TODO(B2/B3): the list now comes from retained selected planner inputs, but
BatchNorm's coefficient/sum pair, Up pre-runs and the four-class transposed-dX
controller remain migration handlers. This is not the complete generic executor. Forward pre-run lowering and loading are separate, but whole-step graph
lowering and B4's single schedule, general engine coverage and compatibility
retirement remain open.

### Metadata-only row extents

`window_inputs::RowStorage` and `RowRead` describe BF16 row geometry and bounds
without a device handle or host pointer. `read_offset` chooses a byte offset
without allocating, reading data or flushing caches. It checks grid agreement,
channel blocking, margins and the complete requested span. Element-count
comparisons reject negative offsets and multiplication overflow before a byte
address is formed.

`output_rows` describes producer rows from grid, stride and declared byte
extent alone. `Grid::row_storage` can therefore describe a planned output
before allocation. Result publication uses that same description, including
narrow rows, blocked channels and wider max/index views, rather than rebuilding
its fields independently. Invalid output footprints reject before publication.

`Grid::row_offset` adapts existing published rows to that pure contract.
`Grid::npu_rows` still performs the device-read flush at the same successful
call sites. Separating a valid view from synchronizing it is required for
metadata-only lowering; it does not yet make `rows_operand` effect-free.
That helper may materialize composite values or synchronize segment sources.
Whole-step recipes must use planned producer layouts, not call those effectful
readers while selecting programs.

Forward output buffers are declared by `OutputBuffer` recipes before allocation.
A recipe records row geometry, the block footprint and its head/tail clear
ranges. Convolution, add and max/index output allocation consumes those exact
recipes, preserving existing allocation and flush order. Block-count, byte-size
and write-span checks run without creating a buffer. KxK boundary input geometry is now described separately from its host
transform. Auxiliary buffers, external source lookup and complete whole-graph
lowering remain work.

### Convolution input-transform geometry

`conv_input_geometry.h` selects the existing stem shift or square-kernel
im2col boundary transform and describes its effective input/weight shapes using
only metadata. Tap remapping and input preparation share its checked shift
geometry. The forward geometry phase no longer packs rows, builds transformed
weights or runs pending tensor writers. It plans output storage first, then
`prepare_transforms` performs the existing data work in the same transform order.
Prepared shapes must match their declared plan before source binding.

This preserves the existing 64-channel stem transform limit and im2col fallback.
The host boundary transforms remain coverage work, not a permanent CPU-placement
choice. Source lookup, including lazy composite materialization, is still an
effectful preparation phase. Do not mistake this geometry separation for active
whole-step selection or a complete metadata-only source plan.

### Forward metadata preparation at a flush

Before running any node of a planned flush, the graph caller prepares every
forward chain's geometry and primary output declarations with no runtime.
This happens outside the replay-plan map lock and after acquiring the active
replay-arena guard. No pending writer, input pack or image load runs in that
phase. The executor receives its runtime only at the chain's execution point.

Prepared executors refer to this flush's stable chains and node order. Each is
consumed and destroyed immediately after its submission, before a backward
chain at the same node can run. Keeping completed executors until flush end
would retain buffers and change replay/pool lifetimes. Metadata failures leave
that chain on its existing per-op path.

This is the production entry point for forward metadata, not the complete B5
selector. External source recipes, backward prerequisites and optimizer/state
work must join the same lowered schedule before choosing compiled programs.
The current execution-side source preparation still has effects.

### Logical forward row values

Forward metadata now declares each internal row producer and its layout before
allocating buffers. BatchNorm/activation views retain that producer, row stride
and block count. Their transform is explicit: identity, coefficient-stage input
or activation. The coefficient stage already folds its sole consumer's
activation, so that view keeps the coefficient reference rather than applying
the activation twice.

Input declarations distinguish graph arguments, prepared boundary transforms
and internal row values. Execution resolves an internal value to its producer's
allocated slot and the declared block offsets, without rediscovering its stage
kind or inspecting attached runtime rows. Pool values retain their wider
max/index stride and one contiguous block. Unsupported view compositions stay
unresolved and cannot be bound as a different producer.

Graph arguments are still explicit unresolved boundary reads. Their lazy
segments, composite materialization and host packs remain effectful source
preparation. Phase/pool/cat prerequisites and backward inputs still need their
full recipes. The legacy forward adapter builds these value declarations until
all prepare/bind phases join the catalogue handler protocol. This is not yet
complete whole-step source lowering or active program selection.

### Selected backward input recipes

`backward_stage.h` holds the submission-local backward stage model and its
pure input projection. Each selected input record declares dense stage reads,
identity reads from stage rows or named tensor slots, merge/upsample prerequisite
results, or the separate transposed split controller. Tensor reads retain the
original reader/operand. A decomposed gradient also retains its root read,
because a fallback can consume the finished sum rather than execute its leaves.

The executor allocates stable row-value slots from these declarations before
preparation. Primary gradients and finished terms fill their named slots at the
existing materialization points. Input lowering consumes the recipe, not
`Grad` predicates. Dense-before-identity order, read widths, phase multipliers
and padding-prologue policy remain explicit and unchanged.

Input projection no longer reconstructs a composition from `Grad`. The
remaining prerequisite controllers still use legacy fields and need full
operand recipes. Primary backward geometry is planned early, but external
source preparation remains effectful. B4 parameter state/hazards and active B5
execution remain unfinished.

### Backward metadata preparation at a flush

The same early preparation boundary now covers backward geometry and primary
output storage. It reads recorded tensor dimensions and selected input recipes,
without a runtime, published rows, mask reads or gradient materialization. The
execution phase allocates outputs from these declarations at the original point
after mask/outside-gradient preparation. It resolves sources, runs prerequisite
controllers and publishes results in the existing order.

The backward executor refers to the flush's lazy-result map. That map outlives
all prepared backward executors. Execution consumes each executor inside its
prepare profiling scope and releases it before moving to the next graph node,
so metadata preparation does not retain completed device buffers.

Both directions now declare primary row geometry before node execution.
Auxiliary parameter/statistics buffers, masks, external source layouts and dW/optimizer
state still need complete recipes before the whole-step compiler can choose and
execute selected programs. The planner's Kind model, source-form matching and
remaining mutation/optimizer adapters are temporary. Selected inputs and retained
effects replace the former Grad policy.

### Optimizer state storage recipes

`adam_layout.h` describes the existing state chunks, F/D packing footprints,
scalar/staging storage and exact stream key/arguments without a `Param`, tensor,
BO or runtime. Phase sizes come from the existing native tap table, not a second
copied phase-order table. Dimensions, modes and arithmetic extents are checked.
The pure test compares the native recipes against the compiler's actual
`pack_rows` plans, including asymmetric channels and stride-two modes.

First-use state creation now computes one recipe before allocating S, then
consumes the same recipe for F, D and scalar/staging storage. Layout changes use
the same descriptor. Existing clear/flush order, retained views and epoch
invalidation remain unchanged. A missing state can therefore be described as
initialization work instead of being mistaken for no optimizer work.

This does not move state initialization or `note_*_layout` calls earlier in the
schedule. Doing that without parameter dependencies could invalidate packed
values still needed by earlier readers. B4 must add initialization, mutation,
accumulation/clipping and read-deadline recipes before retiring the remaining
per-op and deferred-job scheduling authority. The current storage recipe alone
does not complete that work or activate whole-step program selection.

### Planned optimizer parameter selection

The pure step plan now records each supported optimizer node's selected
parameter indices, including an explicit empty list. The report exposes them
as `optimizer_steps`. This selection comes from graph metadata, not from
whether runtime optimizer state or a deferred dW job already exists.

A planned flush copies that selection onto its optimizer node. The existing
runtime consumes it through the node's explicit optimizer invocation and
cannot add unselected parameters. Runtime tensor eligibility and stream
readiness remain validation/execution checks. Supported per-op optimizers build
their own one-node plan through the same selector. Flush preparation clears
stale node selections before applying the current captured plan.

The declared node handler executes the joined dW/step and remaining host
fallback. The hook constructs one-node plans for supported per-op optimizers.
Initialization,
per-parameter mutation/accumulation/clipping/read deadlines and remaining
per-op/deferred authority remain B4 work. Fixed program selection and
metadata-only full-source lowering remain B5 work. This handoff
makes parameter selection plan-owned without moving existing mutation points
or claiming the optimizer schedule is complete.

### dW shape and pass-description boundary

The dW runtime now separates three steps: static `geometry` validates tensor
metadata and describes its effective grid/channel passes, `prepare_row_inputs`
resolves currently published input/gradient rows, and static `describe_passes`
creates exact stream keys/arguments from the declared strides. The old `plan`
entry point is only the execution shell over those steps.

Geometry and pass rendering require no runtime instance, registered deferred
job or optimizer state. Source preparation can still run pending values and is
explicitly not a metadata query. The whole-step lowerer must provide declared
producer layouts instead of calling that preparation step before producers
run. Transformed 1x1/KxK/4x4/transposed dW still needs its effective-operand
recipes. This separation preserves all existing shapes, pass order and keys,
not a new coverage or program-selection claim.

### Retained selected backward inputs

A matched gradient form now retains its selected primitive inputs in the pure
plan: dense stage rows, finished tensor reads, stage-row views or prerequisite
results. Selection writes these records while it resolves the graph. It does
not convert `Grad` into a second composition enum during executor preparation.
Original gradient leaves and add origins remain separate provenance, because a
fallback can read a finished root instead of recomputing those leaves.

Submission conversion localizes selected stage references once and rejects a
missing local producer. Input projection consumes these records, then appends
retained finished terms in their existing order. Dense padding policy is
selected with its producer. Identity padding and consumer-versus-producer row
widths preserve the current ABI. Synthetic coefficient readers and bare skip
sums/dX stages declare inputs too, without assuming an activation-gradient root.

Dense input records also retain their gradient/input/weight tensor reads and
output channel slice. Normal dX metadata reads its dimensions from these
operands. Weight preparation uses the declared weight and slice for both NPU
packed views and host packing. It no longer reads the legacy stage's `conv`
or `c0` fields. Mutation and synchronization remain at their original points.
Submission localization changes producer-stage indices, not graph reads or
channel offsets. Projection rejects invalid reads, unaligned slices and more
than one dense matrix, which the current window weight controller cannot pack.

The planner retains source-form predicates and its Kind model, but no Grad enum.
The old `grad` report text is compatibility data only. Result effects use a retained recipe.
Source/weight phases, masks and outside-gradient preparation use selected
operand recipes, and result publication consumes the plan described below. Those phases must migrate to complete
operand/prerequisite recipes before the enum or separate controllers can
retire. This increment removes source reconstruction from input projection,
not all backward composition cases or the whole-step scheduling gap.

### Selected pool-backward prerequisite

The selected merged-input declaration distinguishes a pool-backward producer
from a phase-dX result. Pool metadata retains its gradient, original input and
saved-index reads plus kernel size. The current pool predicate admits 2x2 and
3x3 kernels. Projection validates that declaration without a runtime.

Pool channel geometry, source preparation and select/merge stream construction
consume this recipe instead of dispatching on `FromPool`. The 3x3 phase-sum
choice is declared with primary output metadata. Existing preparation,
allocation, synchronization and select/merge ordering remain unchanged.

Pool result effects are declared by the planner's temporary policy adapter.
The planner's legacy dependency rules still use compatibility fields. Phase-dX operands now use the recipe described below.
Upsample and transposed operands now use the recipes below. These
source recipes do not yet describe every auxiliary buffer or provide complete
metadata-only whole-step lowering.

### Selected phase-dX prerequisite

Phase-dX records now retain primary gradient/input/weight reads, kernel size
and an optional 1x1 shortcut's operands. The planner selects these records with
the existing catalogue form. Input projection validates 3x3/4x4 primary modes,
3x3 plus shortcut, whole-output channel coverage and the current single-merge
controller contract. Default unset reads reject instead of naming graph node 0.

Phase geometry, source preparation, tap-class choice, shortcut stream geometry
and weight-object preparation consume that record. The optimizer's packed
layout notification remains at the original use point. Four phase convolutions
still precede the merge, with unchanged block order, allocation and sync order.
Neither graph reads nor channel offsets are submission-local stage indices.

The source and weight phases no longer dispatch on `FromDx2`. Result
effects are declared by the planner's temporary policy adapter. Planner
dependency rules still use legacy fields. Common handlers, auxiliary extents
and whole-step selection remain unfinished. This is not a new numerical implementation or a claim that
the complete prerequisite schedule is metadata-only.

### Selected transposed-dX split

The transposed split declaration now carries gradient/input/weight reads.
Geometry, source preparation, split bindings and four-class weight preparation
consume those operands. The selected split replaces `FromDxT` dispatch in these
execution phases. Projection rejects missing reads and channel slices, which
the current transposed controller cannot execute.

The split and class-1..4 convolution keep their existing stream, allocation and
synchronization order. This is the same 4x4 transposed-dX computation, not a
new kernel. Its result policy is now a pure-plan declaration. Common handlers,
complete auxiliary declarations, unified scheduling and active whole-step
program selection remain unfinished.

### Selected upsample-backward source

Upsample backward records distinguish a computed dX from a finished tensor
read. A computed dX retains its gradient/input/weight reads and channel slice.
A finished read already contains that slice, so it has no second channel offset
to apply. Both the standalone upsample-reduction stage and a split prerequisite
feeding an epilogue use the same source declaration.

Geometry, source preparation, stream construction, weights and bindings consume
this distinction instead of `dx_rows`, `conv`, `c0` or `FromUp`. Standalone
reductions keep their per-output-block split/sum controller. Finished rows are
still resolved only at execution, after their producer has run. The existing
allocation, pack, sync and stream order is unchanged.

The backward geometry phase no longer reconstructs dX operand reads from Grad.
Lazy results are now declared by the pure plan. Planner hazard rules still
need migration. Masks and outside-gradient preparation use the declarations
below. All auxiliary extents and external row strides are
not yet available before effects. These recipes therefore do not complete the
generic executor, unified optimizer schedule or active whole-step selection.

### Planned backward masks and primary reads

Epilogue mask declarations name a tensor read and one operation: ReLU,
LeakyReLU with its slope, or a linear coefficient-only pass. Matching retains
that declaration through speculative resets and finished-gradient fallbacks.
Submission conversion rejects a missing epilogue mask. Mask preparation reads
this data rather than rediscovering the operator schema or checking `FromEpi`.

Primary-gradient preparation follows the input plan's declared tensor slot.
An extras-only stage has no primary slot. The executor no longer carries a
separate `extras_only` flag or dispatches these reads through `FromOutside`.
Materialization and mask/gradient ordering stay at their existing execution
points. No mask tensor is resolved during pure planning.

`Grad` no longer exists in the planner or runtime. Its old report label does
not control reads, admission or execution. Kind and source-form predicates remain.
Common handler/model unification, complete hazard recipes, full
auxiliary/source-layout metadata, B4 scheduling authority and active B5
selection remain unfinished.

### Plan-owned backward result effects

Source selection retains each backward stage's publication mode and lazy
result recipe. Placement composes the ordered actions before checking where
the stage can run. Publication distinguishes no
node, adopted dX rows, ordinary rows, epilogue rows with channel statistics and
BatchNorm results. Lazy actions name graph nodes and their deferred behavior.
The plan report exposes these as each backward stage's `result` field.

Execution applies those actions, then publishes rows in the same stage order.
It no longer reconstructs result behavior from `Grad`. `BackwardStage` therefore
has no `Grad`, `conv`, `conv2`, `up`, `add`, `padd`, `c0`, `dx_rows`, `dz`, `skip`
or `sum_adds` fields. Tensor-slot declarations also decide whether extra
materialization is needed. Graph result-node identities are not localized as
producer-stage indices.

`backward_results::compose` reads the retained source recipe and input/add
origins, not legacy composition flags. TODO(B2/B4): feed those explicit effects
into complete mutation/host-read hazard analysis and retire the remaining
matching/dependency adapters. Execution has one result authority. It does not complete the
whole-step schedule, optimizer initialization/hazards or active program choice.

### Handler-owned forward declarations and allocation

The catalogue-selected forward handlers now own output declaration, allocation
and normal input arity as well as lowering, host setup and result publication.
Their metadata callbacks declare primary rows or coefficient/activation views
in stage order with no runtime. The common controller then declares source
references from those values. It no longer switches on stage kinds to build
output storage, affine views, allocation policy or input counts.

Allocation remains in the execution phase. Each callback consumes its declared
recipe, then the common loop allocates that stage's statistics buffers. Pool
prefix/tail flush ordering remains distinct and unchanged. Metadata handlers
must not load images, resolve pending values or allocate device buffers.

The handlers also prepare normal sources and bind primary window inputs and
outputs. The convolution handler prepares cat/upsample parts before ordinary
sources. The sum handler validates its source row widths. Both consume the
existing logical source declarations. Preparation remains effectful and runs
only at the submission's execution point, not during metadata declaration.

The common controller preserves the original phase order: normal bindings,
split bindings, max-pool objects/bindings, transposed phases, merged parts and
coefficient destinations. Prerequisite preparation/binding, coefficient
consumer slots, geometry predicates and backward variants still need migration.
These handlers are a migrated family, not completion of B2/B3 or active
whole-step selection.

### Catalogue-selected backward phase handlers

`stage_handlers.bwd` names native handlers for epilogue windows, backward
coefficients, gradient sums, plain dX and upsample reduction. Each handler owns
primary output declaration, mask/saved-row preparation, normal stream lowering,
host objects and normal bindings. A registered capability states whether its
window carries an epilogue. The backward executor no longer switches on its
legacy stage kind for these phases.

The native loader validates both forward and backward handler maps before
publishing the catalogue. Missing, unknown, wrong-kind and foreign-family
handlers reject. Python validation requires complete kind coverage and nonempty
names for both maps. Logical backward records keep catalogue IDs. Their runtime
owner resolves them once into a stable pointer table, not callback allocations.
The pure header does not name the executor's anonymous-namespace types. This
catalogue module is not a compiler input.

Prerequisite recipes still determine their ordered phase/pool/split pre-runs.
Handlers preserve the previous declaration, allocation, stream and binding
order. Publication continues to consume the pure result plan. Separate
forward/backward owners, remaining forward geometry/binding adapters, complete
metadata-only source/auxiliary layouts and whole-step scheduling/selection still
need migration. These are handler families, not the final unified executor.

### Prepared row-value slots

Tensor and prerequisite inputs both refer to stable producer-owned slots through
`window_inputs::ValueSlot`. Declaring an input does not allocate rows or retain
an old allocation. Binding reads the current slot after preparation and rejects
an unbound value before accessing its rows. The factory accepts only lvalue
slots, not temporary shared pointers. A slot must outlive its declaration and
must not move while a declaration exists.

The executor's outside-row slots and completed extra-row vectors stay stable
through dispatch. This removes a tensor-value snapshot from the input table;
geometry and selected input composition are now declared before preparation.
Source-specific geometry and the planner's remaining compatibility policies
still need the metadata-only whole-step lowering described above. Pure tests cover delayed allocation,
replacement without retaining an old owner, reset and temporary rejection.

### Declared backward auxiliary rows

Backward metadata now declares row-buffer extents for pool selects/phase
outputs, phase-dX outputs, transposed splits and upsample splits/dX outputs.
The declarations distinguish these layouts as separate variants. Merged and
dX outputs reuse the checked primary-output recipes, including their clear
ranges. Raw BF16 extents use checked row/channel multiplication.

Half/full prerequisite grids and computed upsample widths are described before
any node runs. Existing full-grid and split-size admission checks run there
too, before materialization. They reject the same unsupported geometry earlier,
not new shapes or a new CPU-placement policy.

Preparation and host-object methods consume those declarations at their old
allocation points. Parameter objects, masks, statistics and external row
strides still need complete recipes. This is auxiliary row storage planning,
not a complete effect-free stream schedule or active program selection.

### Declared forward prerequisite rows

Forward metadata now describes transposed phase-output extents, stride-2 split
storage and fallback phase storage/read geometry. The original shape rule
selects split versus phase in this declaration. Effectful source preparation
validates that selected input, rather than reselecting the storage layout.
Half/full prerequisite grids are available with primary metadata.

Runtime allocation consumes those extents at the old points. Shared-input
phase reuse, per-phase/per-block order and tail-clear/flush ordering stay
unchanged. No producer is materialized to obtain these declarations.

Cat/upsample composite parts still need logical-value propagation before their
merge outputs can be declared. Source strides, masks/statistics and parameter
objects are not all metadata-only yet. Complete transformed dW operands and B4
state/hazard ownership also remain prerequisites for active whole-step selection.

### Retained graph read and write provenance

`step_graph.h` owns the pure graph model and its dataflow trace. Every read
retains an argument/list path, complete tensor view and optional writer node.
Writes distinguish arguments, fresh outputs and aliased outputs. An aliased
output records the written argument view, not an invented returned-output
layout. Multiple views or outputs can share a storage ID without losing their
individual metadata or write origins.

The planner computes this trace once, reuses it while rejecting dropped-stage
placements and retains it in the final plan. Existing producer/hazard queries
consume that same trace. Their conservative storage-based placement policy is
unchanged. The plan report adds `value_reads` for inspecting provenance.

Storage IDs belong to the captured graph. They are not physical BO addresses.
New value lowering must resolve the retained argument/list identity and writer
version, not build another storage-only cache. The trace owns metadata only and
retains no tensor, virtual value or device allocation.

This is the input to global producer/consumer layout propagation, not that
propagation's completion. Cat/composite lowering, exact future source strides,
transformed dW operands and complete B4 mutation/read hazards remain open. No
runtime producer is inspected or materialized while building this trace.

### Catalogue-driven composite part declarations

`value_views` declares logical channel-concat and exact nearest-2x rules. The
native loader checks rule kinds, fields and argument indices before publishing
the catalogue. A compatible op name can reuse a rule without another planner
branch. These are logical views, not guessed engine/program requirements.

For selected convolution inputs, the pure projector follows retained graph
reads through those views. Each part keeps its source read, logical channels
and resize factor. Shape checks bound expansion by the consumer's channel
extent. It does not flatten a sliced composite output as if it were whole.
The report exposes `value_parts`, including unsupported projection reasons.

A forward stage's unambiguous primary output has fixed single-value part
cardinality. When every leaf has that declaration, source preparation consumes the declared channel
geometry and checks the actual resolved segment count/factors. Affine payloads,
row buffers and ownership still resolve at their existing effectful points.
No physical source or coefficient value is invented by the projector.

Boundary/opaque leaves remain explicit. Ready external part geometry now uses
the raw snapshot described below. TODO(B3/B5): declare remaining lazy view
operations and future opaque producers, then replace the compatibility
segment-expansion binder. Never use tensor-level `virtual_value_peek`,
`virtual_value_of` or `consumable_value_of` to inspect a future producer. Even
the peek wrapper reaches `allocation_from_tensor`'s deferred-storage resolver.

Current row strides and cat/upsample merge-output layouts are not yet fully
propagated globally. Host materialization/lifetimes, transformed dW operands,
B4 mutation/read hazards and active whole-step selection remain open. The
existing compatibility binder is migration scaffolding, not the final design.

### Ready boundary part geometry

Metadata can expand a boundary part only when its read has no producer in the
current graph. The resolver never asks for a future opaque producer's value.
It snapshots ready tensor/list leaves with the raw `xdna_allocation_of` accessor
and the sidecar mutex, not tensor lookup helpers. Pending graph markers, host
jobs, dX jobs, opaque composites, changed epochs and mismatched views remain
unresolved. The snapshot stores only channel counts and resize factors.

Raw tensors and row-backed tensors declare one part. Existing segment values
declare their checked source geometry. Parent resize factors compose without
clamping. Runtime still resolves physical rows and affine payloads at the old
points, and checks the declared geometry there. No allocation owner or tensor
is retained by the metadata plan.

`lazy_graph_boundary_source_snapshots` in allocator diagnostics counts successful
ready-source snapshots. The model-zoo lowered-stream test requires this path on
StyleNet's boundary image input. Pure tests prove that stage and future-opaque
sources do not invoke the boundary callback, and reject missing, mismatched or
overflowing expansions. Row strides, future opaque formats, full source-layout
propagation, transformed dW and B4 hazards remain unfinished.

### Transformed dW operand declarations

`dw_operand_geometry.h` describes effective activation, gradient and 3x3 weight
shapes before phase or image transforms run. It represents center-tap, phase00,
image columns, four phase channels and transposed phase channels as typed
operations. The existing execution shell consumes those shapes and validates
its prepared operands before allocating the dummy 3x3 weight. Source data work,
pending result remapping and bias reduction keep their original order.

A column transform also describes a reusable 64-channel stem alternative when
that layout can exist. Availability still resolves at the existing publisher
lookup point. A future whole-step caller must connect it to the declared
forward publisher, not inspect a future stem tag or infer no work from an
absent job. This is shape description, not completed early dW scheduling.

The old host phase/image transforms and result remap remain D3 coverage work.
Source row strides, bounded saved-value lifetimes, state initialization/hazards,
active whole-step selection and the shared executor are still unfinished.

### Plan-owned transformed dW operands

The existing convolution-backward catalogue predicate retains requested
transformed dW operands on the pure plan, even when dX placement drops or no
optimizer state exists. `dw_operands` reports their exact tensor reads, original
geometry request and effective alternatives. The runtime copies declarations
onto their `DeferredNode` before execution, without reading source data.

The dW adapter consumes the current node's declaration only when its original
shapes/stride/padding/transpose request matches. Its recursive base-3x3 call
cannot reuse the outer transform. Per-op execution without a declaration uses
the same pure shape core until C1 unifies that path. The allocator diagnostic
`lazy_graph_dw_operand_uses` and autoencoder gate verify real consumption.

This metadata does not schedule jobs or prove stream readiness. Row strides,
producer-backed stem selection, bounded saved-value lifetime and B4 mutation,
initialization, accumulation, clipping and read deadlines still need integration.

### Common submission phase controller

Both window executor families use `execution_pipeline.h`: prepare data -> lower
-> load programs -> run external prerequisites -> host objects -> bind ->
dispatch -> results. A failed preparation/load/bind stops later phases. A
failed dispatch cannot publish results. Shared dispatch resets the prepare
profiler scope at the same point and keeps the original submission labels.
Backward copy/phase prerequisites already belong to its main joined stream,
so its external-prerequisite hook is empty, not a claim that no work exists.

Forward/backward still have specialized state classes and stage handler
families. Their lifecycle uses the common owner below. The phase controller
is not the complete executor or optimizer schedule. B4 authority, graph-global value lifetimes/layouts, active B5, C1 and
remaining engines still need migration.

### Common prepared-execution ownership

One prepared-event container owns forward and backward execution through the
common base interface. Stable executor contracts carry enable checks and the
unchanged metadata/prepare/submission labels. Shared preparation stays outside
the replay-map lock and after the active-arena guard.

Each executor owns its moved chain metadata, so stage and slot references do
not borrow a caller container. The executor itself never moves. The event map
preserves multiple submissions at one start, with forwards before backwards as
before. Each owner dies before the next submission, even when execution is
disabled. A running owner still dies inside its prepare profiler scope.
The lazy-result map outlives all prepared owners.

Pure tests cover duplicate events, null/disabled owners, move-consumption,
immediate destruction, future events and exception propagation. Specialized
family state/model adapters and weight-update ownership remain migration work.
This does not complete common stage lowering, bounded saved-value lifetimes,
B4 scheduling/hazards, active B5 or C1.

### Logical activation versus folded coefficient objects

Forward row values distinguish plain coefficients from activated coefficients.
Both use the same existing NPU coefficient object, but the activated value keeps
its slope and coefficient-stage reference. Creating it does not change the
unactivated BatchNorm value. Repeated activation is not silently overwritten.

`coefficient_stage` selects the existing physical binding for either value,
including stage zero. It does not apply activation again. This separates logical
meaning from one consumer's folded control payload before graph-global row
expressions are propagated. Global publication/ownership and physical source
strides still need integration.

### Graph-global row declarations and merge outputs

After local metadata preparation, both executor families export owner-free
primary row declarations. A second pass resolves composite outputs against the
complete table, before graph execution. Declarations name graph-global physical
producers and semantic coefficient/activation references, not local stage slots.
They describe a layout, not proof that a physical tensor still has that format.

Output roles are explicit. Source projection requires an unambiguous primary
write origin. Another same-shaped result is not assumed to be output zero.
Resolution checks the returned view, including offset, strides, dtype and
device. For self-view aliases, only an explicit handler result contract permits
using the argument's view. An alias marker alone is not sufficient. Unknown
alias layouts remain unresolved. Duplicate declarations become ambiguous rather than replacing
one writer with another. No output is inferred from storage identity alone.

A known upsample source can declare its merge `OutputBuffer` from row geometry.
The source row width can exceed logical channels, for example pool max/index
planes. Bounds checks cover the first and last block. At the old binding point,
matching row width/block count consumes that exact output plan, preserving buffer
allocation/clear/flush order. Existing source targets and affine payloads still
come from the original execution path.

Materialized, opaque, boundary-expanded and otherwise unmatched formats remain
explicit compatibility gaps. TODO(B3/B4): connect actual publications to bounded
saved-value lifetimes and finish source-format planning before retiring that
path. Do not treat conditional declarations as ready whole-step streams. The
`lazy_graph_merge_plans_used` diagnostic and U-Net gate prove real merge-plan
consumption, not NPU residency or pack removal. Active B5/C1/D/E remain open.

### Bounded composite-source snapshots

`scheduled_values.h` retains only requested publications until their final
planned consumer. Requirements contain no tensor or buffer. Publication happens
only after the actual producer node completes. Duplicate requests do not add
phantom uses, and duplicate publications cannot replace a version.

For declared composite inputs, runtime snapshots hold published NPU row buffer
owners and scalar row geometry, not source tensors or producing executors.
Capture uses raw allocation/sidecar metadata and rejects pending or unsupported
sources without waiting, synchronizing or running a callback. The original
virtual value is referenced weakly. Sources not yet published stay unresolved,
not absent work.

At the existing binding point, the live source admission query stays unchanged.
A matching publication must have the same owner, NPU buffer, base, strides,
strip/grid geometry and margin. Its saved rows then supply the actual DMA
targets. Existing keepers and flush order remain unchanged. Other formats stay
on the old path. Affine payloads still come from the compatible virtual value.
`lazy_graph_saved_source_bindings` and the U-Net gate verify real published-row
binding. TODO(B3/B4): finish all global source formats and their materialization,
mutation, state and deferred-dW lifetimes, then retire live discovery and the
compatibility binder. No new pack removal is claimed.

Consumer completion releases snapshots before the execution owner's normal
destruction, preserving its existing keepers and scope order. Disabled/failed
owners complete their uses too. Prepared owners outlive neither the store nor
its context. This does not keep every buffer until flush end or replace the
existing deferred-work schedule.

### Retained backward result effects

Source matching retains the publication and ordered lazy actions when it selects
actual producers. A pure composer emits before-input actions -> extras -> sum
adds -> source actions. It validates node identities and preserves duplicates.
The result compiler no longer reconstructs policy from `Grad`, `conv`, `up` or
other composition fields.

Synthetic coefficient-only epilogues explicitly publish no node. Speculative
stage resets and outside-placement fallback restore their publication recipe.
Original gradient sums remain provenance, not a substitute for the selected
source's effects. Existing execution consumes the same final result plan.

The Grad enum and its policy adapters are retired. Kind and source-form matching,
full hazard/state/optimizer authority and active B5 remain unfinished.

### Effect-owned submission deadlines

Placement composes a stage's result plan once, then runs no later than its
earliest replaced graph node. This keeps original ops from releasing inputs
before fused work uses them. Prefix, extra, sum and source effects all contribute,
including dW-only actions. The deadline rule has no `Kind` or `Grad` cases.

Later coefficient-consumer links do not modify result effects. Final planning
therefore keeps the already-composed plan instead of rebuilding it. Optimizer
and dW schedule placeholders retain their existing empty result plans.
Placement read/hazard and matching/report adapters still need retirement.

### Selected backward read dependencies

Placement reads data operands from the same selected sources as execution:
linked dense inputs read weights, computed dX prerequisites read gradients and
weights, pools read gradients and indices, and finished sources keep their exact
reader/operand. Shape-only inputs do not consume data. Required stage links
carry internal rows. Masks keep their declared graph read.

Outside extras are included for every source, including local row views and
finished upsample inputs. The old composition branches could return before
checking those extras. Stage-only extras remain links, not outside reads.
Static forward and BatchNorm parameter reads now come from the catalogue.
This retires backward `Grad` read reconstruction, not all matching/report or
complete mutation/state/optimizer scheduling authority.

### Exact placement argument identities

Placement keeps each outside read's reader/operand identity through its ledger
lookup. It no longer converts that read to a tensor and then selects the first
argument with matching storage. Availability and pending checks use that exact
argument's retained view and writer version. Non-tensor/missing arguments keep
the existing skip behavior.

Mutation checks still conservatively compare storage IDs. Compatibility form
matching also keeps its old storage query until matching migrates. Exact read
identity is not complete view-overlap or optimizer hazard analysis.

### Retired Grad policy

Selected inputs decide whether a stage is identity-only. Dense and prerequisite
inputs retain the existing standalone admission behavior without source-form
cases. Successfully placed result effects own fused adds. Per-node placement
labels also come from those effects, with original-op names from the catalogue.

The Grad enum is removed. `legacy_gradient` preserves only the existing `grad`
report text and stage descriptions. No decision reads it. TODO(B1/B2): remove
that compatibility label with the old report schema after the Kind model and
source-form matcher migrate. This is not a replacement composition enum.

Kind-based roles, named source predicates, family state/model adapters, WU
ownership and complete mutation/state/optimizer authority still need migration.
Active whole-step selection, C1 and general dense/head/loss coverage remain open.

### Planned initial optimizer storage

Each selected optimizer parameter retains one typed index/initial-layout record.
The plan describes its default state, F/D and parameter-object footprints before
any runtime state or dW job exists. `optimizer_steps.parameters` stays unchanged;
`initial_states` adds the owner-free declarations. Selection is still plan-owned.

The current optimizer node supplies the matching request to `state_of` at its
original use point. Live dimensions must match. New state consumes that layout;
existing state returns without resetting its current F/D layouts. Supported
per-op calls declare the same requests in one-node plans. No initialization or
parameter mutation moves earlier. `lazy_graph_optimizer_state_requests` counts
consumed/validated recipes from both plan origins, including existing state,
not new allocations. The name remains for compatibility.
The existing Adam test also starts a new optimizer after schema warm-up. Its
first clipped step requires planned initialization for all four eligible weights
and compares parameters/moments from zero state against CPU fused Adam.

TODO(B4): complete initialization/mutation/read/accumulation/clipping scheduling
and state lifetimes, then retire the separate optimizer/deferred policy. This
handoff does not complete that authority or active whole-step selection.

### Catalogue-owned placement reads

`stage_reads` declares each handler role's static argument reads. An argument
can be unconditional or supplied by a local primary/secondary link. When that
link crosses a submission, the original argument becomes an outside read.
Masks and dynamic selected backward operands add their exact reads separately.
The placement read controller no longer switches on stage kind.

Python and native boundaries reject missing/foreign roles, duplicate or invalid
arguments, invalid link slots and extra fields before publishing a catalogue.
Exported rules own their nested dictionaries. Pure linked-read tests and native
catalogue-only availability/rejection tests guard the contract.

TODO(B1/B3): replace the two legacy link slots and role-key adapter with the
common stage-input model. These rules cover current handler data reads, not
complete optimizer/mutation hazards or WU placeholders. New engine interfaces
still need their execution/layout support, not merely another read rule.

### One graph event timeline

The pure plan compiles prepared-submission starts, every original graph node
and after-node batch starts into one typed timeline. Prepared events drain all
same-start owners in their existing insertion order. Node events keep lazy
result execution and publication together. Batch events follow the final producer.
Optimizer work remains at its original node, with its declared parameter requests.
A consumer suppresses a separate batch start only when its start follows the
final producer. Earlier or same-node before-node consumers cannot consume work
that is not registered yet. This preserves tail batches in interleaved graphs,
including backward work after an earlier optimizer.

The immutable cached timeline retains no tensors or device buffers. A flush
holds only its shared metadata owner, so nested cache activity cannot invalidate
it. The runtime interprets this timeline instead of maintaining another batch
map and interleaving policy in its node loop. Without a plan, it executes the
same node body directly. Exceptions stop later batch events.

The report exposes `timeline`. This is event-order authority, not completion of
all dW job/optimizer scheduling, source/state mutation hazards or active program
selection. Those execution details still need their planned dependency handoff.

A submission starts before the earliest node whose result it replaces, and
every value it reads must be written before that start (`ready_at` in
`place`). Without that check, a stride-2 block written `c2(...) + ds(h)`
(autograd records the shortcut's conv backward first) placed its input act
backward before the submission making its dY. The submission then read that
dY through a nested flush, which ran the dY's stages per op, and the later
submission found its nodes finished ("backward operand has no tensor").
Such a stage now runs on the host (TODO in `place`); `run_phase_rows_dw.py`
covers both block orders.

Known dead work: when a step's gradients are dropped unread
(`zero_grad(set_to_none=True)` before any read), that step's planned backward
submissions and their dW-only conv backwards still run. Training reads every
step's gradients, so only tests that skip reads see it.

### Declared deferred producers and job origins

The pure plan retains catalogue-declared deferred producers before jobs exist.
Batch timing consumes those same records instead of rescanning graph schemas.
`deferred_producers` exposes their node and engine identities in the report.
At replay binding, local node indices map to the current invocation's sequence.

Actual dW jobs retain that scalar origin when their current node declares the
same engine. They keep no node or tensor owner for provenance. Direct/per-op
work can have no planned origin and still requires execution. Completed job
operand cleanup clears the origin too. `lazy_graph_dw_job_origins` counts real
job bindings, not merely declared nodes.

Declared producer demands and actual external gradient prerequisites now
constrain registry claims. Direct readers no longer claim every pending job.
Host-output jobs remain registered separately from state-output jobs. Complete
state-job/dependency/mutation authority remains B4 work. An absent job never
means that planned gradient work can be omitted.

### Convolution bias dependencies

The convolution catalogue declares argument 2, its optional bias, as a data
read alongside input and weight. A host-produced bias must complete before the
consumer submission. `None` creates no tensor read, and an available external
bias needs no extra barrier. The same generic availability/mutation checks
apply, with no convolution-specific planner branch.

A bias computed from an earlier convolution's channel mean creates two forward
submissions on one program. The pure planner test guards this ordering and the
absent/available cases. `run_forward_bias_dependency.py` checks the actual host
boundary and FP32 agreement. It is registered in quick_check. A host dependency
requires a submission boundary, not by itself a program switch.

### Planned current-graph batch claims

Each optimizer step declares per-engine batches of preceding producer nodes,
including an explicit empty list. Replay binds these to the current invocation's
sequence IDs. The request distinguishes available producers, later producers
in this graph and external/unplanned work. Source sequence zero is valid.

The pending host-output dW registry snapshots origin metadata at registration,
so later operand cleanup cannot race classification. Planned optimizer consumers
leave later current-graph jobs queued. Their own gradient readers still include
their job and preserve existing claim/run/wait behavior, including running jobs.
A planned node without a declared batch does not claim unrelated host dWs.
`lazy_graph_planned_dw_claims` counts real successful declared claims.

External input-job prerequisites, including transformed/copy gradients, now
bind actual required job IDs. Registry claims require that bound demand. A direct
reader with no bound batch has an empty demand and includes only its own
already-running job. A bound reader preserves its explicit planned/external
batch, including later/unrequested exclusions and existing running-job handling.
Reading one model's gradient cannot authorize another model's queued dW merely
because both use the same runtime.

The registered scope test checks direct A/B reads in graph-off and graph-on
execution, one dW per read and no repeated execution on another read. The actual
registry/reader sanitizer tests cover bound batches, unbound own jobs, terminal
cleanup and load/emission/dispatch/unpack failure isolation. State-output jobs
still follow selected gradient allocation/version dependencies. Opaque callbacks,
full job/state authority and active program selection remain unfinished.

### External gradient prerequisite binding

Deferred callbacks now distinguish known dW job IDs from opaque prerequisites.
Base dW jobs name their unique job ID. G reads, transformed gradients and copies
inherit those IDs without keeping new node/tensor/buffer owners. CPU-only state
views and saved-row index conversion explicitly have no dW prerequisite. Other
callbacks remain opaque until described. Known-empty never means no callback work.

A planned optimizer binds its actual gradient prerequisites before any gradient
read or parameter update. Opaque values resolve as explicit input work. Bound
claims admit declared current producers and requested external job IDs, leaving
unrelated foreign jobs pending. Pending base dW jobs also receive that immutable
metadata before they are claimed, under existing registry/job locks. Their reader
path retains the binding while running, so first-state reads cannot escape into
a global batch. Running jobs are never redirected retroactively.

The durable deferred-batch-scope test warms a schema, creates fresh A/B
optimizers and leaves both gradients pending across a flush. Each optimizer
must run exactly its own dW and match first-step CPU fused Adam state. The
existing async switch is disabled only in this test to expose pending work.

Direct/per-op readers and opaque prerequisite execution still need the common
C1/B4 path. State-output jobs retain actual gradient allocation/epoch dependencies.
Full saved-value mutation/version authority and active program selection remain open.

### Allocation versions for persistent values

An epoch belongs to one actual allocation, not its storage address. The old
packed-current check accepted a new allocation with the same epoch and reused
old F/D. A compiled exact-helper counterexample confirms that contract failure.
Raw allocation-pointer plus epoch can also collide after address reuse.

`allocation_version::Stamp` holds a weak identity and epoch. Unknown, expired,
foreign-generation and changed-epoch stamps reject. Known epoch zero remains
valid. Capture creates the existing lazy identity token, not another identity
system. Matching reads metadata only and rechecks the epoch. No stamp retains a
tensor, allocation or BO. The identity moves with the allocation during deferred
result adoption.

Packed F/D share one `packed_current` guard. P/M/V mirrors and the source G
value use the same stamp protocol. Capture follows logical pending-write
publication, so the stamp names the value promised by its real producer.
Mismatch means pack/read the current tensor rather than consume stale S or
assume missing work. Packed-layout invalidation remains a separate `f_epoch=0`
condition. Gradient producer/base-job checks and declared read/view/eligibility
constraints remain separate safeguards.

Actual helper/cache sanitizer tests reproduce equal-epoch replacement, same
address with another generation, changed epochs, expired/unknown identities,
zero epochs and layout staleness. This fixes allocation-generation validity,
not complete alias/version scheduling, device snapshots or NPU residency.

### Packing demands across host flushes

The existing weak parameter entry can now hold metadata before any optimizer
state exists. It retains one packing boundary descriptor: full tensor view,
content epoch and both direction demands. Recording uses raw allocation lookup
at the old consumer-use point. It never resolves a graph, runs a pending value,
reads tensor bytes or allocates NPU state. Dead entries are collected when new
entries/state are created, and a metadata-only entry never makes a weight
eligible for state dW or packed-weight reads.

Storage identity and epoch alone are insufficient: replacing an allocation can
restart its epoch while the StorageImpl stays alive. Each actual allocation
therefore gets a lazy empty identity token under its existing metadata mutex.
The parameter entry holds only a weak token, not the allocation or its BO.
Lookup checks storage ownership, token generation, view and epoch, then rechecks
the epoch after copying the scalar demands. A new allocation cannot inherit an
old boundary even at the same address. View changes or writes reset the demands.
Graph-local IDs do not cross flushes.

At an optimizer event, the latest valid boundary supplies both directions;
the current exact-value scope remains the fallback when no boundary matches.
Clipping can now flush backward before optimizer initialization without losing
its demands. The existing fresh clipped case requires four actual boundary
consumptions, four total demands, first-update slot-9 streams and CPU P/M/V
agreement. Pure actual-method tests also cover metadata-only state absence,
changed/missing allocations, ownership generations, epoch zero and view changes.

Only one current boundary view is retained. Simultaneous view/format demands
still need planned output variants or layout movers, not indefinite metadata
retention. The same lazy
identity now validates persistent optimizer and packed values through allocation
stamps. Complete alias/version scheduling and active whole-step program
selection remain unfinished.

### Consumer demands at optimizer initialization

Each planned flush owns one metadata-only packing demand map. Exact tensor
view and writer version identify its entries, not argument position, storage
alone or readiness. A consumer records its declared request only after exact
weight binding and at its original layout-use point. No first-state lookup is
needed, so a valid demand does not disappear when the optimizer has not yet
allocated state. Each direction preserves the other direction's request.

The planned optimizer matches its parameter read to those demands and applies
both packing directions to the selected context before selecting its stream.
A first planned update can therefore write the layouts already requested by
its consumers. Allocation still consumes the declared initial recipe first.
New output buffer setup does not mutate the active context of another optimizer,
and existing consumer layout mutations remain at their old event points.
`lazy_graph_optimizer_packing_requests` counts validated demand consumptions,
not successful allocations or dispatches. The hardware test separately requires
actual first-update slot-9 streams, CPU parameter/moment agreement and three
resident D reads on the second backward of a fresh, schema-warmed network.

The scope owns no tensor/buffer and introduces no thread-local scheduling rule.
It is event-thread metadata, not an independently running scheduler. A validated
parameter boundary carries demands across host-separated flushes. The old
context-layout fallback remains when that descriptor is unavailable and for
per-op compatibility.
TODO(B4/B5): producer variants or layout movers for incompatible simultaneous
consumer formats, replacing the preserved last-use-per-direction rule. Future
consumer admission, device P/G and saved-state handoffs, and active whole-step
program selection remain unfinished. No residency or performance verdict.

### Declared consumer packing requests

Each request also owns its full weight-read view and writer version. The pure
factory rejects a missing/non-tensor read, even when its path is numerically
valid. Reads of the same storage across a write remain different values.
Prepared replay binds local writer indices to current invocation sequences,
including writer zero, as optimizer state inputs already do.

The plan shares one immutable Dataflow owner with the active flush and prepared
executors. Cache eviction or a nested flush cannot dangle their provenance.
Requests copy their selected reads, not pointers into a cache entry, and retain
no tensor/buffer owner. This provenance handoff does not choose a new packing
layout, change admission, or move a physical mutation ahead of its dependencies.

Prepared executors declare owner-free weight reads plus Forward or Dx packing
requirements before graph effects. The forward catalogue handler uses declared
split/phase geometry and bias presence. Backward dense and phase primitives
supply prologue slot and shortcut counts. A stage owns a list, not one mode:
dense and phase sources must not replace each other's weight requests.

One common binder resolves each exact reader/operand and checks tensor identity
before applying the request at its original consumer use point. The optimizer
still writes the new packed values at its existing event. No earlier reader
sees premature mutation, and missing active state never creates one from a
consumer lookup. Mode fields publish only after successful allocation/layout
setup. A failure invalidates packed readiness so a later call can retry safely.

These are requirements, not proof of a ready physical layout. Forward
whole-source/composite admission remains live compatibility work. Fresh state
now resolves the initial recipe, compatible active-context modes and exact
consumer demand before allocating S/F/D/P once. Each layout recipe retains its
packing modes alongside sizes and stream metadata, so allocation never recovers
modes from a key string. Missing directions inherit the existing recipe. This
occurs only at the optimizer event, after declared read/write preparation.

Existing contexts still return through the old use-point mutation path. No
existing state is reset and the active context changes only after a completed
update. Full graph-version/layout propagation and device-only state handoffs
remain B4/B5/D3 work. No new resident source format, program selection or
host-pack removal is claimed.

Compiled actual-method tests cover split/bias combinations, dense/phase source
coexistence, wrong-weight rejection, missing/ambiguous reads and shortcut bounds.
The actual state-cache test also checks no-state/no-op behavior, direction
preservation and allocation-failure retry without false mode publication.

### Declared optimizer state inputs

A selected state request owns one product: parameter index, initial storage
layout and exact parameter/first-moment/second-moment graph reads. The input
reads retain argument/list path, full view and writer version. Construction
requires all three reads. Missing reads reject before allocation rather than
silently binding a default argument. Geometry-only layout code no longer owns
an incomplete execution request type.

Replay binds producer versions to invocation sequences. Before creating or
selecting a live context, the engine resolves the declared original-stack paths
and checks exact tensor identity against the operator's parameter and moments.
The request remains metadata-only, including for future moment producers.
`optimizer_steps.initial_states[].reads` reports these declarations. This does
not allocate state early, reset existing layout requests or replace live
allocation/epoch safety checks. Supported single-op optimizers use the same
context declarations. Other single-op engine families remain C1 work.

### Independent optimizer-state contexts

Parameter storage alone does not identify an optimizer state. Two optimizers
can update the same parameter with different moment tensors. Reusing one S for
both corrupts the first optimizer's unread moments when the second overwrites
its slots. Each parameter now owns stable contexts keyed by both moment-storage
identities and weak owners. Expired/reused addresses never inherit old state.

Weight and dW lookups use the latest successfully completed context. A pending
new context is not published as the current packed weight. Inactive contexts
with dead moments are collected. The active context stays while the parameter
needs its current P/F/D/G, and saved reads retain their actual S buffers. Context
construction publishes only after allocation/layout setup succeeds.

At optimizer use, another context follows the active parameter's consumer layout
without resetting ordinary existing-state layouts or mutating earlier readers.
Fresh contexts resolve the initial recipe and demanded formats before their
first allocation. Existing-context layout unification remains B4/B5 work.
Switching contexts can still read/pack P/G
from the current value. Direct state/version handoffs remain B4/D3 work, not a
reason to force moment states through the host or leave convolutions on CPU.

The registered saved-state test also alternates A/B/A on one parameter, compares
P and both moment pairs exactly with CPU fused Adam, keeps first-A snapshots
valid, and rejects mandatory host spills of A's moments when B steps. Pure
actual-cache sanitizer tests cover context reuse, activation, shape guards,
layout inheritance/failure, weak-owner address reuse and saved-buffer lifetime.

### Planned optimizer gradient reads

The plan retains each optimizer gradient's exact argument/list path and writer:
a declared dW output, a finished value written in the graph, or an external
input. Engine catalogue data names the deferred output slot. Selecting dW work
uses these same reads, not a separate convolution-name/fresh-storage scan.
Mutation versions and ambiguous same-storage outputs cannot become direct dW
reads by matching storage alone. `optimizer_steps.gradients` reports the recipe.

Replay binds graph-local producers to invocation sequence IDs. External-job
binding consumes the declared original-stack paths and checks their parameter
identity before any list filtering or update. A direct G read still needs its
matching live allocation/write epoch and its base job's own prerequisite record.
A declared dW read also requires that exact producer. A finished graph value
must be read as a value, not bypassed through stale G. An external read binds
its actual required job rather than claiming unrelated work.

These are source and dependency declarations, not a residency claim. Live epoch
validation remains a safety check. Opaque inputs, remaining single-op engines,
source formats, state/layout versions and active whole-step selection remain
unfinished. First-state absence does not remove planned gradient work.

### Planned optimizer write barriers

Each optimizer step retains exact written argument/list paths from the graph's
write ledger. Ordinary writes and aliased outputs name the original argument.
Fresh outputs need no old-value preservation. Duplicate aliases deduplicate the
same path, but different views of one storage keep their distinct arguments.
The declarations contain no tensor or buffer owner and need no runtime state.
`optimizer_steps.writes` exposes them in the report.

Replay copies those paths into the explicit optimizer invocation. After external
gradient demands bind and before engine admission or any dW claim, preparation resolves the original
stack paths and preserves their live XDNA readers. It validates bounds and leaf
types, skips CPU/undefined tensors and runs before parameter lists are filtered
for host fallback. Planned execution does not reconstruct P/M/V roles from live
parameter state. Supported single-op optimizers use the same declared paths,
not a selected-state write helper.

This transfers the optimizer barrier policy, not every graph hazard. Prepared
stages can execute before their node event, so their write/read effects still
need correct stage deadlines. Device-only saved-state versions, packed-layout
mutation/version planning, opaque/direct dependencies and active program
selection remain open.

### Optimizer saved-value read barrier

Before claiming any dW or changing state, planned optimizer execution preserves
live lazy readers of its declared written arguments. Single-op plans use the
same schema-derived paths. Dropping an unread P/M/V fill
first loses the old source bytes, even if its logical write epoch still matches.
Preserve readers before claims too: a saved expression can need the current
gradient and must not wait on a job already claimed by the same thread.

The barrier reuses the existing dependent materializer. No/dead readers cause
no fill. A failing read propagates before claims, callback drops or state writes.
This is correctness compatibility, not finished NPU residency. TODO(B4/D3):
replace host preservation with device-version snapshots for NPU consumers,
while retaining this dependency/deadline in the schedule.

The registered two-step test checks saved ReLU(P/M/V) against CPU fused Adam in
serial graph-off and planned graph-on children. It requires genuinely lazy
unread values, two real NPU updates, the planned node entry in graph-on mode,
three necessary old-state fills and exact saved/current P/M/V. Existing steady
training checks still require no additional host fills without saved readers.

### Saved gradients before state-G repacking

The state-G buffer can hold an unread gradient tensor after an optimizer has
consumed it. A later explicit-gradient update can repack G without another
backward. Waiting only in `dw_target` protects next-backward overwrites, not
this path. Before any dW claim, gradient preparation either authorizes direct
G reuse or finishes the preceding saved read and reads the actual new input.
All parameters finish this preparation before any state job is claimed, since
a saved read may itself need another parameter's pending job.

Completed/dropped reads do not run again. Missing old state still reads the
actual input. Direct G reuse performs no extra host fill. The callback retains
only its existing S owner and dimensions, not a parameter or tensor. This is
host preservation for correctness. Device-version snapshots remain B4/D3 work.

The actual job/helper sanitizer test guards unread/done/dropped/failed reads,
changed allocation at equal epoch, declared producer rejection, no-state reads
and preparation before claims. The registered saved-value runner checks an
exact saved gradient across two optimizer updates in graph-off and graph-on
execution. Its second update supplies a different explicit gradient without
another backward. Existing steady-training direct-G counts remain strict.

### Early geometry-complete stream declarations

The common execution owner retains typed geometry-only stream templates for
both handler families. Forward stride-two/max handlers and backward coefficient
and upsample-sum handlers fill them in metadata preparation. Execution appends
those same descriptors at its existing positions. Backward coefficients require
both their coefficient and sum entries, never infer no work from an empty list.
Stride-one max uses its existing required input width. Actual source admission
still validates that contract before dispatch. Split choice uses the declared
auxiliary recipe, not allocated split buffers.


Coefficient output plans retain the exact coefficient stream descriptor beside
ordered consumer placements before effects. Execution emits that descriptor for
each placement, preserving stream order and saved-stat replicas.

Phase/pool prerequisite streams also lower during metadata preparation. The
split-versus-phase choice comes from the declared auxiliary recipe, not whether
a runtime split has already allocated rows. Existing geometry supplies stream
arguments, duplicate-key sharing and per-stage stream indices. Source admission,
packing, image loading, dispatch and publication stay at their original points.
The compatibility phase/pool program choice remains an open B5 adapter.

These descriptors do not require a tensor value or buffer. External main-stream
layouts, composite/prerequisite input layouts, backward/state/optimizer lowering
and complete whole-step selection remain unfinished.

### Raw row publications across host reads

A normal consumer may request a declared identity row value from an earlier
submission. The existing scheduled-value store publishes only its ready raw
BF16 rows after producer completion. It owns the physical row buffer until the
last requesting consumer, not a tensor, virtual expression or producer executor.
Materializing a host view does not by itself change this logical value.

Binding checks the full tensor view, weak allocation generation and write epoch.
Pending writes or mismatches keep the original source-admission path. A matched
publication supplies the actual NPU targets without repacking NCHW. The existing
row-extent checks and device-read flush still run. The source buffer cannot
return to its pool while a requested reader holds it.

`run_forward_bias_dependency.py` checks both raw and affine producer graphs.
For two steady raw steps, only the two external-image packs remain, rather than
the four recorded before this change. Both saved raw bindings must occur.
Affine values keep their original four-pack path. They need a device
materialization recipe that preserves BF16 semantics before this host crossing
can disappear. This is not complete source coverage or active program selection.
The sanitizer test checks generation/view/write/pending rejection, host-read
survival, no retained tensor owner and release at the last planned reader.

### Global forward row-layout candidates

Normal forward inputs from earlier submissions can use the global row table.
Exact reader/argument/writer identity must name a unique primary output with a
matching full view and canonical row extent. Transformed, unknown and unsupported
formats stay late. No future tensor lookup, pending callback or data read is used.

Internal layouts remain required contracts. Global inputs form conditional
candidates instead: execution consumes them only when actual row stride and
block count match. Materialization or another format uses the same late
constructor. A changed internal layout still rejects. Mixed local/global sum
inputs follow the same rule, without changing source targets or affine data.
`lazy_graph_declared_forward_boundary_windows` counts validated actual use.
The registered host-bias dependency test requires this coverage across its real
submission boundary. The canonical zoo graphs do not contain an eligible
cross-submission normal input, so their gate retains exact numerics/bindings
without claiming that they exercise this specific path.
This remains format scaffolding until publication/lifetime authority guarantees
future physical layouts. It does not remove host packs or activate selection.

### Backward program features before mask layouts

The catalogue accepts a complete bitset of selector presence separately from
an executable stream's numeric selectors. Both forms use one selection core.
Presence can declare an epilogue without inventing its mask width. Numeric
selectors still reject negative values, and non-window families reject either
form of window metadata.

Registered backward window handlers derive prologue presence from the retained
input instructions and epilogue presence from their existing contract. They
retain kernel requirements before external tensor rows or mask widths exist.
The normal descriptor still requires real widths and validates its final
features against that declaration before loading. Transposed split inputs keep
their existing padding prologue. Empty/missing normal recipes reject, rather
than imply that no work is required.

The pure actual-method fixture uses the compiler catalogue and checks unknown
inputs, missing mask widths, several real widths, transposed inputs and changed
features. These are normal-window requirements only. Prerequisite, coefficient,
upsample, dW and optimizer schedules still need complete whole-step integration.

### Forward kernel schedule

Forward metadata now declares its main-stream kernel order before source data,
through registered handlers, as backward metadata already does. `load_programs`
checks every lowered stream against it before loading.

Composite merge movers are the one late count. A materialized input drops a
declared resize, and a boundary value can add one. They stay declared as optional
runs of a known kernel, so the kernel is never absent from the schedule. Internal
row sources declare no mover and reject one.

`step_schedule::compose` joins these per-submission lists with deferred dW and
optimizer kernels in timeline order, before any source exists. dW joins the
optimizer that consumes it, or its own batch start after the last producer. Both
have late run counts, because passes follow layouts and optimizer selection
happens at use. A declared kernel never means the program must split there.

`select_step_programs` chooses images from this list before any graph effect,
and reuses the choice while the structure's kernels stay the same. A submission
loads its image, with streams lowered at that image's final ABI. A submission
spanning two images runs as one submission per image, in order. Selection is
the only path: the fixed per-fragment programs were removed in plan step 6, and
the gate's fingerprints are selected-program runs.

dW jobs and optimizer steps hold the image their schedule position chose. Their
submission splits where the image changes, so a state dW still completes before
the optimizer step that reads it. A dW or optimizer step without an image choice
runs on the CPU; no fixed weight-update image exists (plan step 6).

A failed whole-step image choice runs that structure's chains, dW and optimizer
steps on the host in the current process. A compiler failure is not evidence of a
hardware resource split.

### Output storage regions

`output_storage::Plan` separates an allocation from its logical row regions.
Each region keeps its own checked layout, extent and head/tail clear ranges.
Additional regions start on 64-byte boundaries. Metadata owns no tensor or BO.

`Grid::allocate_outputs` allocates once at the original buffer-preparation point,
clears each region, then creates bounded device views that retain their parent.
A failed preparation or view leaves no published result. An exactly sized
single-output allocation returns the original buffer and BO, without creating a
view or allocating a region vector. Extra graph-result publication and stream routing are separate
integration work. This storage contract alone does not fuse a unary operation.

### Unary tile exports

`unary_fragments.export_kernel_specs` declares the requested forward operations
for the existing blocked window tile. `unary_export_part` leaves that tile
unchanged and produces one row-major 512-bf16 part. Independent raw, tanh,
sigmoid and clamp exports share this 1-KiB output slot. The caller owns the
part locks, DMA scatter, complete stage barrier and logical result publication.

`unary_parameters` validates source columns, bounded clamp arguments and the
compiled operation set before changing the parameter object. The shared wire
header uses tag 7, a counted descriptor list and the existing geometry fields.
Its explicit tile shape separates channel halves from pixel halves and declares
row-group stride, half-row spacing, core-origin scale and tiles per row group.
Sum uses adjacent 64-row halves and 128-row core origins. Narrow convolution
uses 2,048-row-separated halves and 64-row core origins. The fragment must not
infer either from another engine's pass-count RTP. Parameters and RTPs have
separate kernel argument types.
It does not consume a new RTP word or change legacy tag 0. Bounds are float32
bits here. Framework scalar validation belongs to graph lowering.

`row_declarations::projected_channels` first matches the writer's complete
output and then retains an exact channel projection, including its read view.
It accepts the noncontiguous batch stride and nonzero channel offset of a
channel slice. Existing whole-view lookup stays strict. This is metadata, not
proof of a ready buffer, compatible producer tile or safe aliased write.

The durable one-core fixtures are `build_unary_exports_hw.py`,
`unary_exports_reference.py` and `run_unary_exports_hw.py`. Their host helper
uses the real output-storage and instruction-relocation headers. Other workers'
unwritten regions remain canaries.

The full-array fixtures are `build_unary_exports_array_hw.py`,
`unary_exports_array_reference.py` and `run_unary_exports_array_hw.py`.
They reuse the real tap walk, materialize/sum loop, program resource verifier
and all-worker completion barrier. All 32 workers write complete canonical
row spans through one part slot per core. One image can host convolution,
copy and sum with requested unary operations. Rejected unions retain measured
code/data evidence, not a permanent engine-family boundary.

Use one virtual region per output, with column offsets inside it. Virtual
byte offsets above 4 GiB wrapped during pinned lowering. The host fixture
requires every declared output region to appear in the actual patches.

These interfaces are not registered graph lowerings. Tagged legacy/reduction
controllers, saved-value bindings and `out=` publication remain integration
work. Add the new kernel/module/headers to compiler input lists when production
builders consume them, then prebuild all affected keys.

### Unary arithmetic library

`unary_math.h` supplies bf16 tanh and sigmoid forward/backward arithmetic in
16-value blocks. Template operation sets omit unrequested math while sharing
common bodies within a program. `unary_bits.h` supplies IEEE classification, scaled bf16 rounding and
configurable interval-gradient rules. Stage callers still own physical layouts,
valid-lane masks and saved-value lifetimes.

This library is not yet a graph lowering or an active attachment. The hardware
fixture is not a standalone production activation path. Add the headers to the
compiler dependency lists when production engines first include them.

The pinned SDK's tanh/exp2 approximations exceeded the required bf16 bound.
The library uses range reduction, polynomials and refined reciprocal arithmetic.
Integer helpers preserve subnormals and handle non-finite inputs explicitly.
Clamp tests distinguish bf16 scalar-bound conversion, open/closed endpoints,
absent bounds and explicit infinities.

Build `tests/build_unary_hw.py OUT MASK` with the managed IRON Python. Mask bits
0..5 select tanh, sigmoid, clamp, tanh backward, sigmoid backward and interval
gradient. Every build requests an explicit nonempty subset. The full test union
can exceed core code memory. Masks `7` and `56` cover all operations in two test
images. Mask `1` verifies a smaller tanh-only image. These fixture groups do not
impose program boundaries on production.

Generate CPU references with `tests/unary_reference.py REFERENCES` in the
training environment. Run `tests/run_unary_hw.py OUT REFERENCES` with system
Python/pyxrt for every built subset. Build in performance mode, then select
power-saver before hardware checks. Each build requires a fresh output
directory. The test checks exhaustive bf16 forward inputs, exhaustive gradient
patterns at selected saved values, non-finite classes, clamp boundaries and
partial-channel/row padding. It reports no timing.

### Full-frame instruction residency

Full-frame streams keep validated instruction bytes on the host during setup.
They upload through the shared instruction allocator only at their first
admitted dispatch, under the runtime mutex. A failed allocation, write or sync
publishes no instruction buffer, so a later attempt can retry. Shape admission
uses configured word counts, not device-buffer presence.

This avoids reserving about 30 MiB of the shared instruction heap for unused
bundled full-frame streams. Lab04 exposed this startup reservation when selected
programs needed instruction space during backward. Full-frame context ownership
and eviction after actual use remain migration work, not completed by lazy upload.

### Actual forward prerequisite runs

Phase fallback recipes now declare their producer with the same exact-Tensor
identity helper as splits. Metadata never tests an output buffer to decide
sharing. Root admission and allocation stay at their existing execution points.

The unique `pstream` cache is not an execution schedule. Metadata separately
retains the actual typed runs per stage: one phase entry per input block for
roots only, and one pool entry per pool result. Execution consumes those exact
lists without constructing another stream schedule. Shared readers retain their
root's output and emit no extra run. Phase roots still run before pools.

Tests distinguish shared output from shared compiler words, blocked inputs,
independent same-shaped tensors, phase/split domains and repeated declaration.
This closes external prerequisite count/order, not forward composite formats,
main-stage order or active whole-step graph program selection.

### Declared forward split ownership

Each forward split recipe names its producing stage during metadata
preparation. The existing exact Tensor identity rule selects the earliest
split producer. Equal storage or equal shapes do not imply shared input.
There is no separate late split-owner array.

Source preparation validates that identity and prepares only the declared
root. Split emission, output allocation, prologue selection and bindings
consume the same recipe. Admission, allocation order and root lifetime stay
at their existing execution points. Metadata names ownership, not readiness.
Phase/pool pre-runs and composite formats still need their complete ordered
metadata contract before whole-step graph selection activates.

### Declared backward kernel schedule

Backward metadata records one ordered kernel-requirement list before any
source buffer, mask stride or runtime is available. Registered handlers declare
the main window, coefficient/sum and standalone upsample sequences. Retained
primitives supply attached upsample, pool-select/sum/merge, transposed split
and four-phase dX/merge prerequisites, with their actual block counts.

Before program loading, the common catalogue selector checks the count, order,
profile and capabilities of every actual lowered stream against that list.
Unknown source strides remain late executable arguments, not fake metadata.
A missing declaration or changed kernel rejects before loading or dispatch.
Pure actual-method tests cover narrow/multi-block inputs, computed/finished
upsampling, pool2/pool3, phase groups, transposed split and mismatched stages.

This supplies the backward part of the future common program schedule. The
forward composite/live-sharing order and full dW/optimizer integration still
need that common metadata contract before graph program selection activates.

### One native image-preparation path

Stream preparation now derives real selector requirements and calls the same
`prepare_images` service as metadata-only callers. The former seeded cold
bootstrap loop is removed. Once verified images are selected, only missing
actual streams lower at their final static identities.

Image and stream completion remain distinct. An abnormal image exit fails its
caller even if it left an independently verified image. A later call can reuse
that image, but an abnormal stream exit still fails its own caller. Neither
failure becomes a program boundary. Shared pending/wait/deduplication and
compiler-slot ownership still cover both jobs.

The real cold proof requires two compiler jobs: one keyless image result and
one real stream result. Existing progress, concurrency, cached-failure,
resource-conflict and final-ABI tests remain active. This removes the worker's
bootstrap compatibility branch, not the still-unwired graph program chooser.

### Native requirement-only image jobs

The native coordinator accepts kernel requirements directly, with no compiler
key, row stride or stream arguments. Both APIs use one cyclic candidate and
verified-conflict policy. The worker job is an explicit image-or-stream sum.
Image jobs carry their full capability set and must reproduce their canonical
request. They invoke the verified request-only compiler entry point.

A ready image never completes a stream job. Stream completion still requires
the real final-ABI `.bin` file. Image and stream work have separate deduplication
keys, share the owned queue/progress/wait service and use shell-free
`posix_spawn`. No compiler worker loads an NPU context. The new
`compile_program_images` boundary validates profile/capability/cut metadata.

Tests cover requirement/stream policy equivalence, concurrent image callers,
conflict replanning, no invented streams, warm reuse and later real stream
lowering. The real compiler proof starts from an image-only request and checks
the later stream retains its image identity. Graph execution still needs the
complete metadata schedule wired to this service. It is not activated here.

### Request-only program images

`build_program_image` and `build_catalogue_image` build the requested engines
without a seed stream or future tensor layout. The catalogue CLI accepts
`image` after the request. Its result has a directory and static identity, not
a made-up stream key. The same measured-stack/resource/publication path serves
both image-only and normal stream builds.

Image compilation keeps five opaque dynamic byte handles for the existing
pointer ABI. Its empty runtime sequence stays private compiler input. It is
never published as a `.bin` file. Real streams lower later at the verified
placement and retain their original typed arguments and cache keys.

Pinned mlir-aie 1.3.4 supports dynamic memrefs through `runtime_sequence` and
`ShapedType.get_dynamic_size`. A private no-dispatch dW image proof matched
all 32 seeded core ELFs, code/data/stack and placement exactly. Managed tests
cover image-only warm reuse, later stream lowering, ordinary failure and cached
verified conflict without publishing a stream. Numerical catalogue fixtures
now build their image before any family stream and require one static ABI.

The native compiler service and graph caller still need request-only job
integration. This is not active whole-step selection or a changed boundary
policy. Existing family images and numerical kernels are unchanged.

### Required optimizer stream recipes

Each optimizer parameter request now owns a `Required<StateLayout>` pair.
The layout and its catalogue-derived kernel requirements cannot be omitted
independently. Exact parameter/moment reads remain mandatory. Requirements
are declared before contexts or deferred jobs exist, using the existing
optimizer stream family rather than an operator-name guess.

Invocation binding keeps the complete pair. The runtime consumes the same
numeric layout at its original state-creation point. Consumer demands still
select actual packing modes there, with no early allocation or mutation.
The report adds only `initial_states[].needs`. A real-catalogue pure contract
checks requirements with no tensors/runtime, and all prior layout/state
read/provenance tests remain active. This does not activate the whole-step
chooser or complete physical state-version/layout authority.

### Planned transformed dW candidates

Transformed dW records retain scalar geometry and kernel requirements for
both their primary effective operands and optional stem-row alternative.
Metadata does not inspect future stem tags or choose the alternative. Existing
source preparation still makes that decision. The recursive base dW consumes
only a candidate whose effective request exactly matches its actual operands.
Original transform matching stays separate and cannot return the outer recipe
for an effective base request.

An unsupported candidate stays an explicit `UnsupportedGeometry` alongside
its logical transform. It is neither absent gradient work nor a verified
program-resource conflict. Runtime fallback uses the same geometry core.
The report adds `transformed_dw_geometry`, leaving existing native geometry
and transformed operand reports unchanged. Tests cover both candidate shapes,
exact matching and retained unsupported work. Real autoencoder execution must
consume declared transformed geometry without changing its streams or losses.

Complete physical source formats, optimizer stream requirements, common state
and active whole-step program selection remain unfinished.

### Planned native dW geometry

One declared dW list now carries either native scalar geometry or transformed
operand choices, with exact gradient/input/weight reads. Native records pair
geometry with catalogue-derived kernel requirements before jobs or optimizer
state exist. Dropping a dX stage does not discard its requested dW metadata.

Replay binds the declaration to its original node. Runtime native geometry
consumes it only after its original dtype/attribute checks and exact source
shape/stride/padding match. Transformed calls keep their original request
matching, so recursive base-3x3 calls cannot reuse an outer declaration.
Unplanned calls use the same pure geometry core. Source preparation and all
claims, allocations, gradient output layouts and batch timing stay unchanged.

The report adds `native_dw_geometry`. Existing transformed `dw_operands` fields
are unchanged. A validated geometry-use counter proves real ResNet consumption,
not new allocations or job counts. Unsupported geometry does not erase logical
batch producers. Complete row formats, transformed-stream alternatives and
active whole-step program selection remain separate unfinished work.

### Tensor-free dW geometry

The dW scalar plan now lives with its pure stream recipe. Geometry accepts
input/gradient/weight shapes and the existing shared strip-policy function.
It computes effective stride-two dimensions, channel chunks, strip fields and
bounded groups without a Tensor, job, optimizer state or NPU runtime.

The ATen boundary keeps its dtype/rank/kernel/stride/padding/dilation/group
checks and delegates numeric shape validation. Source discovery, packing,
allocation and dispatch remain at their original execution points. The obsolete
`buf_key` cache field is removed. Actual pass keys still come from one codec.

Geometry declares work before physical input rows are bound. Its empty pass
list never means no work. The pure test covers the real strip policy, partial
channels, stride-two restrictions, inconsistent/empty shapes and oversized
products. Whole-step dW declarations must still retain and consume this core.

### Job-free dW stream recipes

`dw_stream.h` owns the pure dW pass codec. Numeric geometry is separate from
explicit packed/direct input-row choices. Kernel requirements use geometry
alone, without a tensor, runtime, deferred job or initialized optimizer state.
The existing runtime binds rows at its original preparation point and delegates
pass construction to this core.

Input-major/output-minor pass order, stride-two phase grouping and optional
row-stride arguments are unchanged. One state-drain encoder supplies both
readiness checks and actual emission. Its distinct `StatePass` cannot be fed
back as a base pass by mistake. The drain still targets G inside the existing
interleaved S buffer, not an independent G input.

A standalone actual-adapter test checks packed/direct and partial/multiple
passes against the compiler's real key function, including state drains.
This extraction does not yet connect declared whole-step dW geometry to the
program chooser, move source transforms or remove host gradient remaps.

### Shared composite matrix lowering

Composite forward inputs now pass their actual ordered row operands to the
same pure matrix builder as ordinary forward and backward windows. The retained
normal primitive supplies geometry and kernel features. The controller no
longer reconstructs those fields independently.

Chunk counts follow each separately padded part, not the padded concatenated
width. Source lists stay explicit even for one buffer. Optional bias remains
the last class-1 source. Existing per-buffer upsample merges precede every
output-block matrix stream with unchanged target records.

The actual-method fixture covers partial-channel parts, blocked sources,
optional bias/statistics, narrow outputs and merge order. Physical part formats
and merge descriptors still resolve at their old runtime points. Complete
composite metadata and active whole-step selection remain unfinished.

### Shared forward split declarations

Forward split allocation records now own their split primitive, kernel
requirements and block count. Geometry comes from the original input metadata
before data preparation. Multi-block phase output stride stays explicit.
Late emission binds only the prepared source stride and reuses the declared
primitive for every input block. Shared-split suppression and all target offsets
remain unchanged.

The same pure split builder serves forward and backward. A zero output stride
keeps its existing packed-phase ABI. A positive stride retains the forward
multi-block phase layout. Unknown input strides still reject. Tests cover
64/128/256/512 channels, real late source widths, shared roots and changed
private shapes after declaration. This does not complete composite source
layouts, weight-update metadata or active whole-step selection.

### Declared pool-backward primitives

Pool backward now declares its index-select matrix recipe, select count,
ordered phase-sum recipes and merge descriptor before source preparation.
Kernel features declare the select epilogue without a numeric mask width.
The real prepared index-row stride binds later through the shared tap/matrix
core. Missing index rows reject before emitting a select stream.

A 2x2 pool retains four selects and a merge. A 3x3 pool retains nine selects,
three phase sums with 2/2/4 source terms, then its merge. Eq-mask values,
physical source-block admission, target offsets, weight objects and padding
policy remain at their existing execution points. The descriptor builder does
not infer border zeros from the epilogue.

The actual no-buffer fixture covers narrow/blocked widths, absent index data,
late real strides and exact select/sum/merge order. Full native/model gates
preserve the existing arithmetic. This does not complete weight-update recipe
integration, common runtime state or active whole-step selection.

### Paired prerequisite and kernel declarations

A shared `program_stream::Required<Recipe>` record pairs each owned primitive
recipe with its catalogue-derived kernel requirements. Normal forward,
backward matrix and phase windows use this record. Phase windows no longer
keep parallel recipe and requirement arrays.

Upsample prerequisites declare an optional computed dX window, a required split
recipe and output-block count before source preparation. A finished source
still requires its split. Standalone execution retains matrix -> split -> sum
order per block. An attached prerequisite retains its original prefix order.
Transposed backward inputs also declare their split geometry early.

Split requirements do not require a guessed input stride or executable key.
The actual positive row stride binds after the unchanged source admission.
Missing strides reject instead of silently selecting a canonical pack. Existing
prepared source views, target offsets, weights, allocations and barriers remain
authoritative. The old private split/source-spec constructors are removed.

This is shared metadata ownership and prerequisite lowering, not an active
whole-step partition or full common executor/state-version coverage.

### Declared phase-gradient prerequisites

Phase-dX prerequisites now retain four ordered tap recipes, their kernel
requirements, the merge descriptor and output-block count before source
preparation. Primary and optional shortcut reads keep their existing
provenance. Actual row widths and buffer counts bind later through the shared
tap core, with no repeated tensor-shape or tap-role reconstruction.

Each output block emits phases 0 through 3 followed by its retained merge.
The shortcut joins phase 0 only. A 4x4 source keeps the existing class-4 phase
streams with `kernel=0`, not the different forward-transposed bias convention.
Weight preparation, allocations, physical targets and full barriers are
unchanged. The standalone contract checks narrow/blocked layouts, source
order, shortcut placement and immutable declared geometry without NPU buffers.

Other pool/upsample/split prerequisites, weight-update recipes and complete
whole-step selection remain unfinished.

### Ordered tap-source recipes

The pure matrix-row core now accepts ordered input-row and fixed-row sources.
Each source carries its chunk count and tap class. One record list derives both
the source descriptors and class totals, preserving class order and rejecting
missing, incomplete or reordered inputs. Ordinary forward convolutions reuse
this recipe, including blocked inputs, bias and pointwise taps.

Transposed forward stages declare their matrix recipe, output-block count and
merge descriptor before input buffers exist. Late lowering only binds the real
source row layout and emits four matrix stages followed by the retained merge
for each output block. Bias remains the first class-0 source, the input uses
class 4, and the existing prologue/kernel convention remains unchanged.

The old single-block transposed input admission stays in force. Generic tap
layout description does not silently extend that physical binder. Multi-block
transposed support remains coverage work. Whole-step selection must still
consume the complete ordered primitive schedule.

### Shared matrix-row primitive

Forward convolution and normal backward windows now lower through one pure
matrix-row descriptor builder. Its input format is explicitly direct rows or a
nonempty list of source rows. Optional five-class tap counts are separate from
graph source provenance. Missing chunks, incomplete sources and inconsistent
tap counts reject before key construction.

Backward handlers provide one complete recipe, replacing separate optional
feature and descriptor callbacks. Metadata retains geometry, kernel features
and any fixed tap/input layout. The transposed split's existing four tap
classes, kernel and padding prologue are fixed there. Other windows bind their
actual source layouts later without revisiting executor geometry.

The shared physical epilogue layout lives in `window_inputs.h`. Kernel features
can require an epilogue while its real strides remain unknown. The builder
still requires those strides and checks the completed descriptor against its
feature declaration. Conditional graph provenance does not become a padding
or physical-availability guarantee.

The same pure primitive builds forward descriptors and preserves their keys.
Specialized prerequisite/coef/upsample controllers, common execution state,
whole-step selection and complete state/version authority remain open.

### Pure normal-window recipes

`window_stream.h` owns the address-free descriptor codec and normal convolution
and two-input sum recipes. A recipe stores numerical geometry and mode data,
not a graph-role tag, tensor, runtime or buffer. Source row layouts bind later.
The same recipe supplies kernel selectors and executable descriptor fields.

Forward registered handlers now provide one complete recipe. One common
constructor lowers it for both internal and late boundary layouts. Separate
optional mode and descriptor callbacks no longer permit one without the other.
Captured geometry stays independent of mutable executor fields.

The primitive constructors reject invalid grids/channel chunks. Binding rejects
unknown or incomplete source layouts before building a key. Wider pool rows,
blocked inputs, bias, pointwise taps and statistics retain their existing
stream keys and argument order. Both executor families use the same pure
codec header, and standalone contracts include it directly.

The header is hashed and packaged by the existing native-header globs.
Numerical compiler sources and caches do not change. Specialized prerequisites,
backward primitive recipes, common execution state and whole-step selection
remain unfinished work.

### Normal-stage program modes before row layouts

Registered normal forward constructors declare selectors independently of
source row strides and block counts. The existing compiler catalogue converts
those selectors into engine/fragment requirements without a stream key,
command line, runtime or tensor lookup. Convolution and sum then consume the
same retained selectors when their actual layouts become available.

An unknown external/prepared input therefore delays the executable descriptor,
not these kernel requirements. Sum selection is shared with the existing grid
constructor. Full selector projection preserves geometry, source lists and
stream naming. Existing emitted-stream callers use the same selector core.

This is not a whole-step partition or an active image-loading change.
Prerequisite, backward, dW and optimizer requirements still need to join that
complete metadata schedule. Conditional layout candidates remain conditional.

### Early internal-row stream declarations

Normal convolution and sum handlers construct window stream descriptors from
source row strides and block counts, not allocated buffer targets. When every
normal input is a declared internal row value, metadata preparation retains the
complete descriptor before source/output buffers are allocated. The later
controller preserves execution order and checks actual source layouts against
that declaration before emitting the retained descriptor.

Boundary, transformed, composite and prerequisite inputs still need complete
layout declarations. Their current late path calls the same constructor after
source preparation. It does not guess a future producer's format or inspect
runtime rows during metadata preparation. Coefficient and activation transforms
retain their existing prologues. This is partial early lowering, not a complete
whole-step stream schedule or active program selection.

`lazy_graph_declared_forward_windows` counts declarations actually consumed by
execution. The existing ResNet all-five runner requires positive coverage. Pure
actual-method tests cover bias/1x1/narrow/multi-block/pool-width descriptions,
allocation-free declaration, unknown-source deferral and late layout mismatch
rejection. Full fingerprints guard exact stream order, keys and bindings.

### Declared epilogue row layouts

The global row-handoff pass can form conditional epilogue descriptors from exact
mask and dot-product reads. A shared dataflow query requires one declared output
role. Secondary, ambiguous, mutable-only, absent and view-mismatched outputs do
not become guessed primary row sources. Composite provenance uses that same
query. Canonical row extents must cover the consumer before a candidate exists.

An internal-input epilogue records its mask/dot row strides and typed descriptor
without reading future tensor data. Logical raw-producer/plane identity determines
the proposed dot phase. Execution validates the actual mask/dot widths for each
output block. A match consumes the candidate. Changed materialized formats use
the same late constructor, with unchanged targets and mask semantics.

This is conditional format handoff, not guaranteed future physical layout or
active whole-step selection. Device-value publication/lifetime authority must
replace the late materialization guard before selection can rely on it. Mask
presence still proves nothing about zero border padding.
`lazy_graph_declared_epilogue_windows` counts validated actual consumption, which
the existing ResNet gate requires. Pure tests cover writer/output identity,
canonical extents, dot phase and unknown/mismatched-format deferral.

### Early complete backward windows

A registered window constructor takes declared row inputs and explicit mask/dot
row strides. It does not inspect buffers. For an internal window with no
epilogue, metadata preparation retains the complete typed stream descriptor.
Execution appends that descriptor for each output block in the existing order.
A window with external tensor rows or unresolved mask/dot layout stays late and
uses the same constructor after preparation. A selected epilogue requires a
real positive mask stride, not an inferred padding guarantee.

`lazy_graph_declared_backward_windows` counts actual early descriptors emitted.
The ResNet all-five gate requires coverage. Pure actual-method checks guard
narrow/blocked inputs, dense/identity tap order, prologue masks, transposed
splits, explicit mask/dot widths and deliberate late admission. Full metadata-only
lowering still needs external/prerequisite/mask layouts and whole-step recipes.

### Early backward input declarations

Backward inputs made only from declared stage rows or prerequisite buffers now
project before data preparation. Dense blocks, sliced identity rows, merged
rows and four-phase upsample rows retain their exact chunk counts, row strides,
weight modes and prologue instructions. Prerequisite sources reference stable
producer-owned slots while those slots are still unallocated. Binding observes
the later allocation or replacement without retaining a stale buffer pointer.

A stage containing any external tensor-row input stays entirely late. Its actual
prepared row layout still determines the stride. Masks, auxiliary source
formats and their stream descriptors remain unfinished early-lowering work.
No graph writer, allocation, pack or sync runs during the internal projection.
`lazy_graph_declared_backward_inputs` counts early declarations consumed later.
The ResNet full-run gate requires actual coverage alongside exact fingerprints.

### Backward input instructions

The generic backward input projection reads the declared `Window.prologue` bit
for primary and extra identity inputs. It has no execution-role enum and does
not infer padding from an epilogue mask or result-publication mode.

The remaining pure planner adapter finalizes that bit before submission-local
source translation. It preserves the existing rule for selected epilogues with
local extra rows from other producer roles. An extra outside the submission
stays a finished tensor read and does not acquire a local-row padding rule.
The adapter copies the recipe, so one submission cannot mutate a cached source
recipe used elsewhere.

This removes `BackwardStage::Kind`, not the planner's `Kind` or its padding
policy. Full producer/consumer padding declarations must replace that adapter.
A mask alone does not prove that stored border rows are zero. Family-specific
state and source-form adapters, complete B4 authority and active whole-step
program selection remain open.

### Forward handler relations and effects

Coefficient handlers declare their logical producer/consumer links in metadata.
Consumers expose a coefficient-destination contract. Compatible affine handlers
expose the slope that the coefficient object can fold. Traversal, source slot,
statistics demand and single-consumer rejection preserve the existing rules.
They no longer depend on a forward execution-role enum or a handler-name test.
Missing source links reject before effects.

Sum handlers also own their existing wide plain boundary-input conversion.
Coefficient handlers own publication of saved mean/inverse-standard-deviation
copies. The common source/results controllers invoke these capabilities at the
same old preparation/publication points. No new host pass or earlier pending
input execution is introduced. The source type is shared with handlers but its
buffers/keepers remain owned by the existing execution state.

The duplicate forward `ChainStage::Kind` enum is removed. This does not remove
the planner's `Kind`, retained shape/source-form flags, planner input-padding
adapters or the two family-specific states. Those remain B2/B3 work. Complete
source layouts, active whole-step selection and general C1/D/E remain open.

The actual relation-method test uses stages without role tags. It guards direct
and compatible-affine consumers, both input slots, slopes, missing capabilities,
invalid source links and the existing multiple-consumer rejection. Full training
checks guard unchanged boundary conversions and saved-stat publication order.

### Consumer-owned coefficient placement

Before effects, each coefficient consumer declares object stride and an ordered
placement list. Each placement names the source channel block, destination
B-buffer block/object offset and saved-stat copy. Matrix inputs repeat each
source block over output buffers. Identity inputs interleave two prologue
objects and use their exact input slot, not twice that slot. Only the first
matrix output replica saves statistics. Each identity block saves its own copy.

Coefficient stream lowering and target binding consume the same declaration.
They no longer reconstruct consumer layout from `Kind`. Registered matrix and
identity handlers select the existing geometry factories. Object extents and
byte offsets are checked, and malformed slots/overflow reject before use. The
metadata retains no Tensor/BO owner. Physical writes still occur in the existing
coefficient stage, behind its normal producer barrier.

Pure layout tests apply placements to poisoned object tables, checking every
coefficient slot, untouched weight/other-input slots, output replicas and exactly
one saved-stat copy per source block. Logical coefficient relations now use
registered consumer/activation capabilities. The existing single-consumer
restriction remains. This is not multi-consumer support, complete generic source
lowering or active program selection. Those B2/B3/B5 and remaining residency
tasks stay open.

### Handler-owned forward geometry

The catalogue-selected forward handlers declare shape transforms, window modes,
logical input geometry and output channels. The common controller calls those
methods, validates the shared output grid and pads channel widths before any
data preparation. Convolution handlers declare the existing stem/im2col shape
recipe and stride/transposed modes. Max handlers declare their kernel/stride and
split-versus-pool shape choice. View/sum/coefficient handlers reuse their input
shape and channel count.

This removes `Kind` dispatch from forward geometry. The current window-family
grid anchor remains unchanged. Coefficient relations and destinations use
registered consumer contracts. Other engine families must supply their own
geometry contract, not inherit an assumed convolution grid. All actual
transforms, allocations, packs, flushes and stream order remain at their previous
execution points. Generic family state, complete metadata-only lowering and
active whole-step selection remain open.

### Single-op optimizer plans

A supported optimizer called outside captured execution builds a one-node graph
from `GraphEncoder`, then uses the shared structural plan cache and the same
registered node executor. Captured flushes use that cache too. Entries retain
immutable metadata by `structure_key`, never a live invocation or tensor owner.
Single-op calls do not increment captured flush counts or create replay arenas.
`step_plan_cache_hits` and `step_plan_cache_misses` expose actual lookup outcomes.

Successful catalogue/resource publication advances cache policy identity. Parse
failures leave both the published policy and existing entries unchanged. An
invocation retains its metadata snapshot after releasing the cache mutex.
Captured execution also retains its selected arena before leaving that mutex,
so another origin's cache pressure cannot destroy a selected execution. The
existing 64-plan soft limit, active-arena exclusion and four-arena policy remain.
Compilation, input preparation and execution never run under the cache mutex.

The node retains exact schema writes, parameter/moment reads and gradient paths.
`bind_optimizer` shares version and batch-scope binding with captured replay.
A single-op input has no preceding graph writer. Its external dW jobs bind from
the actual gradient, even with an empty parameter selection or engine-off CPU
fallback. No null invocation, independent eligibility policy or claim-all path
remains in the optimizer engine.

`Origin::Captured` and `Origin::SingleOp` distinguish execution counters.
`lazy_graph_optimizer_executions` remains captured-only.
`single_op_optimizer_executions` proves the one-node route. Existing validated
state/packing-request and planned-claim counters include both plan origins.
Their legacy names do not mean new state allocations or captured flushes.

Unsupported optimizer semantics and other engine families remain coverage/C1
work. Shared structural caching does not activate whole-step program selection
or finish C1, general operation coverage, device snapshots or NPU residency.

The registered saved-value tests require separate graph0/graph1 execution
counts. The cross-flush scope runner also runs with graph capture disabled,
requiring A1/B1 for both NPU and engine-off CPU updates. Pure binding tests guard
owned metadata, producer0, exact writer conversion, future/foreign jobs, missing
writers, empty selections and origin retention.

### Shared native graph metadata encoding

`step_plan::GraphEncoder` owns graph-local storage IDs, recursive argument
encoding and schema-declared mutable arguments. It retains complete views,
dtypes, device flags and pending markers without resolving graph storage or
retaining a tensor/BO owner. Fresh outputs still receive new IDs even when a
storage address appeared earlier. Nested tensor lists retain exact read/write
paths. The captured graph adapter still reconstructs weak written views and
publishes output/alias metadata as before.

Supported single-op optimizers now use this encoder and the registered handler,
with explicit external gradient demands and separate captured-vs-single-op
execution counters. No fabricated `DeferredNode` or guessed optimizer write
list is needed. Other single-op engines remain C1 work.

### Optimizer effects before engine admission

Registered optimizer handlers have preparation and execution phases. Preparation
validates the original gradient paths, complete list coverage, selected state
input identities and declared write paths before resolving input work. It binds
actual external gradient jobs, then preserves the declared old-value readers.
Only then may execution check engine mode, runtime availability and supported
semantics, create state or claim dW work. CPU fallback runs after the same
preparation, even with an empty engine selection.

One `BoundInvocation` pairs the immutable invocation recipe with its bound dW
inputs. A missing current-graph batch means an explicit empty scope, not claim
all. Required external job IDs still bind, so a fallback gradient reader cannot
consume a different optimizer's pending work. The context adds no tensor/BO
owner or thread-local scheduling policy. Partial NPU execution still filters
lists only after preparation has read the original paths.

The exact production-method test guards preparation before both engine and
fallback, empty/current scopes, opaque inputs, saved readers, complete validation
before effects and failure propagation without claims/writes. The registered
cross-flush scope runner also disables the optimizer engine for fresh A/B
updates. Each planned CPU optimizer must consume only its own dW and match CPU
P/M/V in both captured and single-op execution. Other per-op engines remain C1
work. Opaque callback internals,
device saved-value snapshots and full alias/layout/version authority remain
B4 work, not NPU residency.

### Scheduled optimizer node execution

Optimizer executor metadata names a registered node handler. The pure plan
retains that handler with its parameter requests. At replay the node receives
one explicit invocation containing those requests and bound batch demands.
An empty selection stays authoritative. The engine no longer reads selection
or demands through the currently running node's thread-local pointer.

The existing optimizer Node event calls its declared handler directly inside
normal deferred-node dispatch, grad-mode, device and error scopes. It does not
enter through the per-op CPU fallback hook. Partial NPU execution passes the
already-filtered parameter lists directly to the same profiled CPU fallback.
Redispatching that filtered optimizer would re-enter engine selection with the
original indices, so the node executor must not do that.

Supported per-op optimizer calls now enter through an actual one-node plan.
There is no null-invocation engine policy. Supported semantics, initialization
timing, clipping, accumulation and stream order remain unchanged. Runtime
gradient allocation/epoch
validation and complete mutation/version/read hazard authority remain B4 work.
This entry handoff is not active whole-step program selection.

`optimizer_steps.handler` reports the catalogue selection. Native publication
rejects missing, unknown and non-optimizer bindings before replacing the live
catalogue. The pure exact-executor test guards empty/partial/full selections,
catalogue handler choice, filtered fallback and exception propagation. Existing
first-state, external-scope and five-model tests require real planned executions.

### Common dW execution ownership

One output type distinguishes host-gradient tiles from an owned state-G buffer.
Both use `DwBatch` records containing runtime, immutable plan, packed operands
and completion job. Claimed state execution no longer points through `Param`.
The existing host-first/state-second/optimizer-last stream order is unchanged.
Only host-gradient passes allocate C tiles or run host unpacking. State-G passes
write the retained buffer directly. Another compatibility image still executes
before the joined submission, through the common submission service.

Prepare allocating copies and reserve item storage before claiming a job.
A later claim/preparation/emission/dispatch/unpack failure completes every
already-claimed job with the same error. Failed registry claims release the
registry lock before completion drops callback resources. The direct reader
still owns completion of its own already-running callback.

The host registry remains host-only. The optimizer still selects state jobs
through its matching gradient allocation/epoch, then uses the common execution
protocol. Moving that selection, opaque dependencies, mutation/version hazards
and optimizer authority into the declared schedule remains B4 work. The two
ordered batch groups preserve existing order, not independent scheduling policy.

The CPU contract compiles actual output records, state claim, registry claim,
emission, completion and reader shell with sanitizers. It covers mixed offsets,
state-only no-host-work behavior, retained state after parameter-entry deletion,
other-image lock release, failed plan copies and failure completion.

### State-gradient reader submissions

Reader-triggered state dW uses the same typed pass descriptors and submission
service as optimizer-joined dW. The runtime locks only program/stream preparation.
The common service owns the dispatch lease and bounded instruction pieces until
completion. Private state-reader stream joining, instruction buffers and their
separate evictor are removed. State reads now appear in actual lowered-stream
records with their original G-state keys, arguments and buffer targets.

This does not change batch admission or move dW ahead of its dependencies.
Host/state dW now share batch execution ownership and completion. Per-op
scheduling, opaque dependency resolution and full B4 mutation/version/optimizer
authority remain unfinished. The registered saved-gradient test requires one recorded
G-state stream and exact data after its parameter entry is collected.

### Saved optimizer gradient ownership

A deferred G read retains its actual state buffer and immutable channel counts.
It does not retain a raw parameter-map entry. A saved gradient can outlive its
parameter, and creating another optimizer state collects dead map entries.
The read still waits for its original dW job before synchronizing and unpacking
that buffer. It does not keep the parameter or its F/D/packing buffers alive.
P/M/V reads use the same scalar geometry traversal, without a dummy Param copy.

The CPU lifetime test compiles the actual callback, unpacker and coordinate
traversal with address/undefined sanitizers. It checks entry deletion, buffer
replacement, asymmetric shapes, unused-buffer release, dropped reads and sync
failure. The registered deferred-batch-scope hardware test keeps an unread G,
collects its parameter, creates another planned optimizer state, then requires
one deferred dW and an exact gradient against an identical earlier backward.
This ownership repair does not replace B4 mutation/version or optimizer policy.

### Scoped after-node launch

Known prerequisites now retain each base job's ID and optional producer together.
The after-node batch event binds current sequence IDs and admits only callbacks
whose complete known producer set belongs to that declared batch. Copies inherit
those records, including state-dW prerequisites. Opaque, unrelated and known-empty
CPU callbacks remain pending for their real readers, not silently dropped.

Before kicking, admitted pending host-dW jobs receive the same bound claim data
used by optimizer consumers. Their reader path cannot widen the batch. The
pending launcher queue is weak because destination allocations own unstarted
jobs; the ready queue owns selected work. Dead pending entries expire without
retaining resources. Direct per-op kicks keep their compatibility behavior.

The plan therefore owns current-graph after-node admission as well as optimizer
host-dW admission. Host/state dW share joined execution ownership. State-job
selection still uses live gradient allocation/epoch checks. Opaque/per-op
dependencies, full mutation/version hazards and active whole-step selection
remain unfinished.

### Native compiler service

`program_compiler.h` consumes the coordinator's selected jobs, then asks the
coordinator again after checked ready/conflict publication. Once the partition
is ready it lowers every missing selected stream, not only each image's bootstrap
seed. All streams use that image's measured final static ABI.

Each configured service owns immutable cache/source/command inputs, a lazy
worker pool and deduplicated futures. Concurrent callers share work. Workers
use the existing global compiler slot budget. Ordinary errors stay exceptions,
not resource cuts. A nonzero child exit is accepted only with a fully checked
resource conflict. Missing or removed results fail rather than spin on a cached
future. Reconfiguration preserves a service held by an existing caller, and
shutdown drains owned work.

Children start through `posix_spawn` with literal argv values and one owned log
per job. No shell, fork, Python callback or NPU context is used by a worker.
The Python entry point releases the GIL before waiting. Graph callers must also
release graph/runtime locks before waiting on cold work.

Replay keys and compiler filenames are distinct. Catalogue fields `prefix` and
`submission_prefix` translate compatibility names such as `dw:<key>` to
`dw_<key>.bin`. This translation is migration data, not a new fixed family
boundary. `xdna_tools.design_sources.program_source_identity` supplies the same
source/toolchain identity at runtime configuration and compiler publication.
No new environment switch selects this service.

Shared progress integration passes queue/wait contracts, full regression and
the unchanged strict five-model gate on the corrected prologue.

Native queue events also feed the shared build progress and public wait barrier.
Pending counts cover all queued families and native program jobs, not a sum of
two compatibility runtimes. Each unique job reports ready, verified conflict or
failure once. Conflicts are compiler feedback, not a claim that an operation
must use the CPU. `wait_for_builds()` means currently queued work is finished,
not that a whole graph is supported or no later composition will be requested.
`tests/run_program_build_wait.py` holds a fake compiler on a pipe and checks the
public timeout/wait API, deduplication and conflict replanning without NPU execution.

`tests/test_program_compiler.py` checks concurrent deduplication, typed-conflict
replanning, all selected stream builds, warm reuse, removed files and ordinary
child failures with non-executed fixtures. `tests/run_program_compiler.py` uses
actual warm programs, missing shape streams and one deliberately cold dW image.
These checks compile only. They do not activate selected programs in training.

Verified results: real cold dW construction, warm three-engine reuse and one
missing shape stream pass. All family and generic cached instructions and core
ELF/data/stack observations remain exact. All 20 managed build checks,
mixed-engine numerics, full regression, six-step ResNet18 and quick_check pass.
Offline discovery has 150 passes and the same two missing-pytest import errors.
The retained earlier five-model exact comparison is not a fresh training run
or a fix for the intermittent StyleNet issue.

The active graph caller still needs lowering separated from loading, including
phase/pool pre-runs. B2/B3 term-based generic stages and B4 unified scheduling
remain open. Production window/dW/Adam/submission contexts now use the leases
above. Older holders and capacity-pressure policy still need integration. C1 per-op
plans, D general head/loss/optimizer/layout coverage and E cleanup/evaluation
also remain open. The compiler service itself did not fix the pre-fix
StyleNet issue; the prologue ownership correction did.

### Verified composition failures

`program_resources.ResourceOverflow` carries a typed resource conflict with the
measured requirement, hardware capacity and link or placement evidence. Other
compiler failures remain errors, not partition boundaries. The generic builder
re-links at the measured stack before recording code overflow, because changing
placement can change code size. An initial storage proposal alone is not cached
as a verified conflict.

A final-stack re-link can fail before it produces an ELF when kernel globals
exceed data memory. The generic builder recognizes only explicit pinned-linker
`.data`/`.bss` overflow diagnostics after a complete 32-core measured probe.
A failed link can cancel the remaining cores, so a subset of final scripts is
sufficient. Every attempted core must have the actual 64-KiB region end, the
measured stack reservation and its core object. The conflict records script/object hashes and the diagnostic.
Parallel linker output does not identify a core, so the smallest reported
excess is an explicit proven lower bound, not an invented exact maximum.
Missing inputs, foreign capacities and unrelated errors remain build errors.

Actual observed zoo requests exercise this feedback. The autoencoder's selected
window/copy/dW union verifies. The full state-containing unions require at least
65920 or 65984 B of core data memory, past 65536 B. Their cached outcomes make
the chooser request smaller compositions instead of publishing a guessed cut.
Generic mixed-engine numerics and all 20 managed build checks pass. The last
current-native broad regression remains valid and was not repeated for this
generic-only failure-handling change.

A rejected composition writes `program.conflict.json` under the same image lock.
It includes source/toolchain identity, engine request, initial storage proposal
identity and stream contract. Changing frames under the same engine variant
cannot reuse another proposal's conflict. A later
attempt with the same inputs returns that conflict without compiling again.
Mismatched or malformed evidence fails closed. No image or ready stream is
published for a rejected composition. This record supplies Case A facts to the
native partition. It does not turn a missing engine or an unknown compiler error
into permission to split.

### Catalogue program requests

`program_catalogue.py` declares cold requests and the five-pointer runtime ABI.
Requests distinguish selected window engines/fragments, dW and optimizer/pack.
They reject unknown fields, engines, attachments and duplicate engine instances.
Their identity includes target, profile, engine variants and dispatch order.
Neither a compiler import nor an existing resource report defines this contract.
`planner_catalogue.catalogue()` exports it alongside the current lowerings.

`program_streams.py` builds any requested family's stream through that contract:
`--out ROOT --request JSON conv3x3w|conv3x3w_dw|adam <shape options>`.
It stores programs at `ROOT/<source-toolchain-id>/<request-id>/`. The verified
report carries the cold contract and final static ABI identity. A cached image
with a different contract fails before stream lowering. Streams for different
requests cannot share files even when their shape keys match.

The adapters keep the existing numerical argument order. dW adds two unused or
private arguments to its three numerical pointers. Every family reserves region
one of argument four for the same private completion BO. Window statistics use
bf16 element offsets, optimizer packing uses bytes. The host contract specifies
byte addresses, not a numerical tensor dtype.

`tests/build_shared_program_hw.py --catalogue --optimizer --window-engines conv
--window-program none` emits the independently built family streams as well as
mixed-order checks. `tests/run_shared_program_hw.py` joins the catalogue streams
with direct rows and canonical gradient state. `tests/run_program_streams_build.py`
checks cold construction, request isolation and boundary validation without NPU
execution. All fourteen managed publication/contract checks pass. The independently
lowered catalogue sequence passes three changed-input/scalar steps with the same
gradient, optimizer and exact pack results as the constructor proof. The native
planner compatibility test passes. Native program selection is still unchanged.

The production conv builder still uses its static FIFO profile, so the partition
still reports a data-path boundary against the shared weight-update profile.
Memory feasibility must use the composed image's measured stack and data
placement, not the older 8 KB Adam stack reservation alone.

Instruction buffers share the driver's limited heap. A replay arena can stay
active for an entire training flush, but that does not keep every one of its
completed submissions in flight. Each replay record now owns its instruction
BOs under a mutex held through dispatch completion. `instruction_cache.h`
owns that record and eviction policy. Eviction prefers inactive graphs, then
older completed records within active flushes. The submitting thread skips its
own locked record. Stable shared handles and a separate arena-list mutex prevent
eviction from racing vector growth or replay. A failed upload invalidates its
signature before changing buffers. Once an arena owns a program's streams, the
older non-arena copy is redundant and freed. `tests/test_instruction_cache.py`
compiles a small CPU-only check of concurrent ownership, eviction order, stable
handles and partial uploads. It needs no XRT runtime or NPU.

### dW operands read in place

The dW has no prologue, so it reads only rows that hold 0 at the grid's
padding positions and margins (`XdnaConvRows::zero_padding`,
`conv_direct_input`):

- Activation copy stages (`dw_input` in the planner): a sum stage with the
  scalar operation `act` writes act(BN(z)) for a 1-strip native dW's X.
  In-place activations (`relu_`) get one too. A 1x1 stride-1 dW counts as
  native: `dw_by_3x3` runs it as the centre tap of the 3x3 dW of the same X
  (`Center`), so it reads the same rows (`run_center_dw_rows.py`). A
  transposed 4x4 stride-2 dW is the 3x3 dW with the conv's input as its dY
  (`TransposedPhases`), so the same rows serve as dY (`run_phase_rows_dw.py`).
  Its X (the gradient's phases) comes from the transposed dX stage: when
  the planner sees that dW (`transposed_dw_phases`), that stage writes the
  gradient's phases with the phase run instead of the split
  (`TransposedSplit::phases`). The split is DMA only and leaves the half
  grid's padding unwritten; the phase run writes every position, the padding
  0 (identity prologue). The rows are attached to the gradient
  (`XdnaPhaseRows`) and the dW reads them in place, as `PaddedPhases` when the
  gradient is not whole 64-channel chunks (a decoder's 32 or 3 channels). One
  gradient block only (C <= 128), as the transposed dX stage, and no wide
  gradient grid (W <= 64: the phase mode reads packed windows). TODO: a wide
  gradient (conv_autoencoder's last decoder conv, 128 x 128) keeps the split
  and its dW the host phase split; needs a wide phase mode in the design.
- Sum stage outputs (adds, products, differences, an activation copy, a loss
  gradient) are zero-padded rows with zero padded channels: each source's
  prologue zeroes the padding positions and the channels past its own
  (`results_rows`). So a narrow head's dW reads a 1- or 3-channel loss
  gradient as dY in place (`run_loss_dy_rows.py`). An `aten::mse_loss` node is
  one host op, so its backward still packs (TODO: a catalogue lowering of
  `mse_loss` / `mse_loss_backward` into sum stages).
- Channel sums (`aten::sum.IntList_out`, axis 1 or -3, `keepdim=True`,
  BF16 input/output) use the `channel_sum` tile-output attachment. It reduces
  the source channel range in FP32, rounds once to BF16, and exports channel
  0 with zero padding/channels. Raw producer rows stay unchanged. The sum
  shares its conv or one-plane elementwise producer's pass and publication
  lifecycle, including out= writes. No host reduction or extra tensor pass.
  Integer power-of-two scaling follows each addition, not the whole row:
  fixed row scaling discarded tiny terms after large cancellation in the
  private arithmetic proof. Tests cover arbitrary narrow/odd/wide channels
  up to 128, both tile halves, padding, cancellation and non-finite values.
  TODO: multi-block producers need FP32 partials across tiles before the
  final BF16 round. Other axes/output dtypes/dropped dimensions need their
  own layout recipe. Revisit when such a reduction reaches a stage, not by
  interpreting its missing attachment as a permanent CPU placement.
- `log_sigmoid_forward` exports its value and the BF16 `exp(-abs(x))` buffer
  used by `log_sigmoid_backward`. Keep their output roles together. Publish
  fresh tuple results through `finish_node`, not the out= alias publisher.
  The value uses the stable `min(x, 0) - log1p(exp(-abs(x)))` form, with
  exponent-preserving BF16 tails and a degree-eleven logarithm series.
  Both results share the `log_sigmoid` fragment. Scalar BF16 rounding and
  exponential/reciprocal work are shared with the existing unary math.
- Unary output placement first respects the four-drain queue limit. It then
  asks the native compiler service about the complete producer request.
  A compatible verified image keeps the exports attached. An exact verified
  resource conflict moves the last logical output group to a materialize
  stage over the producer's NPU rows. Value and saved buffer never split.
  The normal whole-step chooser selects its program. No host row pack or
  independent unary scheduler is added. Ordinary compiler failures retain
  the existing whole-step fallback, never become resource-split evidence.
  TODO: lower `log_sigmoid_backward` and secondary-output row handoffs through
  the catalogue. Until then, general log-sigmoid backward reads the exported
  saved buffer on the host. BCE uses its existing sigmoid-based backward.
- A mean or FP32 sum of unary output rows uses the existing sum/combine
  engine with a masked identity source and constant ones. The pass owns its
  scratch rows and per-channel statistics. Read back only those statistics,
  not the unary tensor. Sum/combine producers still collect statistics in
  their own stream. Keep the real source row stride when a narrow unary
  export occupies a wider producer layout. This covers L1's `abs -> mean`
  without making exports and statistics share an incompatible tile drain.
- Wide grids: a stride-1 dW on a grid wider than one packed window (W > 64)
  runs as one wide strip (`dw_stream::geometry`, `kMaxPackedWp`), not as
  strips. The kernel reads its windows at dy * wp, so only the rows past the
  last group grow with wp (`dw_stream::direct_tail`,
  `weight_update.direct_tail`); the packed format still needs wp <= 66, so an
  operand not in NPU rows is written by the host as zero-padded rows of all
  its chunks (`x_host` / `d_host`, `xdna_rows_pack_segments_bf16`). A lazy
  operand is written from its sources, as the strip pack does, never through
  the tensor's host bytes: materializing a unet-style upsample + cat X dropped
  the 48-grid rows the backward still read, which then cost one more host-row
  pack per step. Test: `run_wide_dw_rows.py` (W 96, 128, upsample + cat).
- Narrow dW operands: rows of a tensor whose channels end inside its last
  64-channel chunk on an 8-channel boundary (unet's 32-channel layers) are
  read in place (`conv_direct_input(.., partial_chunks)`, the planner's
  activation copies too). bfp16 blocks are 8 channels, and in the dW sum over
  pixels a padded X channel only reaches gradient columns past cin, a padded
  dY channel only rows past cout, which the unpack drops. Only dW operands:
  a conv reading such rows would sum the padded channels.
- Input copies of convs that read cat / upsample parts (`Stage::copy_input`):
  when a 1-strip native dW reads such a conv's input as X and every part spans
  whole 128-channel blocks, the conv stage also writes one sum-engine copy per
  input block (the part times ones, its prologue applied, after the merges of
  upsampled parts). The copy becomes the input's value once the submission
  completes. The write epoch stays: the data does not change, only its form
  (`run_cat_copy_rows.py`). Narrow parts (unet's 192 = 128 + 64, 96 = 64 +
  32): one copy per 64-channel chunk, written at its channel offset into
  block rows (the sum's output row stride, `_o`). Every part but the last must
  be whole chunks, the last whole 8-channel groups: the dW drops the padded
  columns. A part whose prologue a coefficient stage writes gets no copy (its
  objects exist only in the conv's own B buffers). A last part that is a host
  tensor (style_net's and the lab models' 3-channel image: 195 = 128 + 64 + 3)
  is copied from its host rows, whose padded channels are 0, so the copy's
  rows carry `XdnaConvRows::zero_channels` and the dW reads a channel count
  that ends inside a bfp16 group (zeros do not move the group's exponent).
  Other boundary parts keep the host pack. TODO(step 7): a backward stage reading
  a gradient slice at a 64-channel offset (64 + 32: c1's dY arrives as 32-wide
  per-op rows).
- A dX of a finished dY, and an epilogue stage reading a finished tensor
  (its primary gradient or an extra term), apply an identity prologue: NPU
  rows of an earlier stage hold junk at the padding rows, and the prologue
  zeroes them, so the stage reads those rows in place instead of copying the
  tensor to the host and packing it (`grad_rows`). lab04's perceptual-loss
  gradients into VGG take this path.
- The ones source of an act copy or an x op c stage (x * 1, then x's
  prologue) is one constant buffer per shape and row geometry, packed once per
  process outside the replay arena (`ones_host_rows`). Packed per submission
  it was half of lab04's host row packs (30 -> 14 per step). The debug log
  (`XDNA_LAZY_GRAPH_DEBUG`) names the stage that reads each remaining host
  rows pack ("lazy sources of #N", then "lazy host rows").
- All of this needs the forward and its backward in one graph: the planner
  only places a copy when it sees the dW that reads it. A mid-step `.item()`
  ran everything pending, so torchvision's `Normalize` (it checks
  `(std == 0).any()` in the forward) split the lab models' steps and left
  every activation X on the host (lab02: 18 dW host packs per step, now 3).
  `scalar_read_isolated` lets such a read run only its own dependency
  closure when that closure was recorded after every other pending node (a
  value just computed while the step is still being recorded) and no other
  pending node depends on it. A step-end `loss.item()` after the backward and
  the optimizer still runs everything (`run_isolated_scalar_read.py`). The
  bigger graph also exposed a join that published an out= result before the
  host node that makes the target storage (Normalize's `sub_` into a clone):
  `can_join` now also checks the stage's write targets.
  TODO(step 7): a read that does need pending forward work (logging an
  intermediate value) still splits the step. Needs cross-flush planning (the
  previous step's later flushes as the readers). Revisit: a model doing so.
- BatchNorm-backward sum outputs (both sources through an enabled prologue).
- Max pool outputs: the max engine's output tile holds the max over whatever
  the taps read at padding pixels. `max_mask` (`conv3x3w_kernel.cc`, selected
  max programs) zeroes the tile's rows at padding pixels and past the grid in
  both halves (max and index) before the tile leaves. `prologue_window`
  stores the window's group and grid geometry into `state[3..7]` for it.
  `results_pool` then publishes the rows as zero-padded. The `pool_unit`
  fallback does not mask (TODO when a dW reads its rows). Tests:
  `run_conv3x3w_max_hw.py` (padding rows are 0), `run_pool_rows_dw.py`.
- Act-backward epilogue rows: `epilogue_half` stores g masked to the valid
  pixels, so no-BatchNorm nets' dY needs no pack
  (`run_epilogue_semantics.py`).
- Rows wider than 128 channels are 128-channel blocks `block_stride` apart.
  The dW stream key carries the block stride (`_xb` / `_db`): chunk c sits in
  block 64 c / 128.
- Stride-2 X: when a planned dW reads a stride-2 conv's input
  (`dw_phase_input`, `Stage::phase_rows`), the forward makes the input's
  phases with the phase run instead of the split. The split is DMA only and
  leaves the half grid's pads unwritten. The phase run writes every position
  and applies the producer's prologue. The rows (phase 2a + b at channel
  (2a + b) C) are attached to the input (`XdnaPhaseRows`). The 3x3 stride-2
  dW reads all of them, the 1x1 stride-2 dW (`Phase00`) reads phase (0, 0),
  and the 4x4 stride-2 dW (`Phases`: the 3x3 dW of the four phases as
  channels, `phase_channels`' order) reads all of them. The conv must share a
  submission with its output grid (a lone one runs as a one-node plan, which
  has no later dW). Rows narrower than `dw_stream::kMaxDirectRowStride`
  channels (one core step of rows below 2^20 words: each dW group is its own
  task at its own base offset). A narrower C (conv_autoencoder's 32-channel
  4x4 conv) is padded per phase to 64 channels by the phase run (rows of 256,
  the extra channels 0): only the 4x4 dW reads them, as 256 channels
  (`PaddedPhases`, the declared alternative `Choices::padded`), and its remap
  takes C per phase at a stride of 64. The other readers still need C a
  multiple of 64. Test: `run_phase_rows_dw.py`.

The masked store costs no program memory. The act-backward mask follows
torch for NaN and infinite pre-activations: ReLU (`threshold_backward` on the
result) passes dz where z is NaN and gives exactly 0 where z <= 0; LeakyReLU
(`leaky_relu_backward`) takes dz * slope for a NaN z. `epilogue_half`
classifies z by its bf16 bits with signed int16 compares; bit 0 of the
prologue header's slope word marks ReLU. Test: `run_nan_mask.py`.

## Architecture and reference

- [Runtime behavior](usage.md#runtime-behavior): import effects and user-visible controls.
- [Device architecture](xdna-device-architecture.md): tensor storage, coherency and dispatch.
- [Environment variables](MODES_AUDIT.md): defaults, overrides and removed experiments.
- [Optimization log](OPTIMIZATION_LOG.md): historical measurements and decisions.
- [Full-frame backward design](fullframe-conv-backward-plan.md): the specialized decoder path.

The main implementation lives in [device.py](../xdna_train/device.py),
[torch_xdna_device.cpp](../xdna_train/_native/torch_xdna_device.cpp) (which includes the step
planner, [step_planner.inc](../xdna_train/_native/step_planner.inc), and the chain executors,
[chain_executor.inc](../xdna_train/_native/chain_executor.inc)) and
[conv_pack.cpp](../xdna_train/_native/conv_pack.cpp). Kernel generators are in
[_designs](../xdna_train/_designs/).

For a contribution, include a small regression test for changed behavior and
reproducible full-step measurements for performance changes. Report failures with
a minimal example, input shapes/dtypes, environment settings and the output of
`python -m xdna_train`.
