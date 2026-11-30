# Tagged window outputs

`window_output.TileOutputs` finalizes a producer tile without changing its
engine loop. A window selection that names `tanh`, `sigmoid`, `clamp` or
their backwards (`engine_catalogue.UNARY_OUTPUTS`) builds the production
window engine with this controller. Convolution, sum and materialize accept
these fragments. Production streams can request exports (below). The planner
lowers forward tanh, sigmoid and clamp, and the tanh and sigmoid backwards,
onto them (Graph lowering). Clamp backward lowers in step 4: autograd
decomposes it into comparisons and `where`.

## Production binding

- `ProgramSelection.output_mask` sets the compiled unary operations. Zero emits
  no controller, no export kernels and no extra storage. The generated program
  is then unchanged.
- `window_storage(outputs=True)` adds one 512-bf16 `export_part` core frame.
  The four control words follow the sum block in persistent core memory.
- `WindowStage.bind` creates part locks 8 (free) and 9 (full). The stream reads
  them from `ProgramImage.engine_resources("window")["export_parts"]` and must
  reset them, like the other stage locks, for each dispatch.
- `create_window_worker(..., outputs=...)` resets the control words once per
  dispatch and wraps only the tap walk and the window transform. The tap
  wrapper applies the legacy epilogue and statistics after it decodes the
  parameter object. Sum tails, coefficients, dummy objects and phase/pool keep
  the raw ports.
- The core B depth stays 2. The production clamp image fits at 13,712 code
  bytes, 1,024 stack bytes and a 64,896-byte data end per core.

## Production export streams

`conv3x3w.stream_schedule(exports=N, tanh=, sigmoid=, clamp=)` (key suffix
`_zN` plus `t`, `s`, `c`) makes a stream whose producer tiles leave only as
tagged exports:

- Each tile reads one more B object, the tag-7 packet. It follows the tile's
  other objects, in the slot the legacy epilogue object uses. Exports and the
  legacy epilogue are exclusive per stream.
- Export j lands in C region j (`1 << 27` elements each). It has the raw
  tile's row layout, so the host binds each region to its own tensor. The raw
  tile is not drained. A Copy export writes it when a consumer needs it.
- Each iteration queues N C drains per shim channel. N is at most 4 (queue
  depth), and the groups in flight drop to `4 // N`.
- The core C channel sends 16 row-major 1 KB parts per export tile from the
  `export_part` slot on part locks 9 (full) -> 8 (free). The stream resets
  them to 1 free / 0 full for each dispatch. Streams without exports run on
  the same image and leave these locks alone.
- `tanh`, `sigmoid` and `clamp` are catalogue attachment selectors
  (`WINDOW_STREAM_ATTACHMENTS`, native `kWindowFields`). Each names an
  operation the packets may request, so the selected image must compile its
  fragment, otherwise the schedule rejects the stream. `exports` is a count,
  not a selector.
- Plain conv, narrow conv, sum (with or without its prologue, one
  64-channel plane), and materialize accept exports. A prologue sum's B
  objects per iteration are the sources' prologue objects, then the packet.
  Its `rtp[RTP_CORE]` already holds the doubled core origin, so its packet
  takes `core_scale` 1 (`window_exports::tile_shape`). With scale 2 the
  exporter's row base doubled and later rows came out zero. Materialize without a prologue is the standalone unary stage
  (rows -> f -> rows). Statistics, coefficients, epilogues, phase, pool, max,
  merge, split and fold streams reject them.

Hardware proof (one image `conv+sum+materialize` with `tanh+clamp`, 3 exports
per stream, Copy/tanh/clamp, 32 workers, 3 replays each):

```sh
python tests/build_window_exports_hw.py ROOT          # managed IRON Python
python3 tests/run_window_exports_hw.py IMAGE_DIR HOST_DIR RUN_DIR
python tests/check_window_exports.py IMAGE_DIR RUN_DIR  # training Python
```

HOST_DIR holds `unary_exports_host.so` and `window_exports_host.so`, built with
`g++ -std=c++17 -O2 -shared -fPIC -Ixdna_train/_native` from the matching
`tests/*.cc`. The checker compares each export against the raw tile of the
plain stream of the same producer on the same image (materialize: its input
rows). Measured (generic identity 0bb296d5bf6af47b): all 12 exports exact, tanh 0 ULP, padding rows and pixels past
`total` zero, inputs and guards unchanged. The image fits at 14,832 code
bytes, 960 stack bytes and a 63,744-byte data end per core. The `conv1x1` case
(classes `0,1,0,0,0`) adds a 1x1 producer: 15 exports exact (generic 25837e1e7e155475).
In the executor a 1x1 conv's B objects come from their own branch (`k1`), which
must end with the packet like the dense branch: without it the core waits for
the packet and the dispatch times out.

## Graph lowering

- `planner_catalogue` lowering `unary` takes `aten::tanh.out`,
  `aten::sigmoid.out` and `aten::clamp.out`. Its input is a conv stage's
  output or a channel slice of it (`step_plan::channel_slice`), so lab04's
  `tanh(out[:, :3])` and `sigmoid(out[:, 3:4])` are two exports of the head
  conv. The stage joins the conv's forward submission.
- The planner keeps the op on the host, with a reason, when no export tile
  exists:
  - the producer is not a plain one-block 3x3 or 1x1 conv (a 1x1, pad 0, is
    the same window stream with only its centre tap, lab04's output head);
  - the producer has 3 exports already (Copy plus 3 fill the C queue);
  - the producer feeds a BatchNorm (statistics and exports are exclusive per
    stream). The first reader in graph order keeps the conv.
- The forward executor (`window.unary`) has no stream of its own:
  - `describe_normal_window` adds the exports and their selectors to the
    conv's descriptor, so image selection sees the fragments.
  - Export 0 is a Copy of the conv's own rows. It keeps C region 0, so the
    conv's other readers are unchanged. Unary stage j takes C region j.
  - `host_conv` writes the packet (`window_exports::write_packet`) as the last
    B object.
  - The result keeps the conv's row stride and publishes into the op's `out=`
    allocation.
- A failed image choice runs that structure's chains on the host.

### Log-sigmoid backward

- The catalogue accepts fresh and `grad_input` results. The plan retains
  original input argument 1 and actual saved buffer argument 2 as distinct
  reads. An altered buffer is valid input, not permission to recompute it.
- `log_sigmoid_backward` uses export bit 2048 and mode 15. Its export suffix
  includes `G` within `_zN...`. `_qS` names the input stride and `_QB` names
  the independent buffer stride, in BF16 elements. Both use argument 3,
  virtual regions 0 and 1.
- The packet declares two saved windows. With B held, preserve the first
  window's sign predicates in B's first 1024 local bytes, release A, then
  acquire the real buffer window. Export records start at word 256, outside
  that scratch range. Release B only after every export. Modes with zero or
  one saved window keep their existing protocol. Mixed one/two-window
  derivative packets reject before writing.
- A finished gradient uses the materialize producer, with no BFP16 identity
  requantization. Its physical output rows are 128-wide even for narrow
  logical results. A real dense dX producer can host the derivative directly.
- Original-input and buffer slices reuse the common channel-projection pass.
  Each read retains its own full parent, writer, allocation stamp and channel
  range. The bounded publication store holds the parent until the consumer
  finishes. DMA reads the aligned parent, never an odd channel offset.
  Projection prefixes remain distinct even when both slices share storage.
- Finished log-sigmoid gradient slices reuse that projection lifecycle too.
  The gradient prefix precedes the two saved-value prefixes. Its compact rows
  bind directly as a materialize input, without a graph tensor or host sync.
  `gradient1` checks three different channel slices of one parent, exact
  derivatives and only one external-image pack.
- Ready inputs from an earlier flush use `Boundary{reader,argument}`,
  not a fabricated graph writer. Metadata reads only the ready raw sidecar and
  retains full parent geometry plus a weak allocation stamp. The bounded store
  captures that exact version before graph effects and releases its buffer at
  the last consumer. A changed version, missing parent or pending value rejects.
  Forward elementwise declarations distinguish a known graph-parent range from
  an external read awaiting real parent metadata. They never infer parent
  extent from the partial view. Both executor families share the ready-parent
  parser and bounded capture. Unknown external layouts keep named fallback.
- Fresh value/buffer results declare separate output roles with the same row
  geometry. Bounded capture uses the requested result index, never output 0
  as a substitute. `secondary1` projects a slice of the actual forward buffer
  while gradient and original-input slices come from its convolution parent.
  Whole forward consumers retain the same explicit output reference. A host
  reader may drop the live sidecar, but not the requested saved rows.
  `secondary_whole` checks exact later arithmetic with no buffer repack.
- `tests/run_log_sigmoid_backward_hw.py` covers fresh C3, aliased C65,
  fused dX C64, original C1-of-C4, two distinct C1 slices of one parent, and
  real forward-buffer autograd. Derivative bits are exact. The all-worker
  protocol fixture also covers independent 64/128 and 256/128 saved strides.
  External inputs without ready raw parent rows and complete saved
  version/dependency authority remain unfinished.

### Backwards

- `tanh_backward.grad_input` and `sigmoid_backward.grad_input` take the
  `activation_backward` check. Their mask is `backward_mask::Unary`: the saved
  forward output (argument 1) is read where a ReLU backward reads its result.
- The stage is the same identity window pass as an activation backward, with
  one export (the derivative, C region 0) in place of the legacy epilogue. It
  has no statistic sums, so a BatchNorm backward of it stays on the host.
- The stream's `saved` option (`_qS`, the saved rows' row stride) sends one
  saved window per tile on the A channel (`e_tap`, like the epilogue's x). The
  packet's header word 14 tells the controller to acquire it after the packet.
  Forward exports pass an unread, unlocked view of the cursor's window
  instead. Both cases share one export call site: a second copy of the
  export loop cost 1.9 KB of core code.
- The gradient enters through the identity matmul, so its A operand is bfp16
  like every identity pass: per pixel, 8 channels share the block maximum's
  exponent, rounded to nearest (a maximum that rounds to 128 takes the next
  exponent). Small gradients beside a large one lose low bits (measured: 18
  bf16 ULP on lab04's head against torch on the raw gradient, 0 against torch
  on the rounded one). The derivative math itself is exact.
- The result publishes into the node's `out=` allocation
  (`backward_results::OutRows`).
- A unary backward alone in a submission still dispatches: it is NPU work the
  per-op path would run on the host. TODO: lab04's two backwards run as two
  single-stage dispatches, and the slice-backward and add that merge them
  into the conv's gradient stay on the host. Step 4's two-input elementwise
  engine and the loss engine join them into one chain.

## Ownership and ordering

- Keep the original `TilePort` for reduction tails and auxiliary engines.
- Wrap only the producer's output port. Each emitted producer loop needs its
  own wrapper because its acquired tile is a distinct compiler value.
- Acquire the parameter object before a saved window. Forward exports have no
  saved window. The old saved-window-first order would wait for missing input.
- Tag 0 uses the existing saved-window and optional dot-phase arithmetic. It
  publishes the raw tile and later drains sums through the original port.
- Tag 7 keeps the raw tile immutable. It writes each independent export through
  one separately locked 512-bf16 row-major slot, then recycles the raw tile
  without signalling raw-output readiness.
- A stage without an attachment publishes its raw tile without reading another
  parameter object.
- The common all-worker completion barrier must finish before another stage
  changes parameters, descriptors or lock counts.

The five control words mean legacy action, export action, export count,
producer tile index and saved window (backward exports). The decoder writes
all but the tile index. Initialize the
counter once at dispatch entry. It is not a new numerical RTP allocation.

The host must validate a uniform stage action and matching DMA transfers before
upload. Tag 7 packets come from `unary_parameters::write`, including explicit
producer geometry and requested-operation checks. A materialize/sum binding
without legacy saved-value support must not accept a legacy epilogue request.
Unknown tags are not executable actions. The decoder is not a packet validator.

## Reproducible hardware proof

Use the managed IRON Python to build:

```sh
python tests/build_unary_exports_array_hw.py OUT/program 2 OUT/host.so 4 conv+materialize --tagged-controller
```

The fixture builds `shared_engines.window_engine` with the selection
`conv+materialize` / `epilogue+clamp`. Only its DMA program is test code.

Build `OUT/host.so` from `tests/unary_exports_host.cc` and
`OUT/legacy_host.so` from `tests/window_output_legacy_host.cc`, with
`xdna_train/_native` on the C++ include path. Generate references with the
training Python:

```sh
python tests/unary_exports_array_reference.py OUT/program
python tests/window_output_legacy_reference.py OUT/program
```

Run `tests/run_window_output_array_hw.py OUT/program` with system Python and
`pyxrt`. It loads one image and alternates 21 dispatches across all 32 workers:
narrow/wide convolution, copy, sum, plain legacy convolution, saved-value
activation backward and a separate dot phase. Legacy parameters and saved
inputs change across three rounds. It checks exact raw outputs and sums,
projected clamp outputs within one bf16 ULP, guards and immutable input bytes.

Measured linked images per core (code / stack / data end, bytes):

| Engines | Fragments | Result |
|---|---|---|
| conv+materialize | epilogue+clamp | 13,712 / 1,024 / 64,896 |
| conv+materialize | tanh | 13,856 / 960 / 63,744 |
| conv+materialize | sigmoid | 13,392 / 640 / 63,424 |
| conv | tanh+sigmoid+clamp | 15,040 / 1,664 / 64,448 |
| conv | epilogue+tanh | 14,736 / 960 / 64,832 |
| conv+materialize | epilogue+tanh | code 17,472, rejected |
| conv+materialize | tanh+sigmoid | code 16,704, rejected |
| conv | epilogue+tanh+sigmoid | code 17,584, rejected |

The unary forward math stays out of line (`noinline`). Inlined into the
512-value export loop, the compiler spilled its vectors: the tanh frame grew
from 704 to 4,416 bytes and overflowed core data. A rejected request is one
image that does not fit. The planner must split it into compatible images,
for example forward exports apart from the legacy backward epilogue.

TODO: each producer loop emits its own copy of the controller, so a
materialize loop adds about 2.7 KB of code. One shared release routine would
leave more room for attachments. Revisit when a needed request is rejected for
code. The scalar per-lane gather and rounding paths are a second candidate.
Trigger met (2026-11-09): since the act-copy stages (combine loop, about
3.8 KB per image), conv_autoencoder needs 3 images per step instead of 2:
the conv + combine + copy union with prologue, epilogue and sigmoid backward
needs 18,592 B of code (20,352 with dW). Scheduled with step 8 (one more
program switch, no missing coverage).
Resource limits stay at 16,384 code
bytes and 65,536 data bytes. Retain each actual compiler conflict instead of
turning this fixture's operation set into a permanent forward/backward or
engine boundary. This proof does not establish new graph coverage or a
performance result.

## Channel placement records

`ChannelSpan` mode 16 copies a range of at most 128 channels across two
adjacent physical blocks. Materialize supplies the first block. The existing
saved-window port supplies the next block. The renderer selects integer bits
from one source or the other, including NaN payloads and signed zero. It does
not sum partial values. The packet validates both logical extents before any
write and requests one saved window. Two-saved derivatives cannot share it.

The `channel_layout` attachment selects bit 1024 and stream suffix `P`.
`ChannelPlace` uses mode 12: the normal source range plus a destination channel
in record word 3. It copies BF16 bits and zeroes every unmapped or invalid lane.
`ChannelZero` uses mode 13 and emits a separate all-zero value. Neither mode
reads a saved window. Ordinary mode-0 Copy encoding and behavior stay unchanged.

The renderer uses the same 512-value output slot and declared producer geometry.
Source and destination ranges must fit that 64- or 128-channel tile. A logical
parent view does not prove allocation extent or permit a partial-storage
sidecar replacement. Event-time write proofs and written-value references are
described in `channel_writes.md`. These records are not yet called by a graph
lowerer.

## Logical publication

A physical export can finish before its graph node. `stage_node_results` keeps
its producer rows on that node without changing the output target or marking
the node complete. The normal node executor publishes those rows at the
original event, under the original dispatch context. It rebuilds weak output
arguments through `node_arguments`, as ordinary execution does.

Aliased returns use their declared argument index, not an assumed argument 0.
Before changing any destination, publication validates every complete target
view and prepares independent row metadata. It finishes old pending writes and
preserves old dependent values before installing new rows and advancing the
write epoch. Fresh returns still use the normal `adopt_result` path. No storage
or data pointer is replaced for an aliased return.

Only exact whole-storage contiguous bf16 four-dimensional destinations are
supported by this row publication path. A partial or strided destination cannot
replace a storage-wide lazy value. Such writes need a device scatter or a
per-view storage protocol. Reject them before selecting this attachment, rather
than publish the wrong view. Production unary lowering does not stage these
results yet.
