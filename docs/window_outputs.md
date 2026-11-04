# Tagged window outputs

`window_output.TileOutputs` finalizes a producer tile without changing its
engine loop. A window selection that names `tanh`, `sigmoid` or `clamp`
(`engine_catalogue.UNARY_OUTPUTS`) builds the production window engine with
this controller. Convolution, sum and materialize accept these fragments. Graph
lowering does not request them yet. Stream selectors, packet writes, saved-value
binding and new unary backward integration remain unfinished.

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

The four control words mean legacy action, export action, export count and
producer tile index. The decoder writes only the first three. Initialize the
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
Resource limits stay at 16,384 code
bytes and 65,536 data bytes. Retain each actual compiler conflict instead of
turning this fixture's operation set into a permanent forward/backward or
engine boundary. This proof does not establish new graph coverage or a
performance result.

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
