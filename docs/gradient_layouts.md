# Gradient layout handoffs

`dw_output_layout::Pass` describes the existing dW output without a tensor,
allocation, deferred job or device read. The runtime's `describe_output_pass`
derives it from scalar geometry and the existing stride-two column table.
The current CPU unpacker consumes that same description and keeps its BF16
conversion unchanged.

Source coordinates are FP32 elements in
`[6 columns][4 rows][3 dx][8 ci blocks][4 co blocks][8 ci][8 co]`.
Destination coordinates are elements in the effective `[cout, cin, 3, 3]`
gradient. A stride-one pass covers at most128 input and128 output channels.
Stride-two columns instead name their explicit phase input chunk and kernel row. The
visitor omits padded channels, checks dimensions before traversal, and keeps
the original producer traversal order.

This is not the original weight layout for every convolution. Center-tap,
stride-two, stem and other transformed operands still need their existing
inverse transform. In particular, effective phase channels cannot become an
optimizer's original input channels by changing a tensor shape.

## Computation and host readback

Raw dW work now has two jobs. The computation job retains its original scoped
batch identity and publishes an owned FP32 buffer slice after drain validation.
The gradient's pending host reader waits for that computation, then performs
the existing BF16 conversion and stride-two tap mapping. Its prerequisite
metadata names the computation job, so a logical read is not a second batch.

Batch completion does not write the gradient's CPU storage. Dropping an unread
gradient cannot leave an asynchronous writer targeting that freed storage.
Published slices retain their raw buffer until their last reader releases it,
not merely until the submission ends. Computation failures reach every waiting
reader. A readback failure does not turn successful sibling computations into
failed jobs. State-G arithmetic and the bounded first-drain retry remain unchanged.
Native state producers now also retain immutable raw rows for saved readers.
Transformed gradients keep those host-read callbacks for explicit CPU reads.
Their optimizer handoff can instead use the declared device projection below.

## Producer drains into flat G

The generic dW stream can retain its raw result and tee the completed memory-tile
output into a flat member's G. `dw_flat_output.py` describes the real blocked
source, partial input/output channels and interleaved G chunk gaps. One wave
stays inside a physical eight-channel output block and uses at most16 shim
descriptors. It transfers only real FP32 values, without reading DDR again or
adding a compute kernel. The common worker-completion marker must run AFTER
these drains because it reuses the memory-tile output storage.

The stream suffix `_F<cin>x<cout>` names original input/output channels.
An existing `_s` pass selects the original stride-two3x3 taps. `_K1` selects
center coefficients. `_K4R<stride>` retains the actual four-phase channel stride
for ordinary/transposed4x4 weights, including padding between phases.
`_K<kernel>S<stride>P<padding>` names the stem's original tap projection.
Column-transformed weights flatten their center coefficients with the existing
`_K1` transfer, while their reader retains the original weight shape.
Ordinary raw and plain native-G streams keep their old keys and emission. The new state target uses
argument3 of the existing five-pointer ABI. The raw C result remains available
to saved-gradient readers, including after Adam changes S. First-drain replay
retains both targets and never repeats Adam.

Binding requires one exact known computation ID, its declared producer or
explicit external demand, the actual reader-owned `RawDwDeviceValue`, its
projection, and the current allocation-generation/write-epoch stamp. Scheduling
prerequisites never establish value equivalence. Conversion constructors alone
create these typed results. Generic callbacks do not inherit them. Completion
and drop clear the reader's result under its job mutex.

An unbound pending producer can tee into the first target. Running, completed
or already-bound producers use a declared raw-DDR mover for additional targets.
The mover reads immutable FP32 output through the existing state-image copy
route. Source and sink share the shim's16 descriptors, so each wave handles at
most four output channels and uses at most9 descriptors. Positive-count
full/free locks prevent read-before-fill. Computation readiness is separate
from its CPU reader, so waiting never unpacks G.

All targets bind before a host read can start their batch. CPU preparation never
dirties produced G lanes. G and P/M/V occupy distinct cache lines, and each member starts on a whole
state-object boundary. Allocation initializes and flushes S before publication.

Focused contracts cover native/phase/center, original4x4 and stem coordinates,
unaligned phase boundaries, padded phase widths and both direct/DDR transfers.
Hardware covers two updates of native/phase/center/ordinary4x4/transposed4x4
weights, shared pending gradients, completed cross-flush gradients, column5x5
and7x7s2 gradients from the real forward stem publisher. No CPU dW unpack runs
before Adam. Raw gradients meet CPU convolution tolerances, and P/M/V meet the
existing CPU fused-Adam contract. The earlier native/phase/center and fan-out
images have exact linked-core/static-ABI comparisons. No matching old image
request was retained for the later stem fixture, so that comparison is not
claimed. Retained lab04 metadata selects17 native-state and45 flat parameters,
covering all62, with every other report field exact. This is not a fresh
full-model execution or residency verdict.

## Saved native gradients

Native state streams use `_g_R`/`--snapshot 1` when they have saved readers.
They keep the original G drain into S and copy each completed memory-tile column
into an owned raw DDR slice through argument3. These drains finish before the
common completion marker reuses the output arena. No core math changes.

Direct readers and optimizer claims use the same batch allocation, drain checks,
retry, preflight and publication. The pending reader owns `RawDwDeviceValue`,
not mutable S. Reusing G or manually repacking it waits only for that computation,
without converting the saved gradient on the CPU. Opaque readers retain their
actual preservation path. Replay repeats dW drains, never Adam.

Focused hardware covers two backwards/updates, later manual G repacking, exact
saved reads after context deletion and CPU G/P/M/V checks. No saved G conversion
runs before its actual CPU read. This adds one raw DDR write per native pass.
TODO(B4/D3): use declared device-reader demand to omit that snapshot when no
reader needs it. Saved P/M/V affine, partial and opaque device versions remain
open.

A failed old-value read must keep its write barrier active. The dependent queue
restores the failed read and unprocessed tail without allocating or replaying
completed reads. Readers registered during preservation remain queued too.

Bounded native contexts now supply a shared parameter through the Adam DMA
prologue. `_P`/`--copy-p 1` binds destination S in argument0 region0 and the
stamped current source S in region1. Only P fields move. G/M/V remain untouched,
and the original Adam stage follows the completed copy with no extra dispatch.
The source owner stays live through submission completion. F/D readiness does
not establish P validity. Exact allocation generation, epoch, shape and extent do.
Focused A/B/A updates pass CPU P and both independent moment pairs with two real
P-input streams and zero host state fills. Native finite DMA rings admit at most512
rounds, including the separate scalar-input frame. Larger3x3 states use the same
windowed flat-state engine, its producer/raw G handoffs and device coefficient
packer. They do not fall back to CPU Adam because of native ring capacity.

Completed P/M/V readers own a stamped `StateFieldValue`: actual S, member
coordinates, physical field and flat or native-tiled value order. Successful
host copies retain that value. Failure, drop and alternate computation completion
retire it. Logical writes retire observed values outside the row-metadata lock.
Every reuse checks allocation generation, epoch, value count and canonical view.
`FlatParameterValue` keeps the P-specific type used by coefficient consumers.

`adam:param_n<count>` reuses the existing bit-copy pattern for all three fields.
Physical base shifts select the actual source and destination fields. Each
bounded window checks its accessed byte envelope, without moving G or unrelated
fields. All such copies run before every joined update, so another context cannot
replace an input before its copy. Native P retains its existing `_P` prologue.
Missing or incompatible field orders keep the actual host read. TODO(D3): supply
an explicit mover when flat and native orders differ.

No F/D readiness or optimizer-cache lookup authorizes a typed field value.
Write-destination capture uses an unchecked CPU alias because it must not read old
P/M/V. Current-field ownership alone is not an immutable old-state snapshot.
The read-barrier snapshots below preserve exact supported readers. Other
interleaved versions and row adapters remain unfinished work.

Native G input has Host, Current, Produced and Raw alternatives. The same exact
reader/version/producer binder serves flat and native targets. An unbound pending
native/phase producer writes G into newly allocated state while retaining raw
rows. Another consumer uses those immutable rows through `_G0`/`_G1` in its Adam
DMA prologue, optionally combined with `_P`. Original tap projection and native
state order compose before Adam's existing BF16 rounding. No CPU G conversion or
extra compute kernel supplies this input. Focused ordinary and stride-two checks
cover first-update drains, shared contexts and an independent fresh parameter,
with actual stream checks, zero CPU unpack and CPU G/P/M/V agreement.

## Read-only host observations

A read-only CPU alias can retain an already completed, plain NPU row value.
The allocation records a weak value identity and its write epoch after the
canonical copy succeeds. Repeated observations reuse that copy without owning
another buffer. Segment/composite/unknown values keep their original path.

Mutable or unknown CPU aliases release the row representation before returning
writable bytes, including when those bytes were copied earlier. This prevents a
partially failing CPU write from leaving apparently current device rows. A new
pending writer also clears previous rows. The original dependent-read barriers
remain mandatory for writes. Current-row retention alone does not preserve a
value after its source changes.

Before retiring a mutable source, exact plain-row readers can instead take one
private snapshot tensor sharing its already completed NPU buffer. This reuses the
in-place ReLU snapshot constructor. The snapshot has real independent storage,
not an invented graph writer. Full source views, allocation stamps and both
source/reader versions validate redirection before publication. Segments and
composite operands share that snapshot without changing their affine/activation
or resize metadata. Unmatched/partial/opaque sources keep the existing read
barrier and its failure-safe queue.

TODO(B4): remove the private snapshot's unused canonical allocation once storage
ownership supports a row-only tensor. Revisit under saved-value memory pressure.
Snapshots allocate only for actual live readers during source retirement, not
for ordinary read-only observations.

Optimizer preparation has its own optional state-copy kernel declaration before
dW claims. The whole-step chooser binds that position for captured and single-op
calls. A device-only pass preserves exact completed field readers before opaque
gradient resolution. Unsupported readers and deferred parameter-backed BatchNorm
affine folds remain queued for the normal bound read barrier, so this first pass
cannot run unrelated callbacks early. Device-backed immutable affines do not join
that parameter-read queue. A segment's retained affine is unchanged when its raw
source redirects to a private snapshot.

A field snapshot runs the existing bounded DMA bit copy into an owned interleaved
field buffer and waits before redirecting any reader. Its private tensor has real
storage, the actual field role/order and a deferred CPU readback. No ready image
rows or graph writer are fabricated. Exact full-view and generation/epoch checks
still guard metadata replacement. A second reader of the same source version
shares that snapshot. Copy/allocation failures retain the failed reader and tail.

TODO(B4/D3): share physical storage across different P/M/V snapshots from one
completed update and remove their unused canonical allocations. Current snapshots
reserve interleaved space including unused fields. Revisit with saved-state memory
pressure. Interleaved-to-row adapters and affine/partial/opaque reader versions
remain unfinished. A later reader of an unsupported format still uses its actual
compatibility path, not a claimed NPU row handoff.

Graph output adoption accepts different strides only when every logical element
keeps the same byte address. Singleton axes can differ. Other axes must match.
A moved virtual value gets its own matching view description, without changing
its logical epoch or other retained descriptions. Segment and composite operand
readers register against the adopted storage. Existing sole-owner, capacity,
dtype and view-flag guards still apply. This avoids a CPU copy of saved state
activations on singleton grids.

### Exact state rows

`state_rows.StateRows` describes P/M/V in flat or native order, without a tensor
or buffer owner. The existing parameter gather route assembles aligned source
lines and a bounded index table. Mode 3 copies 256 BF16 payloads into canonical
rows without quantization. Padding and inactive channels become exact zero.

Each output window has explicit initialization, bounded source-gather windows
and a final core/scatter phase. Every source view stays within 256 MiB. The final
destination view covers only that window, even when its parent is larger.
Sparse channels do not force a larger matrix-packer source limit. The temporary
DDR assembly and extra transfers remain the existing D3 direct-feed follow-up.

Strided field reads retain their exact offset, four sizes/strides and the full
logical field bound. Read-only zero strides are valid. Gather indices map the
read's coordinates into that bound, then into the original flat/native order.
Native source dimensions stay explicit even when the consumer has fewer channels.
No parent shape comes from slice strides. A future projected read requires the
actual selected parameter role and its full canonical mutation, not a partial
write. Optimizer and coefficient callers keep their strict whole-field getter.
An immutable field snapshot owns one full logical root with its actual P/M/V
order. Saved readers retain separate bounded views of that root, including
different shapes and offsets. Raw-row snapshots keep their exact-view guards.
The root uses real independent storage, not a parent shape inferred from strides,
and fills canonical host bytes only for an actual CPU reader. Ready single-segment
expressions reuse that same view mapping. First-use forward reads can also
follow one catalogue activation through its exact fresh output and sole source
read to a selected field write. They declare the prefix without inspecting a
future value. Bounded strided sources may create ReLU/leaky-ReLU expressions
without reading pixels. Raw backward slots still reject transforms. Aliased,
nested and unknown expressions remain work.
Focused flat/native hardware checks preserve five saved readers through a
second update with three
field copies. Different P shapes and offsets share one immutable root. Real NPU
convolutions read all saved fields exactly, without CPU fills or row packing.
Legacy whole-source keys and controls retain their original encoding. Focused
first-update hardware checks read three different channel slices in flat and
native P/M/V, including native tile boundaries, with exact backward outputs and
zero host field fills or row packing. Host fallback preserves the contiguous C
segment ABI. Its packed descriptor owner retains any normalized CPU copies until
the final read. CPU derivatives, adds and host row preparation use the same
source normalization without re-entering the dependent-read barrier. Contiguous
sources retain their old fast paths. A strided raw-row view cannot borrow its
unprojected parent descriptor. TODO(D3): route those non-field sources through
an explicit projection when a matching model read still reaches host fallback.

The primitive does not publish a tensor or claim row readiness. Normal forward
consumers declare an optional repeated packing kernel before selection. An exact
selected optimizer input role and matching whole-view mutation can declare a
future field without inspecting its buffer. Fresh outputs, partial or wrong-path
writes and ambiguous roles cannot supply that declaration. Binding checks the
actual ready field and its declared role/order after the writer completes,
preserves a supported single-segment transform,
and retains private converted rows through the real consumer dispatch. Source
reader, generation, epoch, full view and byte envelopes must still match.
Initialization and gather phases drain only their DMA transfers. Only the final
phase dispatches cores and waits for their completion.

The temporary rows never replace the original interleaved value or complete its
CPU reader. The existing allocator clears unused group tails, so the converter
only visits the padded image span of each plane. TODO(B4/D3): extend this same
format declaration to nested/aliased expressions, opaque values, other consumer
grids and the remaining dW readers. Unsupported formats still perform
their actual compatibility work. Focused two-update checks feed saved flat P/M/V
and native P through real convolutions before host observation, with exact values
and no field materialization or host row packing. The native P case also retains
its saved activation. Separate first-use checks put one optimizer update and its
field consumers in the same flush, without an intervening read or synchronization.
Flat P/M/V and native P remain exact on one compiler-verified mixed-engine image.
This is not full-network residency.

Normal backward tensor slots use the same field-read declaration and private
converter. A raw gradient slot accepts only an untransformed field. Forward
consumers may apply a retained transform in their prologue. Both paths validate
the exact view, selected writer, field role and state order at binding. Backward
prefixes run before that stage's saved projections and window work. The private
row descriptor is not a ready sidecar or a replacement for the logical field.
Gradient, raw saved input and raw saved buffer bindings share one exact-read
source list. Each entry owns its declaration and optional private conversion,
so a repeated use does not prepare another prefix. ReLU masks, saved sigmoid
outputs and independently supplied log-sigmoid buffers retain their own reads.
Native stride-one and stride-two single-strip dW, center-tap recipes and stride-two 1x1 phase-(0,0)
reads declare raw field conversions at the original backward registration event. The composed
schedule separates registration from
deferred compute, with independent selected image positions. Conversion completes
before input packing. The job retains only immutable private row buffers through
its later dispatch, not the original field tensor or mutable optimizer buffer.
Transformed work now binds its declared scalar geometry directly. Tensor or
captured-row operands share one capture path with native dW. Captured rows never
query a tensor or fall back to tensor packing. No empty effective weight or
synthetic effective input tensor is needed. Tensor row discovery runs once and
its returned owners stay with the job. A phase-(0,0) input is a real spatial tensor view. The field
declaration keeps its original argument authority separate from the sampled
conversion map. Sampling composes positive steps with the exact original strides
and root bound, including odd dimensions. Ordinary inputs still snapshot their
pixels during registration before later parent writes. A result-tap selection
does not imply new source reads.
A stride-two 3x3 input uses a distinct spatial-phase read map, not an affine view
of concatenated channels. It decodes phase and channel coordinates before applying
the original bounded view and flat/native state order. Optional per-phase channel
padding produces exact zeros. The converter retains original read authority and
writes private canonical rows at the effective grid. Prepared input rows bind
directly without querying a phase tensor. Focused flat and native-field hardware
checks retain exact gradients through overwrite and source release, with no host
field fills or packs. Matching selected-image code, data, stack and static ABI
remain exact against the prior compiler source.
Focused flat/native dW checks retain old inputs through another optimizer flush
and source tensor release, then dispatch exactly once with exact gradients and
zero host field fills or dW packs.
Four-tap and transposed field inputs now use the same phase map. Transposed
recipes retain their original input/gradient read identities while swapping the
effective target slots. Primary and padded geometries remain explicit admitted
candidates, so actual producer-phase preference stays intact. Flat64, flat65 and
native128 checks pass, including transposed flat/native sources. They preserve
exact old gradients through overwrite and source release with zero field host
packs and no replay. The affected pixel-gradient caller also passes two updates
of forward, backward, gradients and P/M/V. Hardware logs contain no compilation.
Forward and backward field operands now share one read/declaration/conversion
product and the same prefix lowering and binding methods. Forward execution no
longer keeps declarations and prepared rows in parallel arrays. Metadata reset
retires both together. This does not complete common execution state or make
opaque gradient callbacks safe after claims.

Stamped whole P/M/V fields used as gradients now have an explicit transfer into
FP32 G. The existing exact field-widening kernel supplies 128-value blocks,
then the DMA scatter skips the interleaved P/M/V fields. The direct widening
path requires the destination's exact state order. One gradient-source variant
selects canonical host data, raw dW, a stamped field, or completed canonical rows.
All device-gradient prefixes precede state-field copies and updates. Controls and scratch stay
owned through submission. Focused flat1025 and native128x128x3x3 cases each
pass two updates with P/M/V as changed gradient sources, zero pre-observer
field host fills, exact moments and unchanged source fields. Whole contiguous
fields with a different source order now use the shared physical gather, with
source order and destination G order declared independently. Full-value reshapes
retain real field authority, without relaxing coefficient/moment input guards.
Focused Flat -> Native and Native -> Flat checks each pass two updates using
changed P/M/V roles, exact moments, P within one BF16 ULP and unchanged sources.
View creation and both updates perform zero field host fills. All332 actual
keys match preparation, including the affected row-gradient case, with no runtime
compilation. Four-axis bounded gradient reads now compose the existing checked
storage view with the actual field or row root, before its physical layout map.
Both optimizer families consume one parsed finished-source record before state
creation. Only an actual physical reader admits strided G. Canonical host G still
requires a contiguous, zero-offset view. CPU fused fallback normalizes read-only
G views for canonical P when `grad_scale` and `found_inf` are absent, because
Torch 2.14's CPU kernel otherwise ignores their strides. This copy belongs only
to CPU compatibility, not the device handoff. Focused flat/native field and row
checks each pass two updates with exact moments, P within one BF16 ULP and
unchanged source roots. View creation and transfers perform zero host field
fills or row materializations. All233 actual keys match their factories across
235 assigned image keys, with no runtime compilation. Other ranks, physical
formats and arbitrary row expressions
still need adapters. Completed whole-view BF16 rows now have an explicit gather recipe
for flat or native G order. The physical word gather is shared with state-row
conversion. It preserves payload bits, then reuses exact widening behind a
full worker barrier. The real row-buffer owner and allocation stamp remain
bound through submission. Focused flat1950 and native128x128x3x3 checks pass
two changed-gradient updates with zero lazy materializations or state host
fills, exact moments, P within one BF16 ULP and unchanged source rows. All61
actual keys match preparation and hardware performs no runtime compilation.
Unrecognized views, other physical row formats and lazy expressions keep opaque
pre-claim resolution. The extra NPU widening pass remains a documented transfer cost.

Optimizer gradient reads now demand a completed activation value when the existing
ReLU/leaky-ReLU copy stage can supply it. The planner follows exact gradient-list
paths and writer versions for supported parameter/moment metadata. It declares the
existing activation-copy stage at the original activation event, including its
field-row prefixes and full stage barrier. The optimizer then binds completed rows
through the existing bounded gradient reader. No materialization dispatch is hidden
inside an opaque callback or added after dW claims. This extension is not yet
hardware-verified. Canonical four-dimensional activation inputs and finite slopes
exactly representable in BF16 are the initial scope. The current prologue rounds
its slope to BF16, unlike Torch's FP32-scalar leaky-ReLU. Full-precision slopes,
other ranks, strided activation inputs, nested transforms and opaque callbacks
still require declared arithmetic, format and dependency adapters.

Column fields now have a bounded spatial-window read map. It keeps im2col's
channel/kernel-row/kernel-column order and writes exact zeros for taps outside
the original view. Original read authority and flat/native state order stay
separate from the effective image. The host im2col fallback runs only when no
captured input or actual published stem rows exist. A published stem input keeps
its owned row format, including real border pixels, even when its scalar shape
matches the column layout. Focused flat C3/K5 and native C63:65/K5 checks retain
exact old gradients through overwrite and source release with zero field host
packs. The affected phase-boundary case stays exact. Ordinary column and real
published-stem gradients and optimizer P/M/V also pass. Preparation includes
the actual forward prologue, so the current ordinary check performs no runtime
lowering. A direct
field-to-stem-border map and other transformed backward values and prerequisite
grids remain open. Row admission has a tensor-free
buffer-extent query. Raw dW registration accepts already captured buffers or rows,
publishes the real gradient reader before registry and launcher admission, and
shares the original completion path. These interfaces do not by themselves add
mapped source support. Focused first-use tests cover a sign-flipped ReLU mask,
sigmoid saved output, and separate log-sigmoid original input and saved buffer.
Flat and native log-sigmoid use P/M/V from the same first update and remain exact
without host field fills or row packing. The chooser uses two verified images
where the actual mixed state/window request exceeds core resources.

## Convolution bias objects

A ready `FlatParameterValue` can supply bias without filling canonical P.
`parameter_pack::Bias` and `ParameterBias` reuse the existing Cin1 matrix
quantizer. Each bounded window covers one128-channel output block. Output
argument2 region0 holds compact records, later regions name actual consumer B
objects. Argument4 keeps the private completion marker. All virtual offsets stay
below4GiB.

The device clears inactive taps/channels and writes the value object selected by
the consumer's actual tap table. Ordinary/pointwise convolutions use one target,
stride-two layouts retain their zero tap objects, and transposed convolutions
write all four phase targets. Headers and adjacent weights remain untouched.
Exact source allocation stamps and bounded source/destination extents guard
binding. Each actual128-channel block uses local quantizer coordinates and a
rebased view of the original P field, without widening matrix geometry limits.
Metadata inspects only ready boundary values or a declared earlier
writer. Actual conversion remains after source preparation and before its matrix
consumer, with a drained barrier.

Focused hardware checks cover C4 pointwise, C129 ordinary, C17 stride-two4x4
and C17 transposed consumers across three updates. Later steps use actual bias
conversion streams with zero parameter host fills, without per-step P reads.
Outputs and final P match the CPU reference. A separate exact-byte packer check
covers four guarded destinations, a late partial block and changed-value replay.
These are layout-handoff proofs, not full-model residency or backward coverage.

TODO(B4): cover other state-source formats without inferring readiness from a
cache entry. Those cases keep their explicit host compatibility path.
TODO(D3): write these objects at the optimizer event once complete consumer
layout demands own the destinations. The current route adds an NPU layout pass
per output block and stages compact records through DDR.

## BatchNorm parameter fields

`parameter_pack::Field` widens flat BF16 P into the coefficient objects' FP32
fields after Adam in the same weight-update submission. Gamma starts at byte0,
beta at byte1024. Transfers preserve all BF16 bits, including NaN payloads.
Headers and saved statistics occupy separate, cache-line-aligned regions.
Exact parameter views and allocation stamps guard reuse. Failed writes invalidate
the stamp before submission, so a later consumer refreshes rather than reuses
partially written fields.

The forward coefficient stage also retains an immutable affine object. Delayed
host readers decode that forward's scale and shift, not newer parameter values.
The host-only fallback synchronizes the parameters explicitly and uses a read-only
unchecked alias. The ordinary alias preserves readers and would recursively
enter the same affine lock.

Backward stages register their activation-object geometry and B destination.
A later forward writes those objects through coefficient output region1. Content
tokens reject another forward's values, expired buffers, host overwrites and
optimizer D repacking. A missing match reads the retained affine without reading
mutable gamma or beta. The first forward has no registered destination.

TODO(B4): move rank-one field and epilogue destinations into plan-owned consumer
layout demands. Runtime registration currently needs a warm-up and an additional
coefficient run per destination. Immutable affine snapshots also add a small DDR
write per forward block. Revisit with complete cross-flush consumer declarations,
not by replacing these handoffs with host parameter packing.

Focused C64/C128 training checks cover four updates, saved old affines, forward
values, input gradients and final parameters. They do not read P between updates.
An independent CPU fused-Adam reference uses the observed gradients. Both widths
use three field streams and one device-written backward epilogue in steady steps,
with zero parameter host fills. A changed forward destination count causes two
warm-up fills. Balanced, exactly representable inputs isolate this layout check
from quantization-induced activation-mask changes, without changing error bounds.
This is not a full-model residency result.

## Flat P into consumer weights

Pixel-major gradient transport uses `PixelFlat` with the same padded column
geometry as coefficient packing. It drains only center taps into original
channel-major dense columns, leaving padded columns and P/M/V untouched.
Pixel strides can cross several G chunks, so two output channels per drain
preserve the existing eight-sink raw-mover bound. Producer and ready-raw routes
share this inverse map. A future graph caller must install the matching
original-order host reader, not retag an ordinary center-gradient callback.
This reusable transport does not by itself activate flatten/Linear graph support.

The pixel Linear integration retains the original weight Tensor and explicit
channel/pixel geometry. Its CPU fallback, F/D packing and original-order dW
reader implement that same operation. A flatten view is reconstructed from the
actual Linear input, not substituted with its base Tensor, so view gradients
and hooks stay in the autograd path. The flatten wrapper also saves the original
input version when dW needs it. Saving only the folded copy would miss a later
mutation of the caller's input. Whole contiguous reshape clones retain the
original image row recipe, so retaining a flatten gradient does not unpack its
source before an earlier convolution reads it. Partial views keep strict matching.
Odd 64-wide pixel counts use a real zero
source for the final canonical matrix chunk. Wide folded rows bind only through
this explicit recipe, not a global relaxation of convolution admission.
The paired path permits 4096 physical input columns using additional direct-row
dW passes. Inputs above 2048 columns require a covering direct-row binding.
Packed dW inputs, stride-two geometry and output-channel bounds keep their
original limits. Larger dense tiling,
bias-gradient device reduction, frozen coefficient caching and producer-direct
fold/gradient layouts remain coverage and ownership work.

Large optimizer lists can exceed the instruction heap even though each existing
dispatch piece fits. On allocation pressure the common submitter releases its
completed instruction buffers and reserves one buffer for the largest piece
before dispatch starts. Each upload follows the preceding command's completed
wait. Numerical buffers, stream order and program choice do not change. The
rolling buffer never counts as a complete replay image. This path re-uploads
pieces on later calls until bounded piece replay owns their lifetimes.


Linear's canonical BF16 `[N,K]` parameter can share coefficient demand with its
`[N,K,1,1]` convolution view. Only that exact contiguous reshape is normalized
inside parameter packing. Original reads remain intact, and storage, writer,
allocation-generation and epoch checks still apply. Row declarations and other
view formats keep their existing exact equality. The flat G binder requires the
matching center-tap reader and original dimensions, not inherited job IDs alone.


`parameter_pack` is a catalogue engine on the existing shared state data path.
It reuses `quantize16` from native-state packing. Aligned source envelopes read
only BF16 P fields, including neighbors of odd tap offsets. The core selects
values and forms the same BFP16 records. Columns and shifted stems instead
carry explicit original-weight coefficient indices. The same quantizer forms
consumer groups AFTER gathering, since tap regrouping is not record permutation.
`window_taps.py` retains the actual shared tap tables without importing IRON.

Pixel-column packing retains both logical image channels and pixels per sample.
`pixel_columns::Layout` maps original `channel * pixels + pixel` columns to
`pixel * padded_channels + channel`, with exact zero columns for DMA padding.
The inverse method supplies the original-gradient projection without confusing
physical padding with original parameters. Forward and transposed coefficient
objects use the existing gather/quantizer engine, not permuted BFP records.
This format alone does not activate flatten/Linear or its dW transfer. Those
consumers still need retained original read identities and an explicit inverse
source binding. Existing stage and parameter size limits remain in force.

Ordinary/phase3x3 and1x1 object slots come from the actual consumer layouts. A1x1 dX still uses its existing nine-tap
window with only the center object nonzero. Padding follows the window contract,
not just64-channel rounding:129 channels occupy256 lanes.

The whole-step schedule declares packing after flat Adam. The optimizer's
selected image owns each pack stream. Members retain packing buffers separately
from S and their lazy host readers. Every update invalidates old readiness.
Successful submission plus exact shape/allocation/epoch admits later F/D reads.
Packing allocations precede retiring old host views. Saved P/M/V callbacks own
only S and scalar offsets, not F/D or their scratch.

Focused hardware proves byte-exact records against the existing independent
host packer, then real forward/dX reads without host parameter fills for
3->64 and64->64 3x3,64->4 1x1, and129->17/17->129 edge weights. Parameters and
moments meet the existing CPU fused-Adam contract. Real column425 and stem64
forward consumers also read device packs without host P fills across updates.
Their input transforms no longer prepare weight tensors. A CPU weight projection
runs only if the actual device format is unavailable. Arbitrary-K dX support is
still missing coverage, not a CPU-placement decision. These are focused checks,
not a new model-zoo/full-gate result.

TODO(D3): replace the explicit DDR assembly/scatter with a direct memory-tile
handoff once its partial-fill last-writer barrier is owned. Current staging is
NPU DMA only. It adds device traffic, not a CPU parameter pass.

## Remaining device transfer

Four-tap packing separates consumer direction from coefficient orientation.
Ordinary forward and transposed dX use the forward-fold map. Ordinary dX and
transposed forward use the reverse map with four phase views. Transposed bias
occupies ONE object before each phase, not the nine-object CPU temporary.
Two-update C3->17 ordinary/transposed K4s2p1+bias checks pass CPU F/D/P/M/V,
actual device F/D reads and zero host parameter fills. Lone phase dX publishes
its device rows and leaves only dW/dB at the original node. Merge admission
uses the actual padded64/128-channel transfer width, not logical C3/C65.

Composite F uses ordered channel groups. Each part occupies its own padded
width, so128+64 occupies three chunks, not the four chunks of a padded192-wide
ordinary input. Middle padding becomes explicit zero coefficients before
quantization. Canonically contiguous groups with the exact ordinary width reuse
Original F. Flat and native-tiled P share the same packing engine, with an
explicit source order and the original native state traversal as the coordinate
oracle. No CPU state conversion supplies the mapped native weights.

Two-update checks cover128+64 K3,3+17 K1,1+127 native-tiled K3 and canonical
128+128 native reuse. Actual F reads, zero host parameter fills and CPU F/P/M/V
checks pass. Pointwise composites use their center-tap class/prologue and each
part's source object, not dense3x3 slots. Bounded cache keys retain full validated
channel arguments in an atomic sidecar for later rebuilds.

Each packing dispatch binds the64-byte-aligned union of its actual P-field
read envelopes, not the whole state allocation. The compiler subtracts that
origin from DMA offsets. Native binding adds it to the real parent BO and
member base, checks the complete span and retains the original state owner.
This also covers late source origins above256MiB without raising the virtual
region limit. Output buffers retain their existing bounded-size contract.
Focused checks compare native/compiler envelopes, late actual BO origins and
both source orders. A2048x2048x3x3 A/B/A check uses377487360-byte states,
15 update windows and10 P-transfer windows with no host state fill before
observation. All37748736 values in each independent moment field match CPU,
and P meets the existing one-BF16-ULP contract. This is not model residency.

Saved device versions, opaque dependencies and other architecture work remain
open. Unsupported cases execute their actual fallback, never disappear because
no transfer was selected. TODO(B3/B4/D3): finish these transfers and lifetimes
before main step7 completion.

Every transfer must compose three real layouts:

1. The producer's pass/column/tile coordinates.
2. The existing effective-gradient-to-original-weight transform.
3. The selected flat member's interleaved G/P/M/V chunk offsets.

Adam already rounds its FP32 G input to BF16. Preserve that numerical boundary.
G is interleaved in S, not an independently bindable argument. The raw result
owner must survive the transfer and any saved-gradient host reader. Completing
computation and publishing a lazy host view are separate lifetime events.

The pure index extraction alone changed no optimizer eligibility. Producer
projection and guarded reader bindings activate the coverage described above.
Ordinary BF16 gradient conversion, dW batching, other original inverse transforms
and fallback remain unchanged. Full acceptance waits for main step7 completion.
