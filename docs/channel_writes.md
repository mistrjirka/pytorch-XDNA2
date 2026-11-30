# Channel write values

`_native/channel_writes.h` describes a logical image initialized with zero and then written through channel views. Catalogue `VALUE_WRITES` rules supply the semantics. The pure planner retains `channel_reads` descriptions before execution. These descriptions do not place an engine or replace any original write.

- Supply explicit `Zero` and `Copy` semantics. An unknown writer never implies zero.
- Follow the destination's pre-write `Dataflow::Read` to recover its earlier version. A partial alias result does not describe its parent.
- Require an exact full-view zero initialization. Logical dimensions do not prove allocation capacity.
- Keep ordered assignments. A later copy replaces overlapping channels. It does not add them.
- Retain source reads, writer versions and intermediate observers. Candidate value descriptions remain conservative for changed sources. Executable copy recipes separately require immutable device rows for that exact read.
- Preserve original mutation events. A value description is not permission to erase a write, move its deadline or replace a storage-wide sidecar.

`initialize_copy` also describes a zero-based copy event itself, even without a later whole-parent reader. It follows exact pre-write reads through ordered copies to the explicit zero argument. The result retains the immediate predecessor's exact argument read, both catalogue rules and intermediate readers. Executable `row_initialization::declare_copy` normalizes that description, an ordered chain rooted in a declared whole fill or uniform write, or an exact fresh output into `CopyWrite`. Its `ZeroRoot|WrittenRoot|OutputRoot` type preserves the distinction. A nonzero fill never becomes a fabricated logical zero. Engine admission must still prove source readiness at the chosen start, supported tile geometry and actual result roles. A source produced after zero is valid copy semantics, not permission to publish that copy before zero.

The focused contract test uses the real graph tracer with synthetic mutations and optional retained graph data:

```sh
python tests/test_channel_writes.py --graph /path/to/graph.json
```

The optional graph check expects the retained RGB-plus-mask assembly fixture. Normal test discovery uses only the general synthetic cases. Graph data is parsed at runtime to avoid compiling hundreds of initializer expressions under sanitizers.

## Event-time results

`stage_node_results` retains completed results without marking the node done. Fresh results own their tensor. Alias results own only immutable row-buffer snapshots, never their destination tensor. This avoids a cycle through the destination's pending writer.

`execute_node` publishes staged results at the original node event, with its dispatch context restored. It validates every alias target before any read barrier, finishes old pending writes, preserves old readers and checks allocation generation, epoch and extent again before publication. A failed preflight publishes no target. Dropped and failed nodes release their staged owners.

Whole aliases require a contiguous BF16 image whose logical storage extent equals the output extent. Extra BO capacity is allowed, but extra logical storage is not.

Channel copies that preserve other destination pixels use `WriteBased` scope. A per-invocation `RowWriteVersion` distinguishes a whole zero writer from a preceding copied slice. It records the exact whole view, written argument/view, writer sequence and weak storage/allocation stamp only after that original event completes. Each copy must match its exact slice and immediate predecessor. It returns the original slice alias while publishing the verified whole-parent row snapshot. Missing completion, a later write, allocation replacement, another storage or a changed extent rejects publication. No tensor or BO owner lives in the version cell.

A first zero-based assignment needs zero bits. A chain rooted in a whole fill, and every later assignment, requests the preceding `Written` value through the bounded saved-source store. The target's exact pre-write read prevents nonzero replacement from preparing before that predecessor publishes its real storage. This can require another submission, not another program. `ChannelReplace` selects new source bits within the assigned range and retains previous bits elsewhere. `ChannelKeep` retains untouched planes. Both read the actual previous window and preserve signed zero and NaN payloads without addition. A host observer can drop the live sidecar without discarding the requested predecessor rows. Arbitrary partial/strided writes still need their own publication contract. Existing direct alias publication is unchanged.

Fresh predecessors retain their exact `Output(index)` role, including a secondary buffer. Metadata requires a canonical identity-row declaration before allocation. The bounded store captures those rows at the original producer event. After the matching publication binds, `PublishedWriteVersion` retains its original allocation stamp and only weak target storage. It does not attach a mutable-write cell to the producer or treat a tuple as one storage. Independent outputs can therefore serve independent replacements. Publication checks the exact output role, full parent, target slice and allocation version again after old-reader barriers. Ready external partial targets use a separate stamped boundary scope.

A complete overwrite instead uses `WholeTarget{Read}`, separate from `PreservedTarget{basis,root}`. It has no predecessor token, fabricated zero or inferred parent. Exact canonical target metadata describes the requested whole write. Actual logical storage capacity must match before allocation, and normal whole-alias publication validates it again at the original event after old-reader barriers. The copy reads only its source. Existing integer placement fills every logical channel and zeroes only padding. Target storage can therefore come from outside the graph without an old row declaration. Source version requirements and bounded snapshots remain unchanged. This does not establish full-parent authority for a later partial write to an external base.

A ready external partial target uses `ReadyTarget{Read}`. Before cache lookup, the native boundary inspects only target reads with no graph producer. The shared raw parser supplies the actual canonical full parent. Slice strides never supply its capacity. Plans retain only this geometry, include it in structural cache identity and share the same immutable dataflow trace. Boundary inspection runs outside the cache lock against a revision-checked copy of write rules. Missing ready metadata cannot reuse a previously eligible plan.

Metadata recaptures the current weak stamp and requests `Boundary{reader,argument}` rows before graph effects through the existing last-consumer store. Weak mutable arguments use the same original-stack reconstruction as other writes. `BoundaryWriteVersion` binds only after those exact rows validate. It has no graph writer or sequence. Publication checks the original slice, full storage, weak owner and allocation stamp before and after old readers. A later partial write can consume the first copy's real `Written` publication. `tests/run_ready_copy_targets_hw.py` covers a singleton-batch prefix and ordered cross127 replacements after deliberate host clones remove live sidecars, with exact bits and no consumer packs.

`row_initialization::Copy` separates the executable source contract from the logical `channel_writes::Initialization`. Known whole sources use their declared `Output(index)` or `Written` role even without a later mutation. Internal reads retain stable physical producer slots and the actual output index. Cross-submission reads request the bounded publication at the original producer event and release it after the consuming execution. Ready sources from an earlier flush use the same raw-parent parser as projected inputs. Their boundary declaration keeps only full geometry and a weak allocation stamp, then captures requested rows before graph effects. Binding checks the raw view and allocation version without running a live deferred-source query. Missing or stale actual publications reject before dispatch. A compatible attached export must name that same local producer and output role.

Copy sources can also use exact channel slices of local, published, written or ready external parents. They use the same projected-input lifecycle as elementwise reads. A bitwise prefix gathers the declared slice into compact rows before the ordered destination passes. Its parent remains the version authority, and all prefix work precedes the copy in the declared schedule. Sliced sources never attach to an unrelated whole raw producer tile. A later parent mutation still publishes only at its own event. TODO(B3): route these demanded slices directly from compatible producers to remove the extra prefix pass and temporary.

A later source mutation requires `SnapshotRequired`. Missing, ambiguous, future, affine or undeclared row recipes then reject before allocation. TODO(B3/B4): retire `DirectCompatibility` for remaining unchanged sources whose formats cannot yet be declared. Unmaterialized transforms still need source recipes. A snapshot requirement does not establish physical readiness or general saved-state support.

`row_initialization::Initialization` distinguishes that copy from a literal constant write. A constant retains the exact target read and original scalar-argument path, not the graph encoder's approximate numeric value. Execution converts that original scalar to BF16 once. `ConstantFill` packet mode 14 uses integer bits in the existing bitwise-layout fragment, so rendering preserves signed zero, subnormals and NaN payloads. It does not change `Copy`, `ChannelZero` or clamp semantics. The materialize interface reuses cached constant input rows, whose contents the fill renderer ignores. Publication stays at the original fill event and requires the actual whole-storage extent.

Zero writes use the same constant renderer with an explicit `ZeroScalar` recipe. Each zero has its own scheduled output. Metadata declares its weak version cell before graph effects, and its original event completes that cell. A later copy retains the cell, not a second private zero output or the destination tensor.

Elementwise outputs of an expanded scalar use the same constant renderer. Their recipe retains exact scalar operand reads and dependencies. Execution resolves exactly one value per scalar operand, evaluates one element with the original CPU operator, and keeps each operand's rank and dtype. Rank matters for Torch's scalar-tensor promotion. No expanded image is materialized or host-packed. The completed bits publish at the original whole-output write event. Installed Torch can lower a fresh-return expression such as `div.Tensor` through `div.out`. This remains a real written-target recipe. A later partial copy reuses its exact full target and original argument path through `Written`, not a fabricated fresh output or zero. Truly fresh graph output roles still need explicit recipes. Scalar views of larger raw device-row values use exact point reads, described below.

`row_scalar_read::Point` maps a scalar or zero-stride expanded view to one logical parent element and its checked blocked-row address. The parent comes from an exact declared `Output|Written` value or ready stamped `Boundary`, never scalar strides. Uniform scalar reads use the same `SavedRowsPlan` authority and bounded store as copy predecessors. Exact outside reads already force graph producers to publish before scalar evaluation. A host clone may remove the live sidecar without losing the requested point's original rows.

Execution checks the source view, full parent, generation and epoch, syncs one cache-line-sized existing sub-BO, and reads two BF16 bytes into a CPU tensor with the original rank and dtype. It never materializes the image. Version checks run again after the read. The uniform registry also records a preceding 0-D calculation. Its read-only add/subtract/multiply/divide/square-root/addcmul/addcdiv/lerp operands and generic CPU fallback reads share this point reader, without clearing the live parent rows. Scalar copies also try that reader after existing destination and deferred-copy preparation, before full-parent source materialization. Writable CPU aliases stay unchanged. Unknown scalar CPU formats still use the existing full-parent compatibility materialization until their semantic point recipes exist. Already host-current larger allocations need no row recipe or pending callback and expose only a one-element CPU view. Unknown, pending or uncomputed device formats still reject rather than trigger a full-parent read. `tests/run_uniform_scalar_views_hw.py` covers fresh, written, earlier-flush/different-grid and plain-host-current parents, later mutations and exact scalar promotion.

Scalar CPU aliases also retain PyTorch's wrapped-number flag. A Python number arrives as a flagged 0-D tensor, and dropping that flag changes promotion, for example BF16 scalar addition to Float64. Explicit typed 0-D tensors keep their distinct promotion. `tests/run_scalar_promotion.py` checks dtype and bits in CPU mode, including captured argument reuse and no first-call shape-learning execution. CPU Python-number arguments remain unchanged through metadata conversion, so they no longer trigger the old blanket wrapped-number rejection. Device-number copies keep their conservative learning guard until their metadata flags are represented.

Constant outputs repeat the existing materialize/export stream per 128-channel block. Each packet retains the exact last-block width, and all blocks publish one logical write at its original event. Cached dummy inputs stay at most 128 channels because the renderer ignores their bits. This applies equally to literal fills and uniform elementwise results.

A later direct alias write to an initialized storage starts after that initializer's event. Otherwise an early alias result could publish first and then be overwritten by the staged initializer. Constant initialization also retains its target's pre-write read as a storage dependency. A fresh producer must publish the actual allocation before fill preflight, even though the fill does not read old pixels. This can require another submission, not another program. TODO(B3): replace that live-capacity dependency with declared allocation promises, while keeping original-event validation. Full acceptance waits until MAIN step 7 is complete.

## Written row references

`row_declarations::Written{node,sid}` identifies a whole value after a mutation. It is distinct from `Output{node,index}`. `declare_written` requires a real mutation of that storage and a whole BF16 row recipe owned by that writer. It does not infer allocation capacity from the original partial view.

`written_rows` requires the exact full read view and writer version. Channel projection can instead retain a `Written` reference with the exact source slice. A later mutation cannot reuse the older declaration. Duplicate declarations are ambiguous and cannot fall back to a returned-output role. Existing primary-output consumers keep their output-only contract until explicitly migrated.

The `window.channel_layout` handler declares written snapshots. Normal forward row-format lookup and the bounded saved-source store retain their distinct `Written` keys. At the original writer event, a declared flat alias return identifies the target argument. Preparation retains only its weak storage before in-place inputs are released. Capture reads the completed full row descriptor after the write, not the pre-write value or partial return's shape. Consumers check the exact declared parent or whole view plus allocation generation and epoch. Each output or written role releases independently after its last requested consumer. Other mutation formats still need their own declarations and publication contracts.

## Projected row inputs

Elementwise inputs can retain an exact channel-plane read from a canonical BF16 parent. Planner reports list these as `input_projections`. The adapter resolves the actual full-parent row declaration, including its writer and output or written-value role. It rejects unknown, affine and ambiguous formats instead of treating the original rows as compact input. A slice uses one or more 128-channel output planes. Each plane retains its exact source range and reads at most two adjacent aligned parent blocks. `ChannelSpan` selects bits across a block boundary without arithmetic. Full parent view and writer stay authoritative.

DMA reads aligned parent blocks. `ChannelPlace` or `ChannelSpan` copies each range into private 128-wide rows before the consumer runs. An odd first channel, such as channel 3 of a four-channel parent, never becomes an unaligned DMA address. Actual input stride binds late. The adapter's requirements appear before its consumer in the whole-step schedule.

Internal reads use declared local producer slots and physical output indices. Two results of one producer can share geometry without sharing bits. Affine views preserve the underlying output index, so mask/dot identity does not confuse a saved buffer with the primary result. Cross-submission reads request the original output or written value's bounded publication, without aliasing those roles. Binding checks both parent and slice views plus allocation generation, epoch, pending writes and row extent. A host read can drop the live sidecar without forcing a parent repack. Partial output destinations still need a separate write protocol.

TODO(B3): route demanded read outputs directly through compatible producer exports. The current adapter adds one NPU read/write pass and a temporary buffer per projected input. Revisit when read-output routing can preserve these exact views, versions and lifetimes. This is not complete producer-to-consumer layout propagation.

`tests/run_row_inputs_hw.py` covers signed-zero and cross-band fills, old readers, later in-place writes, an internal projected input and projected BCE-style sequences after deliberate host readers of an output or written parent. Uniform-division cases check mixed scalar dtypes, signed zero and no host row pack. Wide cases require actual per-block stream counts, including a partial last block. Full acceptance waits until MAIN step 7 is complete.

## Boundary elementwise inputs

Supported elementwise stages can open on whole BF16 boundary operands, without
an existing NPU producer. Exact read versions, pending inputs and mutation
barriers still decide submission readiness. Constant/channel operands use the
existing prologue, including exact division. Scalar-only work stays on the host.

Elementwise alias outputs use `stage_node_results` and publish at their original
node events, including in-place aliases. All alias destinations pass whole-storage
preflight before allocation or dispatch. An older host reader between a submission
opener and an out= write must still see the old target. Partial and strided targets
remain unsupported instead of replacing a larger storage's sidecar.

`run_boundary_elementwise_planner.py` and `run_boundary_elementwise_hw.py` cover
boundary-only stages, exact read barriers and C3/C65 normalization. The hardware
fixture checks old readers, saved aliases, later in-place writes, the C3 clamp
attachment and one external-image pack. Focused checks pass for both channel
counts, including exact BF16 values, old readers and saved aliases. Native build,
metadata, actual-key preparation and hardware took129s in total, with no full gate.
Retained lab04 metadata now places preprocessing957/958/959 and985/986 on NPU
stages, alongside BCE1016/1017/1018 and uniform1055. This is not a fresh full lab run.
No kernel change or broad cache rebuild was needed for this increment.

## Engine admission

A copy that preserves destination pixels requires a declared whole zero/fill/uniform write or an exact fresh row output. A whole overwrite instead needs exact whole-storage preflight, not a predecessor row format. Both need a canonical whole or projected source ready before the copy, its exact logical read version and flat tensor/alias return roles. The source may follow zero. Source and destination channels split into 128-wide planes. Each destination intersects at most two source planes. A crossing first pass writes one private 128-wide temporary, and its second pass uses bit replacement to produce the final plane. Other planes write directly to the result. The declared pass list owns source blocks, logical ranges, previous-value reads, temporary writes and kernel needs before allocation. One temporary is reused only after each plane's drained stages. No intermediate value publishes to the target. All final planes publish together at the original copy event. Completed predecessor versions resolve through their exact weak storage and allocation stamp, even after the writer node releases its arguments. Actual target storage must equal the declared full logical parent. Parent strides must be canonical even for a singleton batch. Strided/noncanonical sources or targets and undeclared source versions remain coverage work.

Compatible finished raw convolution or sum tiles export the placed value. Zero has its own constant output. Finished derivative rows use a materialize adapter because a backward unary export is not the gradient engine's raw tile. Verified code or queue conflicts can also detach an attachment through the existing resource-aware partition. Materialize binds the real input row stride. One source chunk initializes only the first 64-channel band of its 128-channel tile, so placement ranges never read the unused band.

Portable hardware evidence covers placement after actual convolution, materialize and sum producers on all 32 workers. `tests/run_channel_initialization_hw.py` checks exact fused-conv, finished-derivative and sum/old-reader assembly with no host zero or internal repack. Its head-backward case checks the exact assembled gradient and dX/dW against the existing CPU BF16/FP32 bounds. dW must read the assembled rows directly. The image and two existing host loss-gradient inputs remain boundary packs, not assembly work.

Adds reading written snapshots stay ordinary sum/combine stages even when a backward reader follows. An identity-gradient sum would introduce BFP16 requantization and change BF16 rounding and signed-zero behavior. A narrow logical value may occupy zero-filled 128-wide raw rows. The normal source binder accepts that format while retaining the existing grid, extent and logical-channel masks.
