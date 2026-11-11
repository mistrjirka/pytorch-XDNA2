# Channel write values

`_native/channel_writes.h` describes a logical image initialized with zero and then written through channel views. Catalogue `VALUE_WRITES` rules supply the semantics. The pure planner retains `channel_reads` descriptions before execution. These descriptions do not place an engine or replace any original write.

- Supply explicit `Zero` and `Copy` semantics. An unknown writer never implies zero.
- Follow the destination's pre-write `Dataflow::Read` to recover its earlier version. A partial alias result does not describe its parent.
- Require an exact full-view zero initialization. Logical dimensions do not prove allocation capacity.
- Keep ordered assignments. A later copy replaces overlapping channels. It does not add them.
- Retain source reads, writer versions and intermediate observers. Reject a source changed after its copy until saved device versions support that case.
- Preserve original mutation events. A value description is not permission to erase a write, move its deadline or replace a storage-wide sidecar.

`initialize_copy` also describes a direct zero-plus-copy pair at the copy event itself. It takes the parent from the explicit zero argument, so it needs no invented whole-parent reader. The result retains both catalogue rules and intermediate readers. Engine admission must still prove source readiness at the chosen start, supported tile geometry and actual result roles. A source produced after zero is valid copy semantics, not permission to compute that copy before zero.

The focused contract test uses the real graph tracer with synthetic mutations and optional retained graph data:

```sh
python tests/test_channel_writes.py --graph /path/to/graph.json
```

The optional graph check expects the retained RGB-plus-mask assembly fixture. Normal test discovery uses only the general synthetic cases. Graph data is parsed at runtime to avoid compiling hundreds of initializer expressions under sanitizers.

## Event-time results

`stage_node_results` retains completed results without marking the node done. Fresh results own their tensor. Alias results own only immutable row-buffer snapshots, never their destination tensor. This avoids a cycle through the destination's pending writer.

`execute_node` publishes staged results at the original node event, with its dispatch context restored. It validates every alias target before any read barrier, finishes old pending writes, preserves old readers and checks allocation generation, epoch and extent again before publication. A failed preflight publishes no target. Dropped and failed nodes release their staged owners.

Whole aliases require a contiguous BF16 image whose logical storage extent equals the output extent. Extra BO capacity is allowed, but extra logical storage is not.

A single channel copy can instead use `ZeroBased` scope. A per-invocation `ZeroWriteVersion` records the exact whole view, writer sequence and weak storage/allocation stamp only after the original zero event completes. The copy must match its exact slice and that completed version. It returns the original slice alias while publishing the verified whole-parent row snapshot. Missing completion, a later write, allocation replacement, another storage or a changed extent rejects publication. No tensor or BO owner lives in the version cell.

This does not cover arbitrary partial writes or multiple assignments. Those still need their actual prior contents and replace/merge computation. The catalogue `channel_init` lowering wires a direct pair into the staging APIs. Existing direct alias publication is unchanged.

## Written row references

`row_declarations::Written{node,sid}` identifies a whole value after a mutation. It is distinct from `Output{node,index}`. `declare_written` requires a real mutation of that storage and a whole BF16 row recipe owned by that writer. It does not infer allocation capacity from the original partial view.

`written_rows` requires the exact full read view and writer version. Channel projection can instead retain a `Written` reference with the exact source slice. A later mutation cannot reuse the older declaration. Duplicate declarations are ambiguous and cannot fall back to a returned-output role. Existing primary-output consumers keep their output-only contract until explicitly migrated.

The `window.channel_layout` handler declares written snapshots. Normal forward row-format lookup accepts these exact written references, but the bounded saved-source store still accepts output roles only. A host materialization can therefore cause a repack until that store migrates. Native publication validates actual storage extent and allocation versions at the original event.

## Engine admission

A pair requires a whole source available before zero, unchanged by later graph writes, flat tensor/alias return roles and at most one 128-channel tile. Actual target storage must equal the declared full logical parent. Parent strides must be canonical even for a singleton batch, since private result tensors retain those exact logical strides. Unsupported cases keep their original operations with a named coverage reason. Later sources need independent scheduled zero work, multiple blocks need a replace/layout mover, and changed sources need exact saved device versions.

Compatible finished raw convolution or sum tiles export both placed and zero values. Finished derivative rows use a materialize adapter because a backward unary export is not the gradient engine's raw tile. Verified code or queue conflicts can also detach an attachment through the existing resource-aware partition. Materialize binds the real input row stride. One source chunk initializes only the first 64-channel band of its 128-channel tile, so placement ranges never read the unused band.

Portable hardware evidence covers placement after actual convolution, materialize and sum producers on all 32 workers. `tests/run_channel_initialization_hw.py` checks exact fused-conv, finished-derivative and sum/old-reader assembly with no host zero or internal repack. Its head-backward case checks the exact assembled gradient and dX/dW against the existing CPU BF16/FP32 bounds. dW must read the assembled rows directly. The image and two existing host loss-gradient inputs remain boundary packs, not assembly work.

Adds reading written snapshots stay ordinary sum/combine stages even when a backward reader follows. An identity-gradient sum would introduce BFP16 requantization and change BF16 rounding and signed-zero behavior. A narrow logical value may occupy zero-filled 128-wide raw rows. The normal source binder accepts that format while retaining the existing grid, extent and logical-channel masks.
