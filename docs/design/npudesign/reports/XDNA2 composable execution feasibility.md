# Layout and code memory gate XDNA2 composability

The backend sits about five structural steps from the proposal, not one optimization away. It has the fragment mechanism for conv3x3 and a working one-switch-per-step policy for weight gradients. It has no multi-stage program, no graph-wide layout assignment, no NPU engines for the non-conv chain, and no plan for the 16 KB per-core code limit. Local measurements put about 87 ms of the 380 ms step in host pack, unpack and sync, and about 120-135 ms in CPU elementwise and normalization work. A realistic first target is 230-270 ms, with a floor near 200-240 ms unless stages hand data over on-chip. The proposal is reasonable in direction and broadly correct about the hardware, but its 2.5 ms switch figure conflates three different costs, its 16 KB code limit makes program splitting the default, and its DDR-between-stages rule leaves the dominant NPU-side data movement in place.

Labels in this report: **local** means measured on the lab04 part and recorded in [local_baseline.md](/home/jirka/Dokumenty/npudesign/research_notes/XDNA2%20composable%20execution%20feasibility/local_baseline.md). **Published** means a public source with a link. **Unverified** means inferred, reported without a benchmark, or not yet measured on this part. The two numbers that most need local confirmation are the in-stream device-image reload cost and the inter-stage barrier.

## The gap is 87 ms of layout churn and 130 ms of host compute

One training step takes **376-419 ms** on the lab04 GAN (MyNet plus VGG perceptual loss, batch 64, 64x64, bf16, 16-bit brain float, power-saver profile). The NPU is busy for about **150 ms**. The host is busy or waiting for about **230 ms** (local). The proposal attacks the host share, not the NPU arithmetic.

| Item | ms per step | Composition |
|---|---|---|
| Forward conv calls | ~98 | host pack ~50, NPU wait ~22, unpack and sync ~25 |
| Backward conv calls | ~102 | NPU dX wait ~41, sync ~8, pack ~4, CPU convs and entry ~49 |
| Optimizer | ~50 | waits for the deferred dW program (dW NPU ~66) |
| Activation backward | ~32 | CPU, 20 calls |
| BatchNorm backward | ~24 self, ~38 total | CPU |
| Gradient adds | ~34 | 92 calls, CPU |
| Other CPU work | ~30 | pool, upsample, threshold, copies |
| **Total** | **376-419** | NPU ~150, host ~230 |

The interior layout work is **50 ms of forward pack, 25 ms of forward unpack and sync, 4 ms of backward pack, and 8 ms of backward sync**. Most of that 87 ms disappears if each producer writes the layout its consumer reads and no CPU op touches the tensor in between. A first implementation should expect to remove 60-80 ms, because the first input and the final output still cross the host boundary. The same rule removes the clflush syncs (cache-line flushes) that the host pays when it touches an NPU buffer, about **15 us/MB** (local). Those syncs disappear only if no CPU op reads the intermediate between stages.

The CPU non-conv chain adds about **120-135 ms**. Moving it to the NPU does not delete the work. It converts host time into NPU time. On this part the conversion is favorable: the NPU has 230 ms of idle time per step, and the ops are simple elementwise passes and reductions. A reasonable estimate is 40-60 ms of new NPU time for 120-135 ms of removed host time, a net **60-90 ms** saving. That figure is an estimate, not a measurement.

The NPU floor is set by work the proposal does not remove. dW (weight gradient) is **66 ms**, dX (input gradient) is 41 ms, forward conv is 22 ms, and the rest is about 21 ms. Adding the moved elementwise work gives a floor near **200-240 ms**. Going below that requires less NPU-side data movement, not less host work.

The reason is that the conv kernel is already data-movement and conversion bound. A no-op core kernel takes **64%** of real time, and a 2.25x reduction in MACs in the upsample fold did not reduce NPU time (local). The proposal removes host conversion but keeps a DDR write and a DDR read between every pair of stages. It therefore removes the cheaper half of the data movement.

Size makes the same point. A 64x64x64 bf16 activation is 512 KB. One core has 64 KB of data memory. The tensor must spread across columns, so a full-tensor barrier usually means a DDR round trip, not a memory-tile handoff (local). The published whole-model designs that do keep intermediates on-chip use memory tiles and smaller chunks ([AIE4ML](https://arxiv.org/html/2512.15946v2)).

A second coupling matters. Layout handoff pays only when the consumer is an NPU stage. A CPU op between two convs forces a host read whatever the layout is. The forward pass is closer to the goal because the conv3x3 binary already has a BN-apply plus activation prologue and an activation-backward plus per-channel-sum epilogue (local). The backward pass needs new engines before its handoffs can be direct.

The current design also already pays a full barrier per layer, enforced by the host sync. The proposal moves the same dependency into the instruction stream. It does not add serialization. It removes host work around a serialization that already exists.

## Four of eight proposal elements do not exist yet

| Proposal element | Current state | Distance |
|---|---|---|
| Engine with prologue and epilogue | conv3x3 only, runtime-parameter bricks, 14.1 KB of 16 KB | Extend to 1x1, stem, non-conv |
| Several stages per program | one conv layer per host dispatch | Build a multi-stage container |
| Chunk loop with a full barrier | implicit in conv tiling, no program-level loop | Build the schedule |
| Graph-aware compile | lazy recording, per-op layout choice | AOTAutograd plus layout assignment |
| Switch only when needed | dW batched, one 2.6 ms switch per step | Three-tier cost model |
| Non-conv engines on NPU | all on CPU | New engines |
| Normalization as its own stage | decided locally, not built | BN backward stage |
| Epilogue that changes layout | proven in a spike | Integrate and budget descriptors |

The backend is a per-op dispatcher with a strong conv engine, not a program compiler. Each conv layer costs **0.1-0.2 ms** of fixed host dispatch (local). Three elements are partly done. The conv3x3 binary selects prologue and epilogue bricks through runtime parameters, so the fragment idea is validated in silicon. Weight gradients already run as a separate device image, batched after the last dX, so the step pays **one 2.6 ms context switch** (local). The layout-changing epilogue is proven: the upsample-fold conv writes the standard big-grid layout with a chained shim buffer-descriptor pattern. The limits are **16 buffer descriptors per shim tile** and a **task queue depth of 4** (local).

The missing parts are structural. No instruction stream runs stage A, waits, then runs stage B without returning to the host. No graph-level pass chooses layouts, so each op decides locally and the next CPU op forces an unpack. No NPU engine exists for activation backward, BN backward, gradient adds, pooling, upsample, or Adam. Those are the 120-135 ms of host compute.

The proposal's "program" needs a definition before the distance can be closed. If a program means one xclbin (the XRT runtime container that holds device images) or one device image, several engines per core contradicts the 14.1 KB of 16 KB already used. If a program means one full-ELF container that can load several device images in stream, several stages per container is feasible. The second reading is the one the hardware supports. It is also the one the mlir-aie reconfiguration work implements: one dispatch, a coordinator runtime, and several configure-and-run scopes ([reconfiguration README](https://github.com/Xilinx/mlir-aie/blob/main/programming_examples/basic/reconfiguration/README.md)).

## The 2.5 ms switch is the wrong number to optimize

The proposal treats a program change as a 2.5 ms event. The local measurement is **2.6 ms for a hardware-context switch between two xclbins** (local). That number is real, but it is the most expensive of three different operations.

| Operation | Cost | Status |
|---|---|---|
| Host dispatch of the same image | 0.1-0.2 ms | local, consistent with 50-100 us third-party reports ([dotLLM](https://github.com/jamesburton/dotLLM/issues/1285)) |
| In-stream device-image reload (`LOAD_PDI`) | about 0.09-0.5 ms | unverified |
| Hardware-context switch between xclbins | 2.6 ms | local |

In-stream reload is the operation the proposal needs. mlir-aie supports a `LOAD_PDI` instruction inside the NPU instruction stream, and the full-ELF flow can expand it into register writes or control packets ([AIEX dialect](https://xilinx.github.io/mlir-aie/AIEXDialect.html), [mlir-aie issue 2605](https://github.com/Xilinx/mlir-aie/issues/2605)). No published benchmark gives the npu2 cost. One unmerged PR reports 147 us per run without configure-once and 59 us with it, which implies about **88 us** for the reload path in that design ([PR 3867](https://github.com/Xilinx/mlir-aie/pull/3867)). A comment in the same work reports about **0.47 ms per reload pair**. Both figures are unverified. A local measurement is required.

At 2.6 ms, **three to five separate xclbin programs per step cost 8-13 ms**, about 2-3% of the step. That is affordable. The proposal's fear of program switches is misplaced at pass granularity. The expensive mistake is a host round trip per layer, not a switch per pass.

The 16 KB code limit matters more. The conv3x3 core uses **14.1 KB of 16 KB** (local). One engine variant consumes almost a whole core's program memory. A core cannot hold a conv engine and an elementwise engine at once. The array has **32 cores** (8 columns by 4 cores), so there are two mappings.

**Spatial:** assign different stages to different column groups. Every stage stays resident, but each stage runs at a fraction of the array width. **Temporal:** reload the device image between stages. Each stage keeps full width, but a reload resets core state and locks, so runtime parameters and scratchpad values must be rewritten.

For a 64x64 model, temporal reload looks better. Splitting 8 columns into two stage groups halves each stage's throughput, which costs more than a reload. The reload path also has a toolchain precedent. One full-ELF container can hold all stage images, and the command processor can load them in stream. Firmware 6.12 and later gives every hardware context all columns, so two xclbins always switch (local). One container with in-stream reloads is the only way to change core programs over time without the 2.6 ms cost.

Two implementation risks are known. A reload resets locks and core state, so runtime parameters must be rewritten after each reload ([AIEX dialect](https://xilinx.github.io/mlir-aie/AIEXDialect.html)). An external device image hides its static buffer descriptors, so later runtime descriptors need explicit IDs to avoid collisions ([issue 3906](https://github.com/Xilinx/mlir-aie/issues/3906)). Both are manageable. Both add stream instructions.

The DMA limits then decide which handoffs are legal. A direct layout change must fit **16 buffer descriptors per shim tile** and a **task queue depth of 4**, with transfers described in at most 4 dimensions (local). The proven upsample-fold epilogue fits a chained descriptor pattern inside that budget. An arbitrary permutation, such as channels-last to rows, likely does not. This makes one canonical activation layout a feasibility requirement, not only a performance choice.

| Producer -> consumer | Handoff | Limit or risk |
|---|---|---|
| conv3x3 -> activation -> conv3x3 | same rows layout, epilogue and prologue | already exists for some cases |
| conv -> BN statistics | per-channel sums in producer epilogue, C-value finalize, consumer prologue applies scale and shift | tiny finalize, full barrier |
| dX -> activation backward plus BN backward | two-input stage, same layout | do not fuse into dX, 27% slower locally |
| conv -> pool or upsample | rows layout, spatial change | upsample-fold descriptor pattern proven |
| conv -> dW | reduction over the batch | real full barrier, separate stage |
| any -> CPU fallback (1x1, stem, Adam) | host read, unpack, clflush | reintroduces the 87 ms cost |
| permute or channels-last | descriptor-heavy re-layout | likely exceeds 16 buffer descriptors |

The **27% regression** is the strongest local signal about normalization. Fusing BN backward into the consumer dX was correct but ran **521 ms against 411 ms**, because the consumer read two input tensors and kept fewer groups in flight (local). A separate host pass cost only **0.8 ms per layer**. Published practice agrees. BNFF splits BN into a producer-side statistics pass and a consumer-side apply pass ([BNFF](https://ar5iv.labs.arxiv.org/html/1807.01702)). NVIDIA puts BN statistics in the producer conv epilogue and BN apply in the consumer, and later moves apply into weight gradients ([MLPerf v2.1](https://developer.nvidia.com/blog/leading-mlperf-training-2-1-with-full-stack-optimizations-for-ai/)). cuDNN keeps BN backward as its own engine or pairs it with activation backward ([cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.10.2/api/cudnn-cnn-library.html)). The proposal's decision to leave normalization undecided is right. The answer is a separate BN backward stage, with statistics in the producer epilogue and apply in the consumer prologue.

## Published stacks prove the direction, not the training case

The proposal is reasonable given the hardware and toolchain, with four corrections.

| Proposal section | Verdict | Main reason |
|---|---|---|
| 1. Core idea | Reasonable with one correction | Multi-stage programs exist on NPU2, but "program" must mean a full-ELF container, not one device image per core |
| 2. Two execution scales | Reasonable for v1, conservative | A full barrier matches BN and simple tiling, but it gives up the on-chip streaming that published whole-model designs use |
| 3. Reusable fragments | Sound | Runtime-parameter bricks prove the mechanism, and 14.1 KB of 16 KB caps the library |
| 4. Graph-aware compilation | Necessary and feasible | AOTAutograd gives the joint graph, XLA and Inductor give the layout precedents, code linking is the open part |
| 5. Switch policy | Right cost order, wrong granularity | 2.6 ms is the context switch, not the reload, and code memory makes splitting the default |
| 6. Execution rules | Mostly correct | "No switch for several engines" holds only across cores or with in-stream reload |

The four corrections are: define a program as a full-ELF container, replace the single 2.5 ms switch price with a three-tier model, expect 3-5 programs per step rather than one, and treat the backward pass as a separate design problem.

The feasibility evidence is strong for inference-style chains. The mlir-aie examples run a whole MobileNet V3 on the 4x8 Strix array, Llama 3.2 1B across all 16 layers with on-chip token feedback, and YOLO26n with the whole graph on NPU2 ([mlir-aie examples](https://github.com/Xilinx/mlir-aie/tree/main/programming_examples/ml)). AIE4ML chains 7 layers through memory tiles at **97.3% scaling efficiency** and 113.4 TOPS on an INT8 MLP ([AIE4ML](https://arxiv.org/html/2512.15946v2)). MLIR-AIR cut a LLaMA 2 attention block from **834 us to 373 us** by fusing its kernels into one kernel ([MLIR-AIR](https://arxiv.org/pdf/2510.14871)). These are hand-built, quantized designs, mostly int8 or ui8. The local backend is bf16 training. The mechanism transfers. The datapath and the backward pass do not.

The case for few programs is also published. Per-layer offload of GPT-2 GEMMs gave **3.1x forward and 2.8x backward GEMM speedup but only 1.7x end to end**, because dispatch, copies and transposes stayed on the host ([Rösti and Franz](https://arxiv.org/html/2504.03083v1)). That is the closest training precedent, and it is NPU1, not XDNA2. It supports the proposal's direction and sets the floor the proposal must beat.

Graph-wide layout assignment is standard practice, not a research risk. Inductor keeps layouts flexible, freezes them when a consumer imposes a constraint, and inserts copies at conflicts ([Inductor](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/ir.py)). XLA uses preferred layouts greedily and materializes conflicts as transposes ([XLA](https://openxla.org/xla/hlo_to_thunks)). AOTAutograd (PyTorch's ahead-of-time autograd tracer) produces one joint forward-backward graph and partitions it into separate forward and backward graphs ([dev-discuss](https://dev-discuss.pytorch.org/t/how-does-torch-compile-work-with-autograd/1621)). The realistic outcome is **2-3 programs per step**, not one, and possibly 4 if dW and the optimizer stay separate. At 2.6 ms per context switch that is 5-10 ms.

The training-specific gap is real. No retrieved work plans layouts for a backward pass or a parameter-gradient reduction. The forward chain has strong precedents. The backward chain does not. dW is **66 ms of NPU time**, the largest single NPU item locally, and it reduces over the batch. That reduction is a genuine full barrier. The composable design must treat dW as a first-class stage and decide whether it shares the dX container or keeps its own image. The current backend already batches dW after the last dX to pay one switch. That instinct is right.

One more published fact changes the value of host work. The NPU blocks the host until each submission completes, unlike an asynchronous GPU stream ([HeteroMosaic](https://arxiv.org/html/2607.12839v2)). Host work therefore does not overlap NPU work for free. This raises the value of removing host work, and it makes a runlist or a separate host thread a useful interim bridge. Neither removes layout work ([XRT runlist](https://xilinx.github.io/XRT/master/html/xrt_native_apis.html)).

## Five structural steps, in dependency order

**1. Build a multi-stage container and measure the real reload and barrier.** Put every stage image in one full-ELF container, sequence the stages with a coordinator runtime, and measure `LOAD_PDI`, an expanded control-packet path, and the inter-stage barrier on the lab part. This is the gate. If reload is under about 0.5 ms, temporal staging wins and the rest of the plan is viable. If it is near 2.6 ms, the design must use spatial stage groups. Direct impact: none. It decides every later choice.

**2. Choose one canonical activation layout and assign layouts over the graph.** Use one rows layout for all NPU activations, with chunk width as a per-kernel tiling parameter. Make each producer epilogue write what the consumer prologue reads. This removes most of the **87 ms** of pack, unpack and sync, with a first-version saving of about **60-80 ms** once step 3 removes the CPU ops in between. It also removes the per-op layout decisions that recreate packs at every CPU boundary.

**3. Move the non-conv chain onto the NPU.** Add engines for activation backward, BN statistics and apply, BN backward, gradient adds, pooling, upsample, and Adam. Cover the remaining activation backward cases and pair them with BN backward in one stage, because both read the same tensor. Keep BN backward out of dX, and extend activation backward fusion only where it already pays. Fuse gradient adds into the consumer dX epilogue. This removes **120-135 ms** of host compute at an estimated **40-60 ms** of new NPU time, a net **60-90 ms**. Do it with step 2, because a CPU op between convs re-forces the unpack.

**4. Capture the whole step and partition it.** Use AOTAutograd to capture one joint forward-backward graph, then partition it into forward, backward-dX, dW, and optimizer programs. Add a graph-level layout constraint solver with the canonical layout as the default and explicit copies only at conflicts. This makes steps 2 and 3 systematic rather than hand-coded. Expect **3-5 programs** and **8-13 ms** of switch cost.

**5. Build the code-memory and fragment plan.** Use one engine variant per device image, choose reload or spatial assignment per stage, rewrite runtime parameters after each reload, and give every runtime buffer descriptor an explicit ID. Budget each fragment against the 16 KB core. Without this, the 14.1 KB conv core limits the design to one engine per core and the fragment library cannot grow.

Steps 2 and 3 together take the measured step from **380 ms to roughly 230-270 ms**. Steps 1, 4 and 5 make that result stable and remove the host round trips. The floor for this architecture is about **200-240 ms**, set by NPU work, of which dW is 66 ms. Going below that needs chunk-level on-chip handoff between stages, which the proposal lists as future work, or less NPU-side conversion.

## Conclusion

The proposal aims at the right problem but prices the wrong constraint. The 2.5 ms switch is affordable at pass granularity. The binding limits are **16 KB of code per core** and the **backward-pass layout algebra**. The first makes spatial or temporal staging mandatory. The second has no published precedent and must be designed locally.

Three findings should change the plan. First, the forward pass is close because the BN-apply and activation fragments already exist, while the backward pass is not, because activation backward, BN backward, gradient adds, and dW have no direct-handoff design. Second, the DDR-between-stages default caps the gain near 2x. The published whole-model results come from keeping intermediates on-chip, not from removing host conversion alone. Third, the 2.5 ms figure should become a measured three-tier cost model: host dispatch, in-stream reload, and hardware-context switch. Without that model the compiler will over-favor one program and under-use in-stream reload.

The next action is the gate measurement: run `LOAD_PDI` and an inter-stage barrier on the lab part, and compare them with the 2.6 ms context switch. That one result decides whether the rest of the architecture is temporal or spatial.
