# Multi-layer neural-network execution on AMD AI Engine / XDNA arrays: how production and research stacks structure it

Scope: how each stack maps a whole network (many layers) onto an AIE/XDNA array, and what it concludes about one monolithic general engine (overlay plus per-layer control code) versus several specialized programs/accelerators, layer fusion, and layout propagation. Sources are 2023-2026 unless noted. All quotes are from the fetched page; items not confirmed by a primary source are marked **unverified**.

Context for the implications: the proposed design (see `/home/jirka/Dokumenty/npudesign/NPU_Execution_Architecture_v3.md`) compiles a network into one or few NPU programs, each holding several engine stages with prologue/epilogue fragments, full barriers between dependent stages, and program switches only when 16 KB per-core code memory forces it or when a switch (~2.5-2.6 ms working estimate) is amortized.

---

## AMD Ryzen AI Software / Vitis AI for the NPU

### Takeaway
The production stack is an ONNX Runtime execution provider that partitions the ONNX graph automatically between NPU and CPU, then compiles the NPU subgraph for the device. For the NPU1 generation the runtime loads a device-family overlay xclbin (`4x4.xclbin` for PHX/HPT, `AMD_AIE2P_4x4_Overlay.xclbin` for STX/KRK); the `1x4` and `Nx4` overlays are deprecated. Public documentation does not describe per-layer control code, instruction streams, or inter-layer layout chaining. Those internals are only visible in the open-source IRON path, which produces an xclbin plus a separate instruction file.

### Cited Findings
- The Vitis AI execution provider "automatically partitions" the ONNX graph: NPU-supported operators run on the NPU, the rest on the CPU; an optional JSON report lists placement per node. The documented example has 398 of 400 nodes on the NPU (the two CPU nodes are QuantizeLinear and DequantizeLinear) — [AMD Ryzen AI docs, Model Compilation and Deployment, latest](https://ryzenai.docs.amd.com/en/latest/modelrun.html)
- Compilation happens on first model load. The result is cached as an ORT EP context file or in the Vitis AI EP cache directory; caches "should not be reused across different versions of the Vitis AI EP" — [AMD Ryzen AI docs, latest](https://ryzenai.docs.amd.com/en/latest/modelrun.html)
- Overlay binaries are device-family-specific: `4x4.xclbin` for PHX/HPT and `AMD_AIE2P_4x4_Overlay.xclbin` for STX/KRK. The `1x4.xclbin` (PHX/HPT) and `AMD_AIE2P_Nx4_Overlay.xclbin` (STX/KRK) "are no longer supported and should not be used" — [AMD Ryzen AI docs, latest](https://ryzenai.docs.amd.com/en/latest/modelrun.html); also [Runtime Setup 1.3](https://ryzenai.docs.amd.com/en/1.3/runtime_setup.html)
- Backends: `X2` is the default target for STX/KRK and newer devices; `X1` is the legacy backend. For PHX/HPT INT8 CNN models the `xclbin` option must point at the 4x4 file — [AMD Ryzen AI docs, latest](https://ryzenai.docs.amd.com/en/latest/modelrun.html)
- BF16 models "do not use xclbin"; they take a compile configuration file instead — [AMD Ryzen AI docs, latest](https://ryzenai.docs.amd.com/en/latest/modelrun.html)
- CPU fallback is configurable in Ryzen AI 1.4: "CPU fallback or exception" for the ONNX Runtime EP — [Ryzen AI 1.4 release notes via Runtime Setup docs](https://ryzenai.docs.amd.com/en/1.4/modelrun.html)
- The documented provider option `preferred_data_storage` (auto / vectorized for CNNs / unvectorized for Transformers) is the only layout-related knob exposed at the EP boundary — [AMD Ryzen AI docs, latest](https://ryzenai.docs.amd.com/en/latest/modelrun.html)
- On the open-source path, MLIR-AIE's `aiecc` C++ compiler generates NPU instructions plus CDO/PDI/xclbin artifacts. A community IRON example loads an xclbin together with a separate instruction file through XRT — [Phoronix on MLIR-AIE 1.3](https://phoronix.com/news/MLIR-AIE-1.3); [Phoenix NPU1 IRON kernels](https://huggingface.co/mrtib/phoenix-npu1-iron-kernels)

### Inferences
- The production flow behaves like a fixed device overlay plus a compiled per-model instruction/data schedule, not like one fully custom bitstream per network. The overlay name (`4x4_Overlay`) and the per-model compile cache support this reading. Whether the per-model artifact contains per-layer control code in the DPU sense is **unverified**; AMD's public docs never say.
- The `4x4` versus `1x4` names describe array shape (columns x rows) of the AIE partition exposed to the NPU runtime. Ryzen AI 1.5 notes that 4 columns have shim access to memory, which matches the 4x4 choice (see CHARM and Rösti below).
- The EP boundary is coarse: unsupported ops fall back to CPU, which forces a host round trip and a layout conversion at each fallback edge. The 398/400 split shows this is rare for a supported CNN, but a training backend must expect elementwise/normalization ops to be the fallback candidates unless NPU kernels exist.
- For an XDNA2 training backend, the production stack offers no public mechanism for chaining layers inside one program with explicit layouts. A custom compiler such as the proposed one must build that itself, on the IRON/MLIR-AIE level.

### Gaps
- No public AMD document describes per-layer instruction/control code inside the overlay, the layout of intermediate tensors between NPU layers, or whether the compiler can fuse elementwise ops into a conv/GEMM. All **unverified**.
- No public number for NPU dispatch latency, overlay switch time, or CPU<->NPU copy cost in the production stack.
- The relationship between "X1/X2 target" and the underlying xclbin generation is not explained beyond the option table.

---

## IREE-AMD-AIE (nod-ai/iree-amd-aie)

### Takeaway
The IREE plugin is explicitly "an early-phase IREE compiler and runtime plugin for targeting AMD NPUs." Its public landing page does not document multi-dispatch layout propagation, elementwise fusion, or reconfiguration; the architecture overview is marked "out of date." Evidence from the wider IREE/MLIR ecosystem shows that IREE's model is dispatch-granular with pack/unpack at dispatch boundaries, and that fusing a chain of kernels into one dispatch produced a 2.24x latency win in MLIR-AIR on one AIE core.

### Cited Findings
- Repository self-description: "This repository contains an early-phase IREE compiler and runtime plugin for targeting AMD NPUs with IREE." The architecture section is titled "Architectural overview (out of date)" — [nod-ai/iree-amd-aie README](https://github.com/nod-ai/iree-amd-aie)
- The plugin uses Peano/llvm-aie for AIE core code; Chess is optional "for best performance (but slower compilation times)." The runtime uses an external HAL driver named `amdxdna` — [nod-ai/iree-amd-aie README](https://github.com/nod-ai/iree-amd-aie)
- IREE's dispatch model partitions the program into dispatches, and workers within a dispatch are not expected to synchronize, which is why cross-dispatch fusion matters — [AMD IREE slide deck, "data tiling", LLVM devmtg 2025](https://www.llvm.org/devmtg/2025-06/slides/technical-talk/wang-data-tilling.pdf)
- On the CPU path, IREE lowers `set_encoding` to `tensor.pack`, the GEMM to `linalg.mmt4d`, and `unset_encoding` to `tensor.unpack`; the issue argues pack fusion is required to see significant gains — [IREE issue #16933](https://github.com/openxla/iree/issues/16933)
- A 2025 arXiv paper on scalable packed layouts states that pack/unpack can be "fused into producers and consumers of the matrix multiplication, or propagated across adjacent operations when profitable," and that packed layouts carry padding semantics because tiles are rounded up — [Scalable Packed Layouts for Vector-Length-Agnostic ML Code Generation, arXiv 2605.12445](https://arxiv.org/pdf/2605.12445)
- MLIR-AIR (arXiv 2510.14871, Oct 2025) reports fusing the kernels of a LLaMA 2 attention block into one kernel cut latency from 834 us (each component an independent kernel) to 373 us (all fused), about 2.24x. The prototype used one AIE core and did not exploit spatial parallelism — [From Loop Nests to Silicon, arXiv 2510.14871](https://arxiv.org/pdf/2510.14871)
- The same paper reports compiler-generated matmul designs within 5 percentage points of hand-optimized MLIR-AIE designs — [arXiv 2510.14871](https://arxiv.org/pdf/2510.14871)
- A 2025 end-to-end AIE compiler paper (AIE4ML) characterizes IRON as a low-level expert toolkit: "scaling workloads across the 2D array, finding correct and optimized placement, and managing buffer tiling are left to the designer" — [AIE4ML, arXiv 2512.15946](https://arxiv.org/html/2512.15946v2)

### Inferences
- IREE on AIE inherits a dispatch-per-kernel model with explicit pack/unpack (layout) dispatches at the edges. Unless the backend fuses those into producers/consumers, every layer boundary pays a layout conversion plus a dispatch, which is exactly the cost the proposed design tries to remove with prologue/epilogue fragments.
- The 834 -> 373 us LLaMA attention result is the clearest public number that inter-kernel layout/launch overhead, not arithmetic, dominates small AIE kernels. It supports compiling several dependent stages into one program.
- The "out of date" note plus "early-phase" status means IREE-AMD-AIE cannot currently be treated as evidence for or against multi-stage programs. It is evidence that the community is still at dispatch granularity.
- For XDNA2 training: prologue/epilogue fragments map naturally onto IREE's pack/unpack fusion, but the proposed full barrier between stages is stricter than IREE's async dispatch model. A training backend may need to expose the barrier explicitly rather than rely on the runtime.

### Gaps
- No retrieved source states how iree-amd-aie handles multiple dispatches resident on the array at once, or whether it reconfigures the array between dispatches. **Unverified.**
- No public measurement of dispatch or reconfiguration overhead for iree-amd-aie on XDNA2.
- No source found that describes cross-dispatch layout propagation implemented in iree-amd-aie itself (as opposed to generic IREE upstream).

---

## Riallto and mlir-aie IRON multi-layer pipelines

### Takeaway
The mlir-aie `programming_examples/ml` tree now contains real multi-layer and whole-model designs for NPU2: a fused ResNet bottleneck, a ResNet with conv2_x across several NPU columns, end-to-end MobileNet V3 on the 4x8 Strix array, a 16-layer Llama 3.2 1B with on-chip token feedback and KV cache, and YOLO26n with the whole graph on NPU2. These are hand-built dataflow programs, not compiler output, and they demonstrate that multi-stage, multi-column execution on XDNA2 is practical. Riallto is the older, educational Python layer over AIE and is the baseline that ARIES beats by up to 22.58x on a ResNet residual layer.

### Cited Findings
- `programming_examples/ml/bottleneck`: "Residual block with 1x1, 3x3, and 1x1 convolutions, using kernel fusion and dataflow optimizations" (ui8) — [Xilinx/mlir-aie programming_examples/ml](https://github.com/Xilinx/mlir-aie/tree/main/programming_examples/ml)
- `programming_examples/ml/resnet`: "ResNet with conv2_x layers offloaded, using depth-first bottleneck blocks across multiple NPU columns" (ui8) — [same](https://github.com/Xilinx/mlir-aie/tree/main/programming_examples/ml)
- `programming_examples/ml/mobilenet`: "End-to-end MobileNet V3 inference across the 4x8 array of the Strix NPU2, using seeded random, untrained weights" — [same](https://github.com/Xilinx/mlir-aie/tree/main/programming_examples/ml)
- `programming_examples/ml/llama_3_2_1b`: "Llama 3.2 1B decode and prompt on NPU2 across all 16 layers, with on-chip token feedback and a growing KV cache" (int8) — [same](https://github.com/Xilinx/mlir-aie/tree/main/programming_examples/ml)
- `programming_examples/ml/yolo26n`: "Stock Ultralytics YOLO26n object detection at 640x640, with the whole graph on NPU2, taking a uint8 image and producing 300x6 detections" (int8) — [same](https://github.com/Xilinx/mlir-aie/tree/main/programming_examples/ml)
- `programming_examples/ml/mm_activation_epilogue` exists but has no description on the page; `conv2d` offers "an option to fuse ReLU into the output"; `norm` provides RMSNorm/LayerNorm variants, one fusing a per-column affine transform and an fp32->bf16 cast — [same](https://github.com/Xilinx/mlir-aie/tree/main/programming_examples/ml)
- MobileNet V3, YOLO26n, and Llama 3.2 1B designs are measured nightly with a public latency/throughput dashboard — [same](https://github.com/Xilinx/mlir-aie/tree/main/programming_examples/ml)
- Riallto is "an open-source project meant to help newcomers get into AMD's AI Engine technology" and provides educational examples for Ryzen AI NPUs; the NPU appears as "IPU" in some Ryzen AI documentation — [AMDResearch/Riallto](https://github.com/AMDResearch/Riallto)
- ARIES reports "up to 22.58x speedup" on a ResNet residual layer compared with "optimized SOTA work Riallto on Ryzen-AI NPU" — [ARIES, FPGA 2025, PDF](https://www.csl.cornell.edu/~zhiruz/pdfs/aries-fpga2025.pdf)
- AIE4ML contrasts its own fully on-chip multi-layer chaining (through memory tiles) with CHARM, "which still relies heavily on PL-side buffering, aggregation and control" — [AIE4ML, arXiv 2512.15946](https://arxiv.org/html/2512.15946v2)

### Inferences
- The existence of `resnet` (conv2_x across multiple columns), `mobilenet` (whole model, 4x8 array) and `llama_3_2_1b` (all 16 layers, on-chip token feedback) is direct evidence that one XDNA2 program can hold many layers and that inter-layer data can stay on-chip without host round trips.
- "Depth-first bottleneck blocks" and "kernel fusion and dataflow optimizations" indicate the mlir-aie authors fuse within a block and stream block-to-block, rather than launching one program per layer. This is the closest public analogue to the proposed multi-stage program.
- These designs are hand-written IRON/MLIR-AIE, so they prove feasibility, not compiler generality. The proposed backend must reproduce the placement, buffering and barrier logic that these examples spell out by hand.
- Llama's "on-chip token feedback" is a strong precedent for keeping a control dependency (the next token) on the array, which is the same class of problem as a training loop's parameter update barrier.

### Gaps
- No public description of how `resnet`/`mobilenet` lay out intermediate tensors between blocks, how many program loads they use, or what their measured switch overhead is. **Unverified.**
- No source states whether these examples fit within a 16 KB per-core program memory limit, or what the actual NPU2 per-core code limit is. **Unverified.**
- Riallto's current status on NPU2 (XDNA2) is unclear; the ARIES comparison is against Ryzen AI NPU generally, not necessarily XDNA2.

---

## Versal AIE research: monolithic versus specialized accelerators

### Takeaway
The Versal line of work converges on one conclusion: a single monolithic matmul accelerator wastes most of the array on small layers, so composing several differently sized accelerators and scheduling layers across them pays when the model mixes large and small matmuls (BERT, ViT) but not when it is dominated by large ones (NCF, MLP). The gains are large (5.29x BERT, 32.51x ViT for CHARM) and come from matching accelerator shape to layer shape, not from reconfiguration. Later work (MaxEVA, EA4RCA, WideSA, AIE4ML) instead raises single-design efficiency and keeps the whole model on-chip, which is a different answer to the same problem.

### Cited Findings
- CHARM (FPGA '23, Feb 2023): on a monolithic accelerator, "some small BERT MM layers achieved less than 5% of the theoretical peak"; the monolithic design's efficiency falls from 2.8 TFLOPs at large square sizes to 0.41 GFLOPs at size 64 because small tiles are padded to the native tile — [CHARM, arXiv 2301.02359](https://ar5iv.labs.arxiv.org/html/2301.02359)
- CHARM BERT breakdown: kernels 0-5 are 92% of MM operations but 12% of accelerator time; "Kernels 6-7 consume 8% of the total operations but take 88% of the total MM acc time" — [CHARM](https://ar5iv.labs.arxiv.org/html/2301.02359)
- CHARM design: the AIE array is split into one partition per accelerator, sized by design-space search; a host-side runtime scheduler dispatches ready layers to idle accelerators in FIFO order from the dependency graph — [CHARM](https://ar5iv.labs.arxiv.org/html/2301.02359)
- CHARM best BERT design uses two diverse accelerators: 256 AIEs (64%) and 32 AIEs (8%), 288 of 400 total (72%) — [CHARM](https://ar5iv.labs.arxiv.org/html/2301.02359)
- CHARM results (VCK190, fp32, Vitis 2021.1): BERT 276.8 -> 1464.2 GFLOPS (5.29x) and 7.48 -> 35.98 GFLOPS/W (4.81x); ViT 49.5 -> 1609.0 GFLOPS (32.51x); NCF and MLP 1.00x. Two diverse accelerators are best for BERT/ViT; one is best for NCF/MLP; eight duplicates are worst "because of insufficient data reuse for each acc" — [CHARM](https://ar5iv.labs.arxiv.org/html/2301.02359)
- CHARM latency trade-off: a single specialized accelerator suits fine-grained tasks; multiple accelerators need coarse-grained tasks to keep pipelines full — [CHARM](https://ar5iv.labs.arxiv.org/html/2301.02359)
- CHARM future-hardware study: when AIEs, on-chip storage and off-chip bandwidth all scale 4x, four diverse accelerators are best; scaling AIEs alone gives little gain — [CHARM](https://ar5iv.labs.arxiv.org/html/2301.02359)
- CHARM does not report reconfiguration overhead and does not explain how tensor layouts are converted between its accelerators; each accelerator has its own DMA and double-buffered on-chip LHS/RHS/output buffers — [CHARM](https://ar5iv.labs.arxiv.org/html/2301.02359)
- CHARM 2.0 is the journal extension: "Composing Heterogeneous Accelerators for Deep Learning on Versal ACAP Architecture," ACM TRETS, August 2024, DOI 10.1145/3686163 — [ACM DOI](https://api.crossref.org/works/10.1145%2F3686163); [NSF PAR record](https://par.nsf.gov/biblio/10544221)
- MaxEVA (ICFPT 2023): up to 5.44 TFLOPs fp32 and 77.01 TOPs int8 on VC1902, "2.19x higher throughput and 20.4% higher energy efficiency compared to CHARM." Its numbers are AIE-only and assume input data already in the PL — [MaxEVA, arXiv 2311.04980](https://arxiv.org/abs/2311.04980v2); [GAMA paper for the caveat](https://arxiv.org/html/2504.09688v3)
- EA4RCA (arXiv Jul 2024): regular communication-avoiding AIE design; MM accelerator reaches about 3,421 GOPS and 81.2 GOPS/W, roughly 1.05x and 1.30x CHARM — [EA4RCA, arXiv 2407.05621](https://arxiv.org/pdf/2407.05621)
- WideSA (arXiv Jan 2024 / IEEE 2024): polyhedral space-time mapping for uniform recurrences on Versal; auto-generates AIE kernels, PL bitstreams and host code; matmul about 4.15 TOPS at 250 MHz PL / 1.25 GHz AIE, ~1.11x prior SOTA; keeps AIE utilization above 95% for matmul and matches CHARM's efficiency — [WideSA, arXiv 2401.16792](https://ar5iv.labs.arxiv.org/html/2401.16792)
- ARIES (FPGA 2025, Best Paper nominee): MLIR-based flow that assigns kernels to separate AIE cores and accounts for FPGA-side bottlenecks; GEMM on VCK190 reaches 4.92 TFLOPS fp32, 15.86 TOPS int16, 45.94 TOPS int8, which is 1.17x, 1.59x, 1.47x over CHARM — [ARIES, FPGA 2025](https://www.csl.cornell.edu/~zhiruz/pdfs/aries-fpga2025.pdf); [GitHub](https://github.com/arc-research-lab/Aries)
- AIE4ML (arXiv Dec 2025): compiles a whole quantized model into a per-model AIE design, chains layers through memory tiles, keeps all layers on-chip with no PL involvement, and reports 113.4 TOPS on a 7-layer 512x512 INT8 MLP, with 97.3% scaling efficiency versus a single kernel using up to 296 of 304 tiles; it states that CHARM, AutoMM and ARIES "rely on PL-side orchestration for multi-layer execution" — [AIE4ML, arXiv 2512.15946](https://arxiv.org/html/2512.15946v2)

### Inferences
- The Versal evidence supports the proposed design's premise only partially. CHARM's gain comes from running several *diverse, concurrently resident* accelerators on different layers, not from one program with sequential stages. The proposed design is closer to AIE4ML: one per-model generated design, layers chained on-chip.
- CHARM's 88%-of-time-on-8%-of-ops result is the strongest quantitative argument that layer shape heterogeneity, not launch overhead, is the first-order problem on a fixed-shape engine. An XDNA2 training backend that uses one generic engine per op type will hit the same padding waste on small layers.
- AIE4ML's 97% scaling efficiency with a 7-layer MLP chained through memory tiles is direct evidence that sequential multi-layer chaining on one array does not inherently cost much, provided the tile shapes and placements are chosen together.
- MaxEVA/EA4RCA/WideSA show that a highly tuned single design can match or beat composed designs on pure GEMM throughput. For training, where one GEMM shape recurs, tuning the engine may matter more than composing many accelerators.
- The absence of layout-conversion accounting in CHARM means its 5.29x is an upper bound that excludes the cost the proposed prologue/epilogue fragments are meant to pay.

### Gaps
- CHARM 2.0's extended results could not be retrieved; only the metadata and the 2023 paper's results are cited. **Unverified** what CHARM 2.0 adds beyond the TRETS version of the 2023 work.
- No retrieved source gives a measured cost of switching between accelerator partitions or of layout conversion between CHARM accelerators.
- AutoMM was named in secondary sources as a composed-accelerator framework but no primary source was retrieved. **Unverified.**
- "SSR (spatial sequential hybrid)" was not found under that name. WideSA is spatial-mapping work, not a spatial/sequential hybrid. **Unverified** that such a paper exists as described.

---

## Rösti and Franz (2025): training GPT-2 on the Ryzen AI NPU with IRON

### Takeaway
The paper offloads only GEMMs (forward and backward) of GPT-2 124M, one blocking host call per GEMM, and keeps everything else on the CPU. It does not fuse layers, does not chain GEMMs on the NPU, and still gets 3.1x forward / 2.8x backward GEMM speedup and 1.7x end-to-end on mains power. Its own recommendations are to move the whole pipeline onto the NPU, use zero-copy buffers, and eliminate CPU transposes. Reconfiguration is minimized by keeping one tile size (64x64x32) across all GEMM shapes.

### Cited Findings
- Venue/source: "Unlocking the AMD Neural Processing Unit for ML Training on the Client Using Bare-Metal-Programming Tools," André Rösti and Michael Franz, UC Irvine, arXiv 2504.03083, April 2025 — [arXiv](https://arxiv.org/html/2504.03083v1)
- Offload scope: "We therefore choose to offload this operation onto the NPU" refers to GEMMs; the implementation "still executes all but the most intensive operations on the CPU," including input copies into XRT buffers, transposes (weights column-major, activations row-major), and result copies — [arXiv 2504.03083](https://arxiv.org/html/2504.03083v1)
- Design choice: the authors explicitly rejected a full end-to-end NPU dataflow design and went layer-by-layer so parts of the model could be offloaded incrementally — [arXiv 2504.03083](https://arxiv.org/html/2504.03083v1)
- Artifacts: a `final.xclbin` holds the static core and switch configuration; a separate `insts.txt` holds runtime reconfiguration instructions. AI Engine program memories and L1/L2 switch boxes are configured once at init; per-size instruction streams and XRT buffers are kept in a hash map keyed by problem size — [arXiv 2504.03083](https://arxiv.org/html/2504.03083v1)
- Reconfiguration: the minimal-reconfiguration approach is "on average, 3.5x faster than reconfiguring the whole array" on first use of a new GEMM size; runtimes match after the first iteration. Absolute times are not given — [arXiv 2504.03083](https://arxiv.org/html/2504.03083v1)
- Layout handling: CPU-side preparation is "also a significant contributor." Transposes are parallelized across CPU cores. A DMA-based transpose was rejected because it would reconfigure nearly all DMAs, which the authors call "impractically slow" — [arXiv 2504.03083](https://arxiv.org/html/2504.03083v1)
- Dispatch: Fig. 7's sync steps are "unavoidable dispatch overheads incurred by the XDNA driver synchronizing CPU buffers with the NPU." No absolute dispatch latency is stated in the text — [arXiv 2504.03083](https://arxiv.org/html/2504.03083v1)
- Partition: a 4x4 partition "for simplicity and regularity," because only four of the five columns have shim cores for direct memory access. Theoretical peak about 256 GFLOP/s per core and about 4 TFLOP/s bf16 for the 4x4 partition — [arXiv 2504.03083](https://arxiv.org/html/2504.03083v1)
- Memory: 64 KB of local memory per compute core and 512 KB per memory core. The paper does not mention a 16 KB code-memory limit — [arXiv 2504.03083](https://arxiv.org/html/2504.03083v1)
- Results: GEMM average about 3.1x forward and 2.8x backward; largest 4.2x at 256x50304x768, smallest 1.8x at 256x768x2304; end-to-end 1.7x on mains and 1.2x on battery; energy efficiency 1.4x. Numerics: bf16 with fp32 accumulation, mean relative divergence below 0.06% — [arXiv 2504.03083](https://arxiv.org/html/2504.03083v1)
- Recommendations: use a bare-metal toolchain; move the full computation pipeline onto the NPU to remove CPU-NPU-CPU round trips; use zero-copy shared buffers; eliminate CPU transposes by rewriting llm.c row-major; keep tile sizes uniform across GEMMs to minimize reconfiguration; tailor the design to the application — [arXiv 2504.03083](https://arxiv.org/html/2504.03083v1)

### Inferences
- The measured end-to-end gain (1.7x) is far below the per-GEMM gain (3.1x) because dispatch, copies and transposes remain on the host. This is the strongest published evidence that host-side orchestration, not NPU arithmetic, limits a layer-by-layer training offload.
- The paper's `insts.txt` plus `final.xclbin` split is the concrete form of "one overlay, per-problem instruction stream" that the production stack hides. It also shows the instruction stream is keyed by problem size, so a network with many shapes needs either many streams or a switch.
- The 3.5x reconfiguration saving from minimal reconfiguration shows that array switching is expensive enough to matter, but the paper gives no absolute number. The proposed 2.5-2.6 ms figure is **not** confirmed by this paper.
- The authors' own recommendation to move the whole pipeline onto the NPU is a direct endorsement of the proposed multi-stage program direction, but they did not implement it.
- For XDNA2 training, the layer-by-layer result sets a floor: a multi-stage program must beat 1.7x end-to-end while adding the backward pass's layout and reduction requirements, which the paper did not attempt on-device.

### Gaps
- No absolute dispatch, reconfiguration, or copy times in the text; they appear only in charts (Figs. 6-8), which were not extracted.
- The paper does not state how many xclbin files its own design uses, nor whether one xclbin holds all GEMM variants.
- The 16 KB per-core code memory limit and the ~2.6 ms program-switch cost are **unverified** by this source; the paper reports 64 KB data memory per core and 512 KB per memory tile, and says nothing about code memory size.
- The target is Phoenix XDNA (NPU1), not Strix Point XDNA2; numbers may not transfer.

---

## Layer fusion and inter-layer layout planning on spatial/dataflow accelerators

### Takeaway
The dataflow-accelerator literature has a mature body of work on fusing consecutive layers and planning layouts across them. Tangram (ASPLOS 2019) established inter-layer pipelining with buffer sharing and reports 2x performance and 45% energy improvement. Later work (LoopTree 2024, Stream 2025, HW-Flow-Fusion 2022, DNNFuser 2022) formalizes the fused-layer design space and the mapping search. The consistent finding is that keeping intermediates on-chip and choosing tile shapes for the producer-consumer pair is what pays; no retrieved work specifically targets AIE layout propagation.

### Cited Findings
- Tangram (ASPLOS 2019): introduces a buffer-sharing dataflow that turns distributed buffers into an idealized shared buffer, plus an alternate layer loop ordering that forwards intermediate data more finely between layers; extends inter-layer pipelining to DAG-structured networks; reports about 2x performance and 45% lower energy across a range of networks — [Tangram, ASPLOS 2019](https://web.stanford.edu/~kozyraki/publication/2019-tangram-asplos)
- LoopTree (arXiv 2024): maps the fused-layer dataflow design space, trading on-chip buffer capacity, off-chip transfers and recomputation; mappings describe how operations and data are tiled and scheduled to buffers and compute units — [LoopTree, arXiv 2409.13625](https://arxiv.org/html/2409.13625v4)
- Stream (IEEE Transactions on Computers, 2025): design-space exploration for layer-fused DNNs on heterogeneous dataflow accelerators, targeting multi-core and chiplet designs; reports up to 2.2x lower energy-delay product; open source — [Stream, arXiv 2212.10612](https://arxiv.org/html/2212.10612v2)
- HW-Flow-Fusion (Electronics, 2022): an inter-layer scheduling framework for spatial-array CNN accelerators that exploits data reuse between consecutive layers; the inter-layer model is an extension that can be integrated into existing dataflow mappers, not a replacement search — [HW-Flow-Fusion, Electronics 11(18):2933](https://www.mdpi.com/2079-9292/11/18/2933)
- DNNFuser (2022): argues conventional mappers assume layer-by-layer execution; proposes a one-shot transformer-based mapper for the layer-fusion space — [DNNFuser, arXiv 2201.11218](https://ar5iv.labs.arxiv.org/html/2201.11218)
- The 2026 Politecnico di Milano thesis on the fused-layer design space identifies cascading inter-layer dependencies as what makes the search space large — [thesis PDF](https://www.politesi.polimi.it/retrieve/0748f443-8022-4bec-8fc6-ddaef22e7370/2026_03_Curro_Tesi.pdf)
- On AIE specifically, AIE4ML's memory-tile approach is the layout mechanism: memory-tile DMAs "reorder activations into the MxK and KxN blocks expected by `aie::mmul`, so kernels don't need the global tensor layout"; independent read and write tilers allow re-tiling between layers (a layer writes {Mi, Ni} tiles while the next reads {Mi+1, Ki+1}); "the DMA injects zeros when accessing data outside the defined buffer boundaries"; a Packing pass reorganizes weights and biases into tiled, aligned layouts — [AIE4ML, arXiv 2512.15946](https://arxiv.org/html/2512.15946v2)
- AIE4ML's placement uses branch-and-bound to minimize a cost that penalizes column offsets between layers, row offsets, and high occupied rows, "typically requiring only a few seconds" — [AIE4ML, arXiv 2512.15946](https://arxiv.org/html/2512.15946v2)

### Inferences
- The fused-layer literature's core lever is exactly the proposed prologue/epilogue: choose the producer's output tiling and the consumer's input tiling so the intermediate never leaves the array. AIE4ML shows this is implementable on AIE with memory tiles and DMA reordering, without a global layout conversion kernel.
- AIE4ML's penalty on "column offsets between layers" is evidence that on AIE the placement cost of a layout-compatible chain is real and searchable. A training backend's compiler can use the same cost model when partitioning stages into programs.
- Tangram's 45% energy reduction suggests the payoff for removing inter-layer round trips is large enough to justify the prologue/epilogue code, provided the fragments fit in code memory.
- No retrieved work plans layouts for the *backward* pass or for parameter-gradient reductions, so the training-specific layout problem is largely open.
- "SET" was not found as a layer-fusion accelerator paper. **Unverified.**

### Gaps
- No retrieved paper applies fused-layer layout planning to AIE/XDNA specifically, other than AIE4ML's per-model placement. **Unverified** whether a published Tangram-style analysis exists for XDNA2.
- No source gives the area/code-size cost of prologue/epilogue fragments on AIE, which is the constraint the proposed design cares about.
- Tangram, Stream, HW-Flow-Fusion and DNNFuser all target inference; no training-specific fused-layer study was found.

---

## Cross-cutting synthesis for the proposed XDNA2 design

### Takeaway
Every stack that kept the whole model on the array (AIE4ML, mlir-aie whole-model examples) reports large gains over per-layer host orchestration. Every stack that stayed per-layer (Rösti, production ONNX EP, IREE dispatches) pays host copies, transposes and dispatch overhead that cap end-to-end gain well below per-kernel gain. The monolithic-versus-many-accelerators question is a different axis: CHARM shows shape diversity matters within a model, while MaxEVA/EA4RCA/WideSA show a single tuned engine can win on uniform GEMM.

### Cited Findings
- Per-layer offload capped end-to-end at 1.7x while GEMMs were 3.1x faster — [Rösti and Franz, arXiv 2504.03083](https://arxiv.org/html/2504.03083v1)
- Fusing a chain into one kernel: 834 us -> 373 us (2.24x) for a LLaMA 2 attention block — [MLIR-AIR, arXiv 2510.14871](https://arxiv.org/pdf/2510.14871)
- Whole-model on-chip chaining with 97% scaling efficiency on a 7-layer MLP — [AIE4ML, arXiv 2512.15946](https://arxiv.org/html/2512.15946v2)
- Multi-layer, multi-column whole-model examples already exist in mlir-aie for NPU2 (MobileNet 4x8, Llama 16 layers, YOLO26n whole graph) — [Xilinx/mlir-aie](https://github.com/Xilinx/mlir-aie/tree/main/programming_examples/ml)
- Small layers on a monolithic accelerator can run below 5% of peak, and 8% of ops can take 88% of time — [CHARM, arXiv 2301.02359](https://ar5iv.labs.arxiv.org/html/2301.02359)

### Inferences
- The proposed design sits at the intersection that the evidence favors: few programs, many stages, layouts chosen at graph-compile time, and no host round trip between dependent stages. Its novel part relative to published work is the explicit program-switch cost model and the 16 KB code-memory constraint; no retrieved source quantifies either for XDNA2.
- Two design risks follow from the evidence. First, the barrier between stages may cost more than the fused-layer streaming that AIE4ML and Tangram exploit; consider streaming as a later optimization. Second, a fixed generic engine per op type will hit CHARM's padding inefficiency on small layers, so engine variants (tile shapes) should be selectable per stage even within one program.
- Priority: verify the actual per-core code memory and program-switch time on the target XDNA2 part before fixing the program-partitioning policy, because both numbers drive every boundary decision.

### Gaps
- No retrieved source gives XDNA2-specific numbers for per-core code memory, program load time, or dispatch latency. **Unverified.**
- No retrieved source describes a production compiler that partitions a network into a small number of multi-stage NPU programs with explicit inter-stage barriers on any AMD NPU.
