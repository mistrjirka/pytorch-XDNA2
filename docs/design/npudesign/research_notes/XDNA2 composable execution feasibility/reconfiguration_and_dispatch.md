# Runtime reconfiguration and host dispatch overhead on AMD XDNA2 (npu2)

Scope note: facts below are from public sources dated 2024-2026. Items marked local come from `/home/jirka/Dokumenty/npudesign/research_notes/XDNA2 composable execution feasibility/local_baseline.md`. Anything not directly sourced is marked unverified.

## Q1. Does mlir-aie support reloading core programs or switching PDIs from inside the runtime sequence on npu2?

### Takeaway
Yes. The full-ELF flow puts a `LOAD_PDI` instruction inside the NPU instruction stream. The build can either let the NPU command processor load the PDI at run time, or expand it at compile time into register writes or control packets. This works on npu2. It is recent and still changing. No published microsecond figure exists for the reconfiguration itself, but the best public figure is about 88 us per run from a configure-once A/B test, and a separate comment reports about 0.47 ms per reload pair.

### Cited Findings
- `aiex.npu.load_pdi` "programs the NPU with a device image" identified by an ID. Address and size are usually written at run time by the driver or host. If a symbol is given, `aiecc.py` maps it to a device name and sets the PDI ID. — [AIEX Dialect reference](https://xilinx.github.io/mlir-aie/AIEXDialect.html)
- The firmware "optimizes out repeated `load_pdi` operations if they refer to the same PDI". To force a reload or device reset, intersperse a load of a different PDI. The documented workaround is an empty `aie.device(npu2) @empty {}` loaded before the main device. — [AIEX Dialect reference](https://xilinx.github.io/mlir-aie/AIEXDialect.html)
- Loading a PDI "resets core state (including lock values)". `aiex.sync_scratchpad_parameters_from_host` must therefore be placed after a manual `load_pdi`, otherwise the parameter values are lost. — [AIEX Dialect reference](https://xilinx.github.io/mlir-aie/AIEXDialect.html)
- Two delivery flows: in the xclbin flow a PDI is named by a kernel name and XRT loads it. In the full-ELF flow "the instruction sequence contains the LOAD_PDI instruction". — [mlir-aie issue #2605](https://github.com/Xilinx/mlir-aie/issues/2605)
- A programming example and benchmark on main (`programming_examples/basic/reconfiguration`, present in main as of Oct 2026) implements five ways to reconfigure one npu2 device image: `separate-dispatch` (one host dispatch per xclbin), `load-pdi` (one full-ELF dispatch, command processor loads and parses each PDI), `expand-load-pdis` (PDI expanded into register writes at compile time), `expand-load-pdis-teardown` (same, but each configuration reverses its own writes), and `control-packets` (PDI expanded into control packets at compile time). — [reconfiguration README](https://github.com/Xilinx/mlir-aie/blob/main/programming_examples/basic/reconfiguration/README.md), [PR #3395](https://github.com/Xilinx/mlir-aie/pull/3395)
- The benchmark is parameterized by array shape, core program-memory padding (via `event(0)` instructions), switchbox padding, `--reconfigs` (number of configure-and-run operations per full-ELF dispatch), warmup, and iterations. It prints critical-section times and can emit CSV. The README publishes no numeric results. — [reconfiguration README](https://github.com/Xilinx/mlir-aie/blob/main/programming_examples/basic/reconfiguration/README.md)
- Review caveat on that benchmark: a reviewer warned that measured `load_pdi` iterations may not actually reconfigure the array each time, so the numbers must be checked. The PR page has no results table. — [PR #3395](https://github.com/Xilinx/mlir-aie/pull/3395)
- Configure-once A/B on npu2: a full ELF built with `--expand-load-pdis` "resets and reconfigures the array on every run, even when it only ever loads one design". The author reports 147 us per run without the change and 59 us per run with it, for the `loadpdi` design. He does not describe the measurement setup. — [PR #3867](https://github.com/Xilinx/mlir-aie/pull/3867)
- `--configure-once` leaves a single-device `load_pdi` unexpanded, so the firmware configures on the first run and skips later runs. It is off by default because "cores are then not reset between runs". It is incompatible with `--load-pdi-to-ctrl-pkt`. The PR was closed and the change moved to `amd/IRON#241` (shown merged). — [PR #3867](https://github.com/Xilinx/mlir-aie/pull/3867), [amd/IRON #241](https://github.com/amd/IRON/pull/241)
- Control-packet reconfiguration is a newer path, still landing in Oct 2026. Plan in issue #3928: a control overlay takes each column's control channel from free shim MM2S channels, and the PDI is expanded into control packets (register, block, and masked writes). Flags include `--ctrlpkt-auto-packetize`, `--ctrlpkt-adaptive-pin`, `--ctrlpkt-reorder-by-tile`, `--ctrlpkt-chain-bds`, `--ctrlpkt-parallel-shims`, `--ctrlpkt-gated-enable`, `--ctrlpkt-multicast-span`. — [issue #3928](https://github.com/Xilinx/mlir-aie/issues/3928)
- Teardown/init model: `--reconfig-teardown` makes each configuration reverse the switch routes and DMA channels it set, so only the first configuration needs a reset. `--reconfig-init-entry` moves the single reset into an argument-free `reconfig_init` entry, run once per hardware context. The XRT host runtime reruns `reconfig_init` on each new hw_context. — [issue #3928](https://github.com/Xilinx/mlir-aie/issues/3928), [PR #3934](https://github.com/Xilinx/mlir-aie/pull/3934)
- npu2-specific bug and fix: a control packet's words wrap within one 16-byte line on npu2, so a block write that does not start on a line boundary can silently write some words to the wrong address. `aie-legalize-ctrl-packet` now splits packets at line edges. — [PR #3937](https://github.com/Xilinx/mlir-aie/issues/3928) (see also [PR #3935](https://github.com/Xilinx/mlir-aie/pull/3935))
- External-PDI limitation: when a PDI is referenced only by id/size/address, the compiler cannot see its static buffer descriptors, so runtime BD IDs can collide. The only workaround today is an explicit `bd_id` on every later runtime BD. — [issue #3906](https://github.com/Xilinx/mlir-aie/issues/3906)
- Control-packet overlay routes must match across devices that share the overlay, and data may occupy shim channels the overlay assumed free. — [issue #3837](https://github.com/Xilinx/mlir-aie/issues/3837), [PR #3935](https://github.com/Xilinx/mlir-aie/pull/3935)

### Inferences
- Subtracting the configure-once figures gives roughly 88 us of per-run reconfiguration cost for that design (147 - 59). This is an inference, not a stated value. The author did not isolate the components.
- If that 88 us figure holds, an in-stream PDI reload costs the same order as a host dispatch (local: 0.1-0.2 ms per dispatch). A reload is therefore not a win when the alternative is another dispatch of the same hw_context. It is a win only when the alternative is a hw_context switch (local: about 2.6 ms), or when it removes host pack/unpack and host round trips between stages.
- A PDI reload resets core state and locks. Code that relies on persistent scratchpad parameters or RTP values must rewrite them after every reload, which adds host or stream writes. The `--configure-once` trade-off (no core reset) is not compatible with repeated reconfiguration.
- The compile-time expansion paths (`expand-load-pdis`, control packets) exist because command-processor PDI parsing is slow relative to a raw register/control stream. That suggests the runtime `load-pdi` mode carries fixed per-PDI work that the other modes remove.

### Gaps
- No official or benchmarked microsecond figure for one `load_pdi` on npu2 was found. The 147/59 us pair is from one unmerged PR with no setup description, and the benchmark that would measure it publishes no results.
- No source states the size of a configuration stream for a 16 KB core program, so cost per reload of one core versus a whole array cannot be separated.
- Whether `--configure-once` semantics are now exposed by IRON (`amd/IRON#241` merged) is unverified from the public PR text.

## Q2. Can several runtime sequences be concatenated into one instruction stream (several stages per dispatch)?

### Takeaway
Yes at the full-ELF level. The reconfiguration example composes several `DeviceConfiguration` scopes plus a coordinator runtime into one full-ELF dispatch and runs N configure-and-run operations inside it. Inside a single IRON JIT design, however, one design emits one runtime sequence. Concatenation today is done by the coordinator/composition layer, not by freely appending runtime sequences.

### Cited Findings
- The reconfiguration example's full-ELF paths "compose both configurations and add a coordinator runtime. The coordinator enters each `configure()` scope and calls the worker runtime." `--reconfigs N` sets the number of configure-and-run operations per full-ELF dispatch. — [reconfiguration README](https://github.com/Xilinx/mlir-aie/blob/main/programming_examples/basic/reconfiguration/README.md)
- "Full-ELF output contains one instruction sequence per sequence, and the host chooses the order to run them." `reconfig_init` is an optional argument-free entry. — [issue #3928](https://github.com/Xilinx/mlir-aie/issues/3928)
- Current IRON limit: a JIT-compiled design "can't yet emit more than one runtime sequence. The `iron.Program` interface takes one device and one runtime". — [PR #3624](https://github.com/Xilinx/mlir-aie/pull/3624)
- Runtime-scalar dispatch exists as a separate path: a runtime sequence can take scalars for loop bounds and DMA sizes. `aie-opt` plus `aie-translate --aie-npu-to-cpp` emits C++ that rebuilds the instruction stream from runtime scalars. The static `--get-npu-insts` emitter needs compile-time constants. — [PR #3624](https://github.com/Xilinx/mlir-aie/pull/3624), [amd/IRON #225](https://github.com/amd/IRON/pull/225)
- A scalar argument "is folded into the generated instruction stream per call and is never passed to the kernel". — [PR #3917](https://github.com/Xilinx/mlir-aie/pull/3917)
- IRON Runtime Parameters (RTP) are set and propagated to workers at runtime. — [IRON / MLIR-AIE docs](https://xilinx.github.io/mlir-aie/dev/)
- The `expand-load-pdis` full-ELF mode runs N configurations in one dispatch, and the teardown variant reverses writes between configurations instead of resetting. This is an explicit multi-stage single-dispatch mechanism. — [reconfiguration README](https://github.com/Xilinx/mlir-aie/blob/main/programming_examples/basic/reconfiguration/README.md)
- Compile-time expansion can be expensive on large designs: one report cut `aie-expand-load-pdi` compile time from 10.5 s to 1.05 s over 920 reloads. (Compile time only, not device time.) — [PR #3918](https://github.com/Xilinx/mlir-aie/pull/3918)

### Inferences
- The practical pattern for several stages per dispatch is: build one full ELF that holds every stage's PDI or expanded configuration, one coordinator runtime that sequences the configure/run scopes, and one host dispatch. This matches the requirement of no host pack/unpack between stages if each stage's data layout is consumed directly by the next.
- Barriers and RTP writes between stages are expressible in the instruction stream (the example uses `configure()` scopes and the runtime calls), but the public docs do not show an explicit `dma_await_task`/task-group barrier in a concatenated multi-stage sequence. Treat the exact barrier primitive as unverified.
- Because `load_pdi` resets cores and locks, a multi-stage stream that uses RTP or scratchpad parameters must rewrite them after each reload. A control-packet or expanded-register path with teardown avoids the reset and may be cheaper for back-to-back stages.

### Gaps
- No public example was found of concatenating two independent IRON `runtime` sequences with explicit `npu_rtp_write` and DMA barriers into one dispatch. The closest public evidence is the coordinator/composition pattern in PR #3395.
- `npu_rtp_write`, `dma_await_task`, and task-group barrier semantics on npu2 were not found in public docs. They are likely in IRON source or local usage, not in indexed documentation.
- No measured end-to-end cost for N stages per dispatch was published.

## Q3. XRT dispatch overhead reduction on amdxdna: runlist, command chaining, queueing, measured latency

### Takeaway
XRT exposes `xrt::runlist`, which submits many kernel runs with one `execute()` and one `wait()`, explicitly for graph-mode ML on the NPU. The amdxdna driver always submits commands in chained form because preemption requires it. Measured host submit or dispatch cost is roughly 50-100 us per run in third-party reports, consistent with the local 0.1-0.2 ms. No official AMD number was found.

### Cited Findings
- `xrt::runlist` chains "multiple kernel runs of the same or different kernels" and executes them with "a single submission, `xrt::runlist::execute()`, and a single wait, `xrt::runlist::wait()`". The docs state this "enables efficient graph mode execution for ML models running on NPU". — [XRT Native APIs](https://xilinx.github.io/XRT/master/html/xrt_native_apis.html)
- Runlist construction requires a hw_context. Runs are added to the list and the whole list is submitted once. A default-constructed runlist is only valid for assignment. — [XRT Native APIs](https://xilinx.github.io/XRT/master/html/xrt_native_apis.html)
- amdxdna now always submits in chained format because "preempt commands are only supported when submitted as chained commands". — [LKML patch, Feb 2026](https://ratatoskr.run/lkml/2026/02/3404323/t)
- Chain handling has had several fixes: wrong error code for a failed chain command, error payload always written at the first command, command count read from a writable userspace buffer, and a BO reference leak in the chained-buffer error path. These indicate chaining is the active submission path. — [Feb 2026 patch](https://ratatoskr.run/lkml/2026/02/3404323/t), [Aug 2026 patch](https://ratatoskr.run/dri-devel/2026/08/17436036/t)
- NPU3/AIE4 moves to kernel-mode submission as the default, replacing userspace doorbell mapping. This is NPU3-only and does not establish npu2 behavior. — [Phoronix, 2026](https://www.phoronix.com/news/AMDXDNA-NPU3-Enhancements)
- Third-party npu2 measurement (Strix Halo, XDNA2, dotLLM issue): fixed overhead per call is roughly 80-100 us, about one third of a 2-bit GEMV. — [dotLLM issue #1285](https://github.com/jamesburton/dotLLM/issues/1285)
- Third-party Windows XDNA2 runtime: one dispatch showed about 54.5 us host submit overhead against about 4889.8 us NPU wait. The author concluded host submit was not the next bottleneck for that workload. — [xdna2 repo](https://github.com/GaTmaNnes/xdna2-)
- xdna-engine (XDNA2, Rust): Qwen3-0.6B decode improved from 74.6 to 54.8 ms/token when configure calls per token fell from 366 to 170 (designs 14 to 8). This shows dispatch count is a real cost, not a per-submit latency. — [xdna-engine](https://github.com/atassis/xdna-engine)
- A Debian build-guide test reports 64 us/iter on a Ryzen AI HX 370, but that is a whole test loop, not isolated submission overhead. — [build guide](https://gist.github.com/RobertoMaurizzi/8613dd0aae85877ab4f1ba391ca7c26a)
- HeteroMosaic (MICRO 2026): the NPU "blocks the host until each submission completes", unlike the iGPU async stream model. The framework uses host-side event signaling to order work. A third-party review says its scheduling coalesces work to avoid NPU datapath reconfiguration. — [HeteroMosaic](https://arxiv.org/html/2607.12839v2)
- Local baseline: about 0.1-0.2 ms fixed per host dispatch of the same xclbin. — local, `local_baseline.md`

### Inferences
- A runlist removes per-run host submit and wait calls but does not remove per-run NPU-side start or command processing. It should help most when many small runs use the same hw_context and the host is the bottleneck.
- The local dispatch cost (100-200 us) sits above the third-party 50-100 us range. Part of the local cost is likely pack/unpack and sync, not the XRT call itself. The local trace already separates NPU wait from host pack, so this can be checked directly.
- Because the driver requires chained commands for preemption, batching runs into a runlist is compatible with preemption but does not by itself reduce context-switch cost.
- If the NPU blocks the host per submission, overlapping host work with NPU work requires either a runlist or a separate thread. This matters for the training loop, where host ops between stages are currently about two thirds of step time.

### Gaps
- No official AMD/XRT figure for per-dispatch latency on amdxdna npu2 was found.
- No public measurement of `xrt::runlist` speedup over separate `xrt::run` calls on npu2 was found.
- No source documents user-mode queues or a public "hwq" API for amdxdna. Whether userspace doorbells are used on npu2 (versus NPU3 kernel-mode submission) is unverified.
- Queue depth limits and their effect on runlist size are not documented publicly. Local baseline gives task queue depth 4 per tile.

## Q4. Firmware and driver behavior for temporal sharing: hw_context columns, switch cost, preemption

### Takeaway
amdxdna has hardware contexts with priority, preemption (firmware-gated), and scheduler time-quantum support. Preemption requires chained commands and firmware support. Public sources confirm the mechanisms but give no context-switch latency. The local 2.6 ms switch cost on npu2 is the only concrete number available and is not contradicted by any public source.

### Cited Findings
- The amdxdna kernel driver ships in Linux 6.14 and Ubuntu 25.04. The XRT SHIM library is still required alongside the kernel driver. Mismatched firmware and driver sources are a common cause of command aborts after load. — [amd/xdna-driver](https://github.com/amd/xdna-driver)
- Hardware contexts were added in the 2024 driver series ("accel/amdxdna: Add hardware context"). — [patchew, Jul 2024](https://patchew.org/linux/20240719175128.2257677-1-lizhi.hou@amd.com/20240719175128.2257677-5-lizhi.hou@amd.com/)
- Hardware context priority (Dec 2025): application QoS levels map to firmware priority values. It applies only when firmware reports preemption support, otherwise it falls back to high priority. — [LKML, Dec 2025](https://lkml.org/lkml/2025/12/17/1197)
- Scheduler time quantum (Apr 2026): a firmware property call updates the per-context quota. The public excerpt does not state the quantum value or its effect on switch cost. — [LKML, Apr 2026](https://ratatoskr.run/lkml/2026/04/3513570/t)
- Fix in Linux 6.19.7: "accel/amdxdna: Fix command hang on suspended hardware context". — [6.19.7 changelog](https://www.opennet.ru/kernel/6.19.7.html)
- A long-lived hw_context failed its next runlist with `ERT_CMD_STATE_TIMEOUT` after about 8 s idle in one third-party project, which then created a fresh context per generation. This is anecdotal and the hardware generation is not stated. — [engine PR #62](https://github.com/1bit-MONSTER/engine/pull/62)
- Local baseline: "Firmware >= 6.12 gives every hw_context all columns (temporal sharing only): two xclbins always switch." Measured hw_context switch between xclbins is about 2.6 ms. — local, `local_baseline.md`
- Local baseline: 8 columns x 4 cores, 16 KB program memory per core, memtile per column, shim 16 BDs per tile, task queue depth 4. — local, `local_baseline.md`

### Inferences
- If firmware >= 6.12 grants all columns to every hw_context, spatial partitioning between two xclbins is impossible. Any second xclbin forces a temporal switch. That makes in-stream PDI reconfiguration the only way to change core programs without paying the full switch.
- The 2.6 ms local switch is about 13-26 times a 0.1-0.2 ms host dispatch. Replacing even one switch per step with in-stream reconfiguration (about 0.1-0.5 ms) would save roughly 2 ms per switch.
- Preemption being firmware-gated and chained-command-only means the driver cannot shorten a switch if the firmware does not support it. No public evidence says npu2 firmware supports preemption of a running context; only priority mapping exists.

### Gaps
- No public measured hw_context create, destroy, or switch latency for amdxdna on npu2 was found. The 2.6 ms figure is local and unverified against a public source.
- No public statement on how many hw_contexts npu2 supports concurrently. One third-party report says NPU1 allows 6, with the 7th failing `CREATE_HWCTX` with err=-22, but no URL confirms it and it is NPU1-only.
- No public data on whether npu2 firmware implements actual preemption (as opposed to priority ordering) or how long a preemption takes.
- Column allocation policy per hw_context in firmware >= 6.12 is only known from local observation, not from public docs.

## Overall gaps across all questions
- The one public benchmark that compares all five reconfiguration paths on npu2 publishes no results. Its CSV/plot outputs are the best next source, but they must be generated by running it.
- No source gives the byte size of an npu2 device configuration stream, so per-reload cost cannot be predicted from stream size alone.
- No source documents the task-group or barrier primitives needed for explicit multi-stage streams. Public evidence for concatenation is the coordinator/composition pattern only.
