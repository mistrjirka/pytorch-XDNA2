# Composable NPU Execution Architecture

> Design record: the lazy-graph planner and whole-step images implement parts of this proposal. In current usage a chain is a sequence of engines inside one launch; see the [current plan](../../../.pi/plans/main7-streaming-execution/plan.md) for status.

*Design proposal, revised 27 October 2026. This describes the intended execution model, not an implemented or benchmarked system.*

## 1. Core idea

Compile a neural network into **one or more NPU programs**. Ideally, each program contains **multiple engine stages** so that changing programs is infrequent.

Each stage is assembled from three reusable pieces:

```text
                    ONE NPU PROGRAM
┌──────────────────────────────────────────────────────────────┐
│ Stage 1: [Prologue A] -> [Engine A] -> [Epilogue A]          │
│                  Full-stage completion barrier               │
│ Stage 2: [Prologue B] -> [Engine B] -> [Epilogue B]          │
│                  Full-stage completion barrier               │
│ Stage 3: [Prologue C] -> [Engine C] -> [Epilogue C]          │
└──────────────────────────────────────────────────────────────┘
                 Optional NPU program change
┌──────────────────────────────────────────────────────────────┐
│ Stage 4: [Prologue D] -> [Engine D] -> [Epilogue D]          │
│ ...                                                          │
└──────────────────────────────────────────────────────────────┘
```

- **Engine:** performs the main computation, such as convolution or a dense layer.
- **Prologue:** prepares the current input chunk immediately before its engine processes it.
- **Epilogue:** transforms or stores each output chunk immediately after its engine produces it.
- **NPU program:** compiled code containing potentially **many** such stages, not just one engine.

The prologue and epilogue belong to **an individual engine stage**, not to the entire program. An engine-stage boundary is **not** automatically a program boundary.

## 2. Two execution scales

The intended default is **chunk-level processing within a stage, but full-dataset synchronization between dependent stages**.

Suppose stage 1 needs to process 100 KB of data, 10 KB per engine chunk:

```text
NPU program A

STAGE 1
  chunk 1:   prologue 1 -> engine 1 -> epilogue 1
  chunk 2:   prologue 1 -> engine 1 -> epilogue 1
  ...
  chunk 10:  prologue 1 -> engine 1 -> epilogue 1

  BARRIER: all 100 KB and required output work must finish

STAGE 2
  chunk 1:   prologue 2 -> engine 2 -> epilogue 2
  chunk 2:   prologue 2 -> engine 2 -> epilogue 2
  ...

  BARRIER: all stage 2 output must finish

STAGE 3
  ...
```

- The prologue does **not** normally preprocess the entire 100 KB in advance. It handles a chunk as the engine needs that chunk.
- The epilogue does **not** normally wait until the engine finishes all 100 KB. It handles each completed output chunk.
- **Stage 2 usually cannot start when stage 1 finishes only its first chunk.** It waits until stage 1 has produced all required output, including epilogue work.
- The dataset size, chunk size, and output size can differ. The example's 10 × 10 KB division is illustrative.
- Arrows indicate logical processing order, **not** a claim that prologue, engine, and epilogue cannot overlap internally in hardware.

Streaming across stage boundaries may be a future optimization, but it is **not** the default execution model proposed here.

## 3. Reusable code fragments

| Component | Candidate implementations | Purpose |
|---|---|---|
| Engine | Conv 3×3, Conv 11×11, dense, other operators | Main computation |
| Prologue | Read input in a different layout, input transforms | Prepare the next input chunk |
| Epilogue | ReLU, GELU, Leaky ReLU, save output in a different layout | Transform/store the just-produced output chunk |

**These are examples of code fragments, not a mandatory classification of neural-network operations.** An operation can have several possible implementations or placements. A suitable computation could be part of an engine or attached to a prologue/epilogue, depending on correctness, available hardware, and performance.

**Normalization is deliberately undecided.** It appeared with a question mark in the original notes. Some forms may fit into a prologue, while others may be better implemented as their **own engine stage**, especially if they require information across more than one chunk. Do not assume normalization belongs in a prologue.

## 4. Graph-aware compilation (proposed)

The intent is to **assemble and compile the fragments after the neural network graph is known**, rather than prebuilding a separate full program for every layer.

```text
Neural network graph
        |
        v
Choose engine implementations and data-access layouts
        |
        v
Attach prologue/epilogue fragments to each engine stage
        |
        v
Partition stages into one or more NPU programs
        |
        v
Compile the selected fragments together per program
        |
        v
Execute stages with their required synchronization
```

This makes the **whole network graph** available when choosing layouts, fragment variants, and program boundaries. For example, the compiler could avoid an unnecessary intermediate layout conversion if adjacent stages can use a compatible representation.

This is a **proposed compilation strategy**. The exact compilation and code-linking mechanism is not yet specified.

## 5. When is changing NPU programs acceptable?

**Prefer to keep multiple stages in one NPU program.** Switch programs when necessary or when the measured benefit outweighs the switch cost. Two primary cases are envisioned:

### Case A: the program cannot fit all its engines in available memory

The NPU may not have enough memory available for the compiled engine code and associated program resources. The network must then be divided into multiple programs.

Here, *memory for engine/program code* is the intended concern. Limits for intermediate data buffers may also matter, but they are a separate constraint to identify for the actual hardware.

### Case B: execution patterns are incompatible or costly to combine

Different network regions may require sufficiently different data-access layouts or execution patterns that:

1. A prologue or epilogue cannot reconcile them efficiently.
2. Selecting different engine implementations for those patterns is still insufficient or less efficient.
3. Splitting the stages into separate programs becomes necessary **or** saves enough processing time to outweigh the cost of a program change.

This is a **hypothesized optimization case**, not a claim that it commonly occurs. How often it is useful depends on the actual NPU architecture and available engine implementations.

### Cost model

**Working estimate: approximately 2.5 ms per NPU program change.** This is the current design assumption from the notes and subsequent clarification, **not a benchmark documented here**.

For a split that is optional rather than required, use the basic decision rule:

```text
Time saved by using separate program-specific implementations
    > extra program-switch overhead (roughly 2.5 ms per extra switch)
      + any additional transfer or layout-conversion costs
```

The goal is **minimum end-to-end execution time**, not minimum program count at any cost. A program can contain multiple different engine types even when those engines have full-data barriers between them.

Other possible reasons for a program boundary are **not ruled out**. They require the target NPU's constraints and performance data before they can be added as definite rules.

## 6. Execution rules

| Question | Intended answer |
|---|---|
| Can one program contain several engines? | **Yes.** Each has its own prologue and epilogue. |
| Are prologue and epilogue separate NPU programs? | **No, not by design.** They are fragments assembled into an engine stage. |
| Are fragments compiled after the graph is known? | **Proposed: yes.** Graph-aware selection and compilation. |
| Does the prologue process the full input first? | **Usually no.** It prepares the next chunk immediately before engine processing. |
| Does the epilogue run only after the entire engine finishes? | **Usually no.** It processes each output chunk immediately after production. |
| Can engine 2 start after engine 1 produces one chunk? | **Usually no.** It waits for all required output from stage 1. |
| Does moving to the next engine require switching programs? | **No.** Multiple engine stages can execute within one program. |
| When switch programs? | When resource limits force it or a different program makes execution sufficiently faster. |
| Must normalization be a prologue? | **No.** It may deserve a separate engine, depending on its computation. |
