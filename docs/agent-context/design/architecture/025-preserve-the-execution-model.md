### Preserve the execution model

- A stage is an engine with optional compatible prologue and epilogue fragments. For each chunk: read -> prologue -> engine -> epilogue -> write. Do not turn an attached fragment into a separate full-tensor pass without a real dependency or resource reason.
- Dependent stages have a full barrier. Sharing one program does not require overlapping their execution or running them on separate cores.
- A program is code plus its static hardware configuration, not a forward, backward, dW or optimizer pipeline. It may contain stages from any of those regions of the step.
- Max and sum already execute as distinct computations in their own stages within the shared conv design. Extract their declarations and reuse their working loops and kernels. Do not replace them with new implementations just to rename them engines.
- Preserve data-driven configuration: convolution tap tables, reduction modes, shapes and scalar parameters. Engine modules are reusable computations, not hand-written programs per network or loss.
- Producers write layouts their consumers can read. Keep tensors and optimizer state on the NPU across stages and program switches. No CPU pack/unpack between engines inside a program.

