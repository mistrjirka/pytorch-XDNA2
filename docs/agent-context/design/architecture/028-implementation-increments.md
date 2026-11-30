### Implementation increments

1. Extract catalogue, fragment interfaces and the current conv data-path builder without changing execution order, layouts or arithmetic. Keep existing stream entry points working. Establish compiler resource reporting.
2. Port dW and Adam as engine modules. Implement shared resource allocation and program construction, including reuse of compatible FIFOs. Verify small mixed-engine sequences on hardware. A verified incompatibility may produce a split, but no family boundary is hard-coded.
3. Put dW and optimizer stages into the C++ schedule. Add the pure resource-aware partitioner and reasoned boundary report. Route all engine submissions through shared program/cache/replay services.
4. Parallel-prebuild all affected cached keys before regression, with builds in performance mode. Verify existing paths and remove superseded family-specific scheduling/build logic. Do not change design sources during builds or native C++ during regression.
5. Resume head work: average pool and Linear forward/backward, dense dW, then the rows/reduction engine and loss lowering. Add each through the same catalogue and builder. A changed loss selects other supported operations, not a hand-written network-specific program. Complete missing operations as coverage work.

