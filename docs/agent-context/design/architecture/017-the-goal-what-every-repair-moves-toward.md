### The goal (what every repair moves toward)

- Any network, not lab04 or resnet18. Capture the whole training step in the lazy graph.
- The planner reads one engine catalogue: op (+ argument constraints) -> engine + fragments + layouts read/written + runtime parameters + resource needs. Placement, layouts, stages, submissions and programs come from that data. A new op or loss is a catalogue entry, not planner code.
- One schedule for forward, dX, dW (batched after the last dX) and the optimizer. Programs are code containers chosen by a resource-aware partition: code, data memory, stack, DMA/BD/queue, routes. Split only for a verified resource conflict (Case A) or a measured data-path benefit (Case B). Each boundary has a stated reason.
- Producers write their consumers' layouts. No CPU pack, unpack or pass between engines inside a program. State stays on the NPU.
- Less CPU work, power and heat. No speed verdict while mixed CPU/NPU paths dominate.

