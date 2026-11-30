## Context

- Goal: no CPU pack/unpack/pass between engines (NPU conv, NPU dW, CPU ops), because most of the lab04 step is not NPU time (NPU busy ~150 of 411 ms). Fewer CPU passes => faster, less power and heat. Mechanisms must be general, defaults optimal without env vars.
- P6 (BatchNorm backward fused into the next dX/dW) is parked by the user's decision. It was correct but lab04 got 27 % slower (521 vs 411 ms): in lab04 there was no pack or unpack at that point (the CPU already read and wrote NPU rows in place, 2 syncs), so it only replaced a cheap host pass, while the K32 two-input conv kernel added NPU time on the dX chain.
- Lesson, now the rule for every step: first prove a pack/unpack/sync exists at that point AND is exposed on the critical path, then pick the mechanism. Light ops on one flowing stream with small parameters (activation, BN apply) are adapters (prologue/epilogue). An op that needs a second full tensor is another engine: do not squeeze it into a conv adapter slot.
- Packs come from two sources, both in scope:
  1. Host data between engines (a CPU op's NCHW result, cat, upsample, sums).
  2. NPU -> NPU with an incompatible format: the producer is an NPU conv, the consumer an NPU conv, but the layout does not fit (raw conv rows with border outputs read by a conv without the prologue, multi-block outputs C > 128, narrow 64-channel rows, stride-2 phase order, strips). These need a producer layout the consumer reads directly, or a consumer prologue that accepts it.

