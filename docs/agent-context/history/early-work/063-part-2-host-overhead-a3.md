### Part 2: host overhead (A3)

- **P7. Execute while recording + capture/replay.** Python/autograd and conv-entry overhead ~40-55 ms per step (conv entry alone ~26 ms, spread over lookups and setup). Replay the recorded schedule when the graph key matches. Group consecutive NPU dispatches into one submission.

