### Part 4: conv core speed

- **P11. L1 re-split decision (user).** 128-row x 64-channel core tile (halves weight bytes per MAC) vs today's layout with prologue/epilogue bricks. Expected conv/dX NPU time -30..-50 %. Ask before starting.
- Window-once conversion (9x fewer conversions): blocked by Peano crashes and 16 KB program memory. Revisit with a newer Peano.
- Memtile overlap split (spike14): only after the kernel drops below the ~9.5 ms data floor.

