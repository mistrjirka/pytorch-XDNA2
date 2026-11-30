## Context

- Goal (unchanged since the master plan, `~/.local/share/claude-swap/sessions/2-jirka.svitil_gmail.com/plans/floofy-percolating-eich.md`): every op lazy, merged into NPU programs, no host pack/unpack, backward on the NPU. Reasons: speed, less CPU work => less power and heat. Defaults must be optimal without env vars. General for other networks, not tuned to lab04.
- Progress: lab04 B64 585 -> ~437 (start of master plan) -> 366-372 ms per step today.
- The goal is still relevant. What stopped being relevant is one route: "one NPU program for everything" (stage 10). The user decided to keep the separate dW program, batched after the last dX.
- Today's profile (scratchpad `tl04.py`, `crit04.py`) shows the goal is not reached: forward pack ~48 ms, unpack + sync ~29 ms, host BN/act backward ~39 ms exposed, Python/conv entry overhead ~40-55 ms, dW wait 43 ms. The NPU is busy ~150 of ~370 ms.
- This plan replaces the master plan's open items with one ordered list. On approval, it is written into the master plan file as the new "Status and remaining work" section. The old sections stay as history (spike results, gotchas).

