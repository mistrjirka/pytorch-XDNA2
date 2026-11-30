## Rules for every step

- Tests short: few shapes, one case each. After any design-source change, parallel-prebuild every cached stream key (`scratchpad/prebuild.py`, ~18 jobs, performance power profile) BEFORE any test, then back to power-saver for timing.
- At most one NPU process at a time. ABBA with >= 2 rounds for decisions.
- Any deviation from this plan: give the reason and its effect on the goal, and ask first.
- Temporary files in the session scratchpad; anything that must survive a reboot in `~/.cache/torch-xdna2/p6_prototype_sources` or the plan file.

