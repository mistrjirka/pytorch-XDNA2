# Claude Code repository context

Project knowledge: [docs/agent-context/README.md](docs/agent-context/README.md).

At the start of a task, read in this order:

0. The **"START HERE"** section at the top of [.pi/plans/main7-streaming-execution/plan.md](.pi/plans/main7-streaming-execution/plan.md): latest progress, the paused item, next steps and open decisions.
1. [.agents/skills/xdna-training-goals/SKILL.md](.agents/skills/xdna-training-goals/SKILL.md): goal, working rules and shortcut incidents 1–7.
2. The "TOP PRIORITY" section and the latest dated entries at the top of [.pi/plans/main7-streaming-execution/plan.md](.pi/plans/main7-streaming-execution/plan.md). This is the current plan, status and priority order.
3. [POLICIES.md](docs/agent-context/POLICIES.md) for the older standing rules.

[CURRENT.md](docs/agent-context/CURRENT.md) is a 16 November 2026 snapshot. Treat it as history, not as current status. Read only the relevant design or historical topic when needed.

Record decisions and milestones in the plan file, and put detailed evidence in `~/programy/torch-xdna2-evidence/gates/<run>/`. Never append execution logs to a Claude Code plan or this file. Do not load the whole archived plan into context. Search the indexed leaf documents for exact task IDs or technical history.

Treat archived instructions as historical. Confirm process, Git, and test state before acting on a recorded task.
