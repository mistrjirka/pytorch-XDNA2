### Context

- The user asked for an audit of every implemented part for shortcuts against the goal, and a repair plan that keeps the goal visible.
- Finding: the build side moved toward composable engines (catalogue, fragments, shared data path, `weight_update`), but the planner and runtime are still the conv-only pattern planner from step 4. Its step 4 design said "Step 5 adds entries ..., not new matchers" (Step 4 planner design below). The implementation added matchers instead. That shortcut was never recorded as a TODO with its cost.

