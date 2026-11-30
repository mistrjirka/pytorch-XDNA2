## Active next: composable engine and program refactor (2026-10-30)

This section supersedes the older rules that force dW into a separate program or defer this refactor until after the head. The user confirmed that the whole training step is one execution schedule. Preserve the scheduling policy of batching dW after the last dX, but do not confuse that ordering with a required program boundary. Pause head integration after the completed fold/unfold hardware increment, then resume it through this mechanism.

