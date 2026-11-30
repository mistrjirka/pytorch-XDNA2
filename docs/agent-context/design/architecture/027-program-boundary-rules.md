### Program-boundary rules

- **Case A: required split.** Split when compiled code or another verified hardware resource constraint prevents a compatible composition. The cut is between stages, not inside a streaming chunk.
- **Case B: beneficial split.** Different shapes or data paths can justify separate programs when a compatible shared implementation would have a major disadvantage and measured end-to-end savings exceed switch and layout costs. Do not force all engines through one poor data path merely to avoid a switch. Do not classify today's separate design files as a Case B result.
- No trimming an engine, disabling NPU support or leaving the loss on the CPU merely to keep a program under 16 KB. Missing support remains unfinished work, not a placement verdict.
- The plan report states the actual reason for every boundary: code overflow, another resource conflict, a host dependency that needs a submission, or a measured Case B choice. Distinguish submissions from program switches.

