## Step 2: engine catalogue and layout contract (document, then review with the user)

- One table for forward AND backward: engine, inputs (count of full tensors), output, layout read/written, prologue/epilogue pieces it hosts, code size estimate vs 16 KB, where it runs today.
- Engines expected: conv fwd, conv dX, conv dW (batch reduction), BN statistics finalize, BN backward + activation backward (two inputs: g and saved x), gradient add (skip connections), pool / upsample, loss pieces, optimizer.
- Layout rule: one canonical NPU rows layout; chunk width is per-kernel tiling. A handoff that needs a different layout uses the producer epilogue write pattern (proven by the P3 spike) or the consumer prologue read pattern. Saved forward tensors stay in the layout backward engines read.
- Mark every handoff that today crosses the host and why. This replaces per-network pack audits.

