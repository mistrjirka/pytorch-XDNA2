## Step 3: multi-stage program prototype (no graph capture yet)

- Run a short chain (conv -> act -> conv, then its backward dX chain) as one instruction stream without host between stages, using the step 1 mechanism. Verify against eager. Measure on two different networks' shapes.

