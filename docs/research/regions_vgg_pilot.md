# Frozen-VGG perceptual-loss experiment (2026-10-13)

> October 2026 hybrid era. This pilot is not part of the current backend design. The original experiment and its measurements are recoverable at `7431f25`.

The experiment exposed contract risks that also apply to NPU fusion: revalidate hooks, parameter identity, gradients, saved state and aliasing before selecting a fused path. Test unsupported changes and numerical agreement against eager PyTorch.

## Contract bugs found by an external audit (fixed 2026-10-14, `tests/run_regions_contract.py`)

All five reproduced before the fix:
- `copy.deepcopy` of a model with a fused norm/activation pair, or of a fused loss, kept using the ORIGINAL module's
  parameters (the wrappers were closures over the original): the copy's batch counter did not move, the original got
  the weight gradient, and a copied loss with zeroed feature weights still returned 0.17.  The wrappers are now module
  level functions bound with `types.MethodType` (deepcopy rebinds them to the copy) and read everything from `self`.
  Paired modules must be copied together (the pairing is stored on the norm).
- Feature weights that became trainable after `fuse_perceptual_loss` silently lost their gradients.  Eligibility is
  re-checked on every call (conv weights / biases must not require grad) and the chain is rebuilt if the layers or
  weights were replaced; otherwise the module's own method runs.
- The "already activated" mark was never consumed, so a second `act(y)` on the activated tensor was skipped (15.7%
  error).  The mark now covers exactly one activation call.
- A changed `negative_slope` was ignored on the fused path (27% error); it is read on every call.

Not changed (documented): pickling a whole fused module with `torch.save(model)` is not supported (bound methods in
the instance dict); save `state_dict()` instead.
