## Step 1: park P6

- Save the full P6 working tree as `p6-bn-consumer.patch` beside the prototype sources (`~/.cache/torch-xdna2/p6_prototype_sources`) and as a local branch `park/p6-bn-consumer` (one commit, not merged, not pushed).
- Restore on `feat/packed-layout`: designs `xdna_train/_designs/conv3x3w*.py`, `conv3x3w*_kernel.cc` to HEAD (old stream cache de0b403c4e06bb1d / 7407df9751ddc4d4 is valid again, no rebuild), and the backend BN-pending path out of `xdna_train/_native/torch_xdna_device.cpp`.
- Keep: the cleanup changes from before P6 (channel-block views, `new_rows_tensor` metadata reset, `tests/run_conv_rows_views.py`), `xdna_bn_backward_coeffs` in `conv_pack.cpp` only if still used, else remove; drop `run_bn_fused.py` and the K32 packer with its test (no user without P6, they stay on the branch).
- Docs: remove the P6 paragraph from `docs/usage.md`; record the result and the reason in the plan history.
- Verify: native build, targeted tests `run_conv_rows_views.py`, `run_conv_epilogue.py`, `run_conv3x3w_pack.py` (streams cached, seconds), then quick_check (cached, ~20 min of mostly cached runs; no rebuild since designs = HEAD).

