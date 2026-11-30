#!/usr/bin/env python3
"""Small smoke check by default, explicit cases during development, full regression on request.

Requires matching native and program caches for hardware tests. Use --build-native
once after a native implementation batch. This runner never prebuilds program caches.
"""
import argparse
from contextlib import suppress
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SMOKE_SCRIPTS = ("run_view_safety.py", "run_gemm_safety.py", "run_import_scope.py")
FULL_SCRIPTS = (
    "run_view_safety.py", "run_gemm_safety.py", "run_tensor_semantics.py",
    "run_deferred_dw.py", "run_import_scope.py", "run_cpu_islands.py",
    "run_conv3x3w_pack.py", "run_coherency_lifetime.py", "run_program_contexts.py",
    "run_selection_fallback.py", "run_conv_rows_views.py", "run_set_storage_pending.py",
    "run_pending_writes.py", "run_host_rows_cache.py", "run_forward_bias_dependency.py",
    "run_deferred_batch_scope.py", "run_raw_dw_rows.py", "run_dw_flat_hw.py", "run_native_gradient_snapshots_hw.py", "run_optimizer_saved_values.py", "run_state_field_inputs_hw.py", "run_state_field_gradients_hw.py", "run_row_gradients_hw.py", "run_gradient_field_views_hw.py", "run_gradient_row_views_hw.py", "run_gradient_field_expressions_hw.py", "run_gradient_row_expressions_hw.py", "run_optimizer_gradient_views.py", "run_state_field_snapshots_hw.py", "run_partial_state_field_snapshots_hw.py", "run_future_state_rows_hw.py", "run_future_state_rows_dx_hw.py", "run_future_saved_state_rows_hw.py", "run_projected_state_rows_hw.py", "run_future_state_expression_hw.py", "run_dw_state_field_inputs_hw.py", "run_center_dw_state_fields_hw.py", "run_phase00_dw_fields_hw.py", "run_spatial_phase_dw_fields_hw.py", "run_four_tap_dw_fields_hw.py", "run_column_dw_fields_hw.py", "run_phase00_input_snapshot_hw.py", "run_strided_lazy_sources.py", "run_strided_boundary_hw.py", "run_strided_future_fields_hw.py", "run_strided_field_snapshots_hw.py", "run_cpu_island_higher_order.py",
    "run_set_storage_variants.py", "run_gru_dropout_grad.py", "run_runtime_hygiene.py",
    "run_conv_epilogue.py", "run_lazy_composite.py", "run_build_wait.py", "run_norm_backward.py",
    "run_loss_warnings.py", "run_async_dw.py", "run_regions.py", "run_regions_bn.py",
    "run_regions_contract.py", "run_lazy_pointwise.py", "run_lazy_graph.py", "run_lazy_chain.py",
    "run_step_planner.py", "run_unary_planner.py", "run_clone_planner.py", "run_clone_residual_hw.py",
    "run_epilogue_dx_hw.py", "run_flat_parts_hw.py", "run_wide_mean_hw.py", "run_epilogue_semantics.py",
    "run_lazy_dropout.py", "run_phase_rows_dw.py", "run_pool_rows_dw.py", "run_wide_pools_hw.py", "run_dense_head_hw.py", "run_pixel_linear_hw.py", "run_pixel_linear_autograd.py", "run_pixel_fold_hw.py", "run_pixel_inverse_hw.py", "run_spatial_mean_hw.py", "run_mean_dw_rows.py", "run_center_dw_rows.py",
    "run_loss_dy_rows.py", "run_channel_sum_hw.py", "run_log_sigmoid_hw.py", "run_log_sigmoid_backward_hw.py",
    "run_unary_reduction_hw.py", "run_channel_initialization_hw.py", "run_row_inputs_hw.py", "run_ready_copy_targets_hw.py", "run_uniform_scalar_views_hw.py", "run_scalar_promotion.py",
    "run_boundary_elementwise_planner.py", "run_boundary_elementwise_hw.py",
    "run_cat_copy_rows.py", "run_wide_dw_rows.py", "run_isolated_scalar_read.py", "run_nan_mask.py",
    "run_loss_backward_hw.py", "run_conv_prologue.py", "run_conv_multi_source.py", "run_conv1x1.py",
    "run_complex_views.py", "run_autocast.py", "run_avgpool3d.py", "run_cpu_sparse.py",
)


def train(dev, steps=40):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()

            def block(cin, cout):
                return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(cout), nn.LeakyReLU(0.2))

            self.inp = block(3, 64)
            self.down = nn.Conv2d(64, 128, 3, stride=2, padding=1)
            self.mid = block(128, 128)
            self.up = nn.Upsample(scale_factor=2)
            self.dec = block(128 + 64, 128)
            self.out = nn.Conv2d(128, 3, 1)

        def forward(self, x):
            a = self.inp(x)
            b = self.mid(self.down(a))
            return self.out(self.dec(torch.cat([self.up(b), a], 1)))

    torch.manual_seed(0)
    model = Net().bfloat16().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    gen = torch.Generator().manual_seed(1)
    x = torch.rand(16, 3, 36, 36, generator=gen).bfloat16()
    y = (x.flip(1) * 0.5 + 0.25).bfloat16()
    x, y = x.to(dev), y.to(dev)
    losses = []
    for _ in range(steps):
        loss = nn.functional.l1_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def training_matches_cpu():
    import xdna_train

    xdna_train.register_xdna_device()
    t0 = time.monotonic()
    xdna_train.reset_mapped_cpu_stats()
    lx = train("xdna")
    npu_calls = {k: v["calls"] for k, v in xdna_train.mapped_cpu_stats().items()
                 if k.startswith("npu_conv3x3w.") and k.endswith(".run")}
    lc = train("cpu")
    first, last_c, last_x = lc[0], sum(lc[-5:]) / 5, sum(lx[-5:]) / 5
    learned = last_c < 0.5 * first
    # The original training oracle catches stale weights without requiring exact
    # CPU/NPU arithmetic. Runner selection must not weaken that oracle.
    close = abs(last_x - last_c) <= 0.2 * last_c
    used_npu = sum(npu_calls.values()) > 0
    ok = learned and close and used_npu
    print(f"training vs CPU: loss {first:.3f} -> cpu {last_c:.4f}, xdna {last_x:.4f}; "
          f"npu calls {npu_calls} ({time.monotonic() - t0:.0f} s) {'OK' if ok else 'FAIL'}")
    if not used_npu:
        print("  no NPU conv ran: check the XRT install / XDNA_CONV3X3W settings")
    return ok


def run_command(command, log, timeout, env):
    # The parent imports no backend and owns no NPU context. Kill the whole owned
    # process group on timeout or interruption, not only the test's Python parent.
    with log.open("x") as output:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return child.wait(timeout=timeout)
        except BaseException as error:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            if isinstance(error, subprocess.TimeoutExpired):
                output.write("\nRUNNER TIMEOUT: total verification budget exhausted\n")
                return 124
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="run the preserved full regression list")
    mode.add_argument("--case", action="append", help="run only this tests/ script or 'training', repeatable")
    mode.add_argument("--train", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--list", action="store_true", help="list selected cases without importing the backend")
    parser.add_argument("--timeout", type=float, help="total seconds, including native build (default: 300, full: unlimited)")
    parser.add_argument("--build-native", action="store_true", help="build native once in performance mode, then restore power-saver")
    parser.add_argument("--log-dir", type=Path, help="new output directory, default: durable verification cache")
    parser.add_argument("script_args", nargs=argparse.REMAINDER, help="arguments after -- for a single --case")
    args = parser.parse_args(argv)
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("--timeout must be a finite positive number")
    if not args.full and args.timeout is not None and args.timeout > 600:
        parser.error("focused checks cannot exceed 600 seconds, narrow the check or discuss an exception")
    script_args = args.script_args
    if script_args[:1] == ["--"]:
        script_args = script_args[1:]
    if script_args and (not args.case or len(args.case) != 1 or args.case[0] == "training"):
        parser.error("test arguments require exactly one script --case")
    selected = args.case if args.case else ["training", *(FULL_SCRIPTS if args.full else SMOKE_SCRIPTS)]
    for name in selected:
        if name != "training" and (Path(name).name != name or not name.endswith(".py")
                                   or (HERE / name).resolve().parent != HERE or not (HERE / name).is_file()):
            parser.error(f"not a tests/ Python script: {name}")
    if args.list:
        print("\n".join(selected))
        return 0
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
    env.setdefault("XDNA_NPU_MODE", "2")
    env.setdefault("XDNA_PROFILE_MAPPED_CPU", "1")
    if args.train:
        os.environ.update(env)
        return 0 if training_matches_cpu() else 1
    budget = args.timeout if args.timeout is not None else (None if args.full else 300)
    if args.log_dir is None:
        parent = Path.home() / ".cache/torch-xdna2/gates/focused"
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=parent))
    else:
        out = args.log_dir.resolve()
        out.mkdir(parents=True, exist_ok=False)
    mode_name = "full" if args.full else "focused" if args.case else "smoke"
    receipt = {"mode": mode_name, "budget_seconds": budget, "selected": selected,
               "complete": False, "results": []}
    started = time.monotonic()
    commands = []
    if args.build_native:
        commands.append(("performance", ["powerprofilesctl", "set", "performance"]))
        commands.append(("native", [sys.executable, "-m", "xdna_train._build"]))
        commands.append(("power-saver", ["powerprofilesctl", "set", "power-saver"]))
    for name in selected:
        command = [sys.executable, str(HERE / "quick_check.py"), "--train"] if name == "training" else [sys.executable, str(HERE / name), *script_args]
        commands.append((name, command))
    print(f"{mode_name}: {len(selected)} cases, logs {out}", flush=True)
    try:
        for index, (name, command) in enumerate(commands):
            remaining = None if budget is None else budget - (time.monotonic() - started)
            if remaining is not None and remaining <= 0:
                print("Verification budget exhausted. No further case started.", flush=True)
                return 124
            log = out / f"{index:02d}_{name}.log"
            before = time.monotonic()
            code = run_command(command, log, remaining, env)
            receipt["results"].append({"case": name, "command": command, "returncode": code,
                                       "seconds": time.monotonic() - before, "log": str(log)})
            print(f"{name}: rc={code} ({time.monotonic() - before:.1f} s)", flush=True)
            if code:
                print(f"Stopped. Retain completed cases. See {log}", flush=True)
                return code if code > 0 else 1
        receipt["complete"] = True
        print("FULL REGRESSION OK" if args.full else "QUICK CHECK OK", flush=True)
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Retain completed cases.", flush=True)
        return 130
    finally:
        try:
            if args.build_native:
                subprocess.run(["powerprofilesctl", "set", "power-saver"], check=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as error:
            receipt["complete"] = False
            receipt["power_restore_error"] = str(error)
            raise
        finally:
            receipt["seconds"] = time.monotonic() - started
            (out / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
