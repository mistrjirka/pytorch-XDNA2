#!/usr/bin/env python3
"""Generation gating: a device without NPU kernels still works, on the CPU fallback.

Each scenario runs in its own process (registration happens once, and reads the
environment):

* xdna1: XDNA_FORCE_GENERATION=xdna1 (testing only; simulates an XDNA1 machine).
  The device registers, MLP and conv-net training steps on "xdna" match the CPU,
  and no NPU program is loaded, built or compiled (xclbin_loads() == 0, no family
  configured, no on-demand build output).
* xdna2: no override, on a real XDNA2.  The NPU families are configured and a GEMM
  that the NPU runs loads its program.  Skipped on other hardware.
* bad-family: XDNA2 with a broken full-frame artifact.  That one family is
  disabled with a warning; registration succeeds and the others stay active.

    PYTHONPATH=<repo> python tests/run_xdna1_fallback.py
"""
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def check_training_matches_cpu(torch, nn):
    """MLP (GEMM-family shapes) and a small conv net: loss and parameters after
    three Adam steps on "xdna" match the same run on the CPU."""
    class ConvNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))
            self.down = nn.Conv2d(64, 128, 3, stride=2, padding=1)
            self.b = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2))
            self.out = nn.Conv2d(128, 3, 1)

        def forward(self, x):
            return self.out(self.b(self.down(self.a(x))))

    def mlp():
        return nn.Sequential(nn.Linear(768, 3072), nn.ReLU(), nn.Linear(3072, 768)), (256, 768)

    def conv():
        return ConvNet(), (16, 3, 36, 36)

    def run(make, dtype, dev):
        torch.manual_seed(0)
        model, shape = make()
        model = model.to(dtype).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        gen = torch.Generator().manual_seed(1)
        x = torch.rand(shape, generator=gen).to(dtype)
        y = torch.rand(shape if make is mlp else (16, 3, 18, 18), generator=gen).to(dtype)
        x, y = x.to(dev), y.to(dev)
        losses = []
        for _ in range(3):
            loss = nn.functional.mse_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        return losses, [p.detach().float().cpu() for p in model.parameters()]

    for name, make in (("mlp", mlp), ("conv net", conv)):
        for dtype in (torch.float32, torch.bfloat16):
            lc, pc = run(make, dtype, "cpu")
            lx, px = run(make, dtype, "xdna")
            assert all(p.isfinite().all() for p in px), (name, dtype)
            diff = max((a - b).abs().max().item() for a, b in zip(pc, px))
            # BF16 results may differ by an ulp or two between the two CPU kernel paths.
            rtol, atol = (1e-4, 1e-6) if dtype == torch.float32 else (3e-2, 3e-3)
            torch.testing.assert_close(torch.tensor(lx), torch.tensor(lc), rtol=rtol, atol=atol)
            for a, b in zip(pc, px):
                torch.testing.assert_close(b, a, rtol=rtol, atol=atol)
            print(f"  {name} {str(dtype).split('.')[1]}: loss {lc[0]:.4f} -> {lc[-1]:.4f} (cpu) "
                  f"{lx[-1]:.4f} (xdna), max |param diff| {diff:.2e}")


def xdna1():
    import torch
    import torch.nn as nn
    import xdna_train
    from xdna_tools import toolchain

    info = xdna_train.generation_info()
    assert info["generation"] == "xdna1" and info["mlir_device"] == "npu1" and info["forced"], info
    assert torch.zeros(2, device="xdna").device.type == "xdna"
    assert xdna_train.is_available()
    assert xdna_train.npu_mode() == 0
    assert xdna_train.xclbin_loads() == 0
    assert not any(xdna_train.npu_families().values()), xdna_train.npu_families()
    built = lambda: sorted(str(p) for d in ("conv3x3w", "conv3x3w_dw") for p in (toolchain.cache_root() / d).rglob("*"))
    before = built()

    # The shape the NPU GEMM family covers: XDNA2 would dispatch it to the NPU.
    a = (torch.randn(256, 768) * 0.03).bfloat16()
    b = (torch.randn(768, 3072) * 0.03).bfloat16()
    out = a.to("xdna") @ b.to("xdna")
    assert out.device.type == "xdna"
    torch.testing.assert_close(out.cpu(), a @ b, rtol=1e-2, atol=2e-3)

    check_training_matches_cpu(torch, nn)

    native = xdna_train.device._C
    assert xdna_train.xclbin_loads() == 0, xdna_train.xclbin_loads()
    assert native.conv3x3w_npu_runs() == 0 and native.iron_builds_pending() == 0
    assert not any(k.startswith("npu_") for k in xdna_train.mapped_cpu_stats()), xdna_train.mapped_cpu_stats()
    assert built() == before, "an NPU kernel was built"
    assert xdna_train.fallback_stats() or xdna_train.mapped_cpu_stats()
    try:
        toolchain.compiler_environment(toolchain.cache_root() / "no-venv")
    except toolchain.SetupError as e:
        print(f"  compiler refused: {e}")
    else:
        raise AssertionError("the XDNA2 compiler environment was prepared for XDNA1")
    print(f"  xclbin loads: {xdna_train.xclbin_loads()}, families: {xdna_train.npu_families()}")


def _gemm_runs_on_npu(torch, xdna_train):
    loads = xdna_train.xclbin_loads()
    a = (torch.randn(256, 768) * 0.03).bfloat16()
    b = (torch.randn(768, 3072) * 0.03).bfloat16()
    out = a.to("xdna") @ b.to("xdna")
    torch.testing.assert_close(out.cpu(), (a.float() @ b.float()).bfloat16(), rtol=0.01, atol=0.002)
    assert xdna_train.xclbin_loads() >= 1 and loads >= 1, (loads, xdna_train.xclbin_loads())


def xdna2():
    import torch
    import xdna_train

    info = xdna_train.generation_info()
    if info["generation"] != "xdna2" or info["forced"]:
        print(f"  SKIP: not a real XDNA2 machine ({info})")
        return
    families = xdna_train.npu_families()
    assert families["gemm"] and families["fullframe_conv"] and families["fast_fullframe"] and families["fast_conv11"], families
    _gemm_runs_on_npu(torch, xdna_train)
    print(f"  {info['pci']} {info['mlir_device']}: families {families}, xclbin loads {xdna_train.xclbin_loads()}")


def bad_family():
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import torch
        import xdna_train

    info = xdna_train.generation_info()
    if info["generation"] != "xdna2" or info["forced"]:
        print(f"  SKIP: not a real XDNA2 machine ({info})")
        return
    texts = [str(w.message) for w in caught]
    assert any("'fullframe_conv' disabled" in t for t in texts), texts
    families = xdna_train.npu_families()
    assert not families["fullframe_conv"] and families["gemm"] and families["fast_fullframe"], families
    _gemm_runs_on_npu(torch, xdna_train)
    print(f"  one family disabled, device registered: {[t for t in texts if 'disabled' in t][0][:110]}...")


SCENARIOS = {"xdna1": xdna1, "xdna2": xdna2, "bad-family": bad_family}


def main():
    if len(sys.argv) > 1:
        SCENARIOS[sys.argv[1]]()
        return
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for n in ("final.xclbin", "fwd292.bin"):
            with open(os.path.join(tmp, n), "wb") as f:
                f.write(b"not an xclbin")
        envs = {
            # Everything that would send work to the NPU on XDNA2 is forced on.
            "xdna1": {"XDNA_FORCE_GENERATION": "xdna1", "XDNA_PROFILE_MAPPED_CPU": "1", "XDNA_NPU_MODE": "2",
                      "XDNA_CONV3X3W_FORCE": "1", "XDNA_CONV3X3W_MIN_MACS": "0", "XDNA_CONV3X3W_DW_MIN_MACS": "0",
                      "XDNA_CONV3X3W_SYNC_BUILD": "1"},
            "xdna2": {},
            "bad-family": {"XDNA_FULLFRAME_ARTIFACT_DIR": tmp},
        }
        for name, extra in envs.items():
            t0 = time.time()
            env = dict(os.environ)
            env.pop("XDNA_FORCE_GENERATION", None)
            env.update(extra)
            r = subprocess.run([sys.executable, os.path.abspath(__file__), name], env=env,
                               capture_output=True, text=True)
            print(f"{name}: {'OK' if r.returncode == 0 else 'FAIL'} ({time.time() - t0:.0f} s)")
            print(r.stdout.rstrip())
            if r.returncode != 0:
                print(r.stderr[-3000:])
            ok &= r.returncode == 0
    print("XDNA1 FALLBACK OK" if ok else "XDNA1 FALLBACK FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
