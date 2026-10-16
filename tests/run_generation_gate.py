#!/usr/bin/env python3
"""Generation gating: the "xdna" device exists on XDNA2 only, and a failure is loud.

There is no CPU-only mode: a generation without NPU kernels, or an NPU family that
fails to load, must raise, never quietly run on the CPU.  Each scenario runs in its
own process (registration happens once, and reads the environment):

* unsupported: XDNA_FORCE_GENERATION=xdna1 (testing only; simulates an XDNA1
  machine) with every NPU path forced on.  Importing still works, but registering
  or using the device (tensor creation, .to("xdna"), Module.to) raises "... is not
  supported yet", the native extension is never loaded, no NPU program is loaded
  (xclbin_loads() == 0), none is built, and the compiler setup refuses.
* xdna2: no override, on a real XDNA2.  The NPU families are configured and a GEMM
  that the NPU runs loads its program.  Skipped on other hardware.
* bad-family: XDNA2 with a broken full-frame artifact.  Registration raises, naming
  that family, and using the device raises the same cause.
* switched-off: XDNA2 with a family switched off explicitly; that is not an error.

    PYTHONPATH=<repo> python tests/run_generation_gate.py
"""
import os
import subprocess
import sys
import tempfile
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))


def raises_with(fn, *needles, exc=RuntimeError):
    try:
        fn()
    except exc as e:
        assert all(n in str(e) for n in needles), (needles, str(e))
        return str(e)
    raise AssertionError(f"did not raise: {fn}")


def import_xdna_train():
    """Import with warnings recorded; returns (torch, xdna_train, warning texts)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import torch
        import xdna_train
    return torch, xdna_train, [str(w.message) for w in caught]


def unsupported():
    from xdna_tools import generation, toolchain
    torch, xdna_train, texts = import_xdna_train()
    from xdna_train import device

    info = generation.detect()
    assert info["generation"] == "xdna1" and info["mlir_device"] == "npu1" and info["forced"], info
    expect = "XDNA1 (npu1, PCI %s, XDNA_FORCE_GENERATION override (testing only)) is not supported yet" % info["pci"]
    assert any("XDNA device not registered" in t and expect in t for t in texts), texts

    built = lambda: sorted(str(p) for d in ("conv3x3w", "conv3x3w_dw") for p in (toolchain.cache_root() / d).rglob("*"))
    before = built()
    torch.device("xdna")  # naming the device is harmless; using it is not
    message = raises_with(lambda: torch.zeros(2, device="xdna"), expect)
    raises_with(lambda: torch.randn(4, 4).to("xdna"), expect)
    raises_with(lambda: torch.nn.Linear(4, 4).to("xdna"), expect)
    raises_with(lambda: torch.zeros(2).xdna(), expect)
    raises_with(xdna_train.register_xdna_device, expect, exc=generation.UnsupportedNPUError)
    raises_with(xdna_train.xclbin_loads, expect)
    assert not xdna_train.is_available() and torch.xdna.device_count() == 0

    # Nothing was loaded, built or compiled: the native extension was never even imported.
    assert device._C is None
    native = device._load_native()
    assert native.xclbin_loads() == 0 and native.conv3x3w_npu_runs() == 0 and native.iron_builds_pending() == 0
    assert not (native.gemm_family_configured() or native.conv3x3w_configured() or native.fullframe_conv_family_configured())
    assert built() == before, "an NPU kernel was built"
    raises_with(lambda: toolchain.compiler_environment(toolchain.cache_root() / "no-venv"), "not supported yet",
                exc=toolchain.SetupError)
    print(f"  error: {message}")
    print(f"  xclbin loads: {native.xclbin_loads()}, npu conv runs: {native.conv3x3w_npu_runs()}")


def _gemm_runs_on_npu(torch, xdna_train):
    a = (torch.randn(256, 768) * 0.03).bfloat16()
    b = (torch.randn(768, 3072) * 0.03).bfloat16()
    out = a.to("xdna") @ b.to("xdna")
    torch.testing.assert_close(out.cpu(), (a.float() @ b.float()).bfloat16(), rtol=0.01, atol=0.002)
    assert xdna_train.xclbin_loads() >= 1, xdna_train.xclbin_loads()


def _real_xdna2(generation):
    info = generation.detect()
    if info["generation"] != "xdna2" or info["forced"]:
        print(f"  SKIP: not a real XDNA2 machine ({info})")
        return None
    return info


def xdna2():
    from xdna_tools import generation
    if not _real_xdna2(generation):
        return
    torch, xdna_train, texts = import_xdna_train()
    families = xdna_train.npu_families()
    assert families["gemm"] and families["fullframe_conv"] and families["fast_fullframe"] and families["fast_conv11"], families
    assert not [t for t in texts if "xdna" in t.lower()], texts
    _gemm_runs_on_npu(torch, xdna_train)
    print(f"  {generation.detect()['pci']} npu2: families {families}, xclbin loads {xdna_train.xclbin_loads()}")


def bad_family():
    from xdna_tools import generation
    if not _real_xdna2(generation):
        return
    torch, xdna_train, texts = import_xdna_train()
    expect = "NPU family 'fullframe_conv' failed to load"
    assert any("XDNA device not registered" in t and expect in t for t in texts), texts
    message = raises_with(xdna_train.register_xdna_device, expect)
    raises_with(lambda: torch.zeros(2, device="xdna"), expect)
    raises_with(lambda: torch.randn(4, 4).to("xdna"), expect)
    print(f"  error: {message[:160]}...")


def switched_off():
    from xdna_tools import generation
    if not _real_xdna2(generation):
        return
    torch, xdna_train, texts = import_xdna_train()
    families = xdna_train.npu_families()
    assert not families["fast_conv11"] and not families["conv3x3w"] and not families["conv3x3w_dw"], families
    assert families["gemm"] and families["fullframe_conv"], families
    assert not [t for t in texts if "xdna" in t.lower()], texts
    _gemm_runs_on_npu(torch, xdna_train)
    print(f"  switched-off families are fine: {families}")


SCENARIOS = {"unsupported": unsupported, "xdna2": xdna2, "bad-family": bad_family, "switched-off": switched_off}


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
            "unsupported": {"XDNA_FORCE_GENERATION": "xdna1", "XDNA_PROFILE_MAPPED_CPU": "1", "XDNA_NPU_MODE": "2",
                            "XDNA_CONV3X3W_FORCE": "1", "XDNA_CONV3X3W_MIN_MACS": "0", "XDNA_CONV3X3W_DW_MIN_MACS": "0",
                            "XDNA_CONV3X3W_SYNC_BUILD": "1"},
            "xdna2": {},
            "bad-family": {"XDNA_FULLFRAME_ARTIFACT_DIR": tmp},
            "switched-off": {"XDNA_ENABLE_FAST_CONV11": "0", "XDNA_CONV3X3W": "0"},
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
    print("GENERATION GATE OK" if ok else "GENERATION GATE FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
