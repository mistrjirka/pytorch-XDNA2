"""Which AMD NPU generation is installed.  Standard library only (no torch, no NPU access).

The PCI ids come from sysfs (``/sys/class/accel/accel*/device``).  The NPU kernels
of this package are built for XDNA2 (AIE2P, mlir-aie device ``npu2``) and nothing
else, so every other generation, including one this table does not know, runs on
the CPU fallback.  ``python -m xdna_tools.generation`` prints the result.

``XDNA_FORCE_GENERATION=xdna1|xdna2|unknown|none`` replaces the detected
generation.  FOR TESTING ONLY: it lets the XDNA1 path be exercised on an XDNA2
machine.  Forcing ``xdna2`` on hardware that is not XDNA2 loads kernels the
device cannot run (the loads fail and the families stay disabled).  It is also
the manual escape when sysfs is hidden (some containers) on a real XDNA2.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

_SYSFS_ACCEL = "/sys/class/accel"  # module constant so tests can point it at a temporary tree
_AMD = "1022"

# PCI device id -> (generation, mlir-aie device).  Ids the amdxdna driver binds
# but that are missing here (17f2, 17f3, 1b0b, 1b0c) are reported as "unknown":
# no NPU kernel has been built or run for them.
_KNOWN = {
    "1502": ("xdna1", "npu1"),  # Phoenix / Hawk Point, AIE2
    "17f0": ("xdna2", "npu2"),  # Strix / Strix Halo / Krackan, AIE2P
}
_FORCED = {"xdna1": "npu1", "xdna2": "npu2", "unknown": None, "none": None}


def _read(path: Path) -> str:
    try:
        return path.read_text().strip().lower().removeprefix("0x")
    except OSError:
        return ""


def detect() -> dict:
    """``{"generation": "xdna1"|"xdna2"|"unknown"|"none", "mlir_device": "npu1"|"npu2"|None,
    "pci": "1022:17f0"|None, "forced": bool}``.  "none": no accel node with a readable id."""
    info = {"generation": "none", "mlir_device": None, "pci": None, "forced": False}
    # The backend opens device 0: the first accel node is the one that counts.
    for node in sorted(Path(_SYSFS_ACCEL).glob("accel*")):
        vendor, device = _read(node / "device" / "vendor"), _read(node / "device" / "device")
        if not vendor or not device:
            continue
        info["pci"] = f"{vendor}:{device}"
        generation, mlir = _KNOWN.get(device, ("unknown", None)) if vendor == _AMD else ("unknown", None)
        info.update(generation=generation, mlir_device=mlir)
        break
    forced = os.environ.get("XDNA_FORCE_GENERATION", "").strip().lower()
    if forced in _FORCED:
        info.update(generation=forced, mlir_device=_FORCED[forced], forced=True)
    elif forced:
        warnings.warn(f"XDNA_FORCE_GENERATION={forced!r} ignored; expected one of {', '.join(_FORCED)}",
                      RuntimeWarning, stacklevel=2)
    return info


def npu_kernels_supported(info: dict | None = None) -> bool:
    """True when the bundled / on-demand NPU kernels may be loaded or built: XDNA2 only."""
    return (info or detect())["generation"] == "xdna2"


def describe(info: dict | None = None) -> str:
    info = info or detect()
    pci = f"PCI {info['pci']}" if info["pci"] else "no PCI id"
    forced = ", XDNA_FORCE_GENERATION override (testing only)" if info["forced"] else ""
    name = {"xdna1": "XDNA1", "xdna2": "XDNA2", "unknown": "Unrecognised NPU", "none": "No NPU found"}[info["generation"]]
    mlir = f"{info['mlir_device']}, " if info["mlir_device"] else ""
    text = f"{name} ({mlir}{pci}{forced})"
    if info["generation"] != "xdna2":
        text += ": no NPU kernels yet, CPU fallback only"
    return text


if __name__ == "__main__":
    print(json.dumps(detect()))
