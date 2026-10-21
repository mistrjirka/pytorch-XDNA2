#!/usr/bin/env python3
"""Run modules of PyTorch's operator_benchmark on cpu and on xdna and join the results.

For every module the suite is started in separate processes, in ABBA order
(cpu, xdna, xdna, cpu) so drift and thermal throttling hit both sides alike, and
the median of the two rounds is reported per test case.  The xdna run also reports
which operators ran as generic CPU fallback and which in mapped-CPU / NPU handlers.

    python tests/upstream/compare_operator_benchmark.py pt.mm_test pt.conv_test --out bench.json

Each single run is limited to --seconds (default 60); a module that needs longer
is reported with the cases that finished.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(module: str, device: str, args) -> tuple[dict[str, dict[str, float]], list[str]]:
    cmd = [sys.executable, "-u", str(HERE / "run_operator_benchmark.py"), "--src", args.src, module,
           "--device", device, "--tag-filter", args.tag, "--min-time-per-test", "0"]
    if args.forward_only:
        cmd += ["--forward-only", "true"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=args.seconds,
                             env=dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "10"))).stdout
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
    results: dict[str, dict[str, float]] = {}
    name = None
    for line in out.splitlines():
        m = re.match(r"# Name: (\S+)", line)
        if m:
            name = m.group(1).replace("_xdna", "_DEV").replace("_cpu", "_DEV")
            continue
        m = re.match(r"(Forward|Backward) Execution Time \(us\) : ([\d.]+)", line)
        if m and name:
            results.setdefault(name, {})[m.group(1).lower()] = float(m.group(2))
    counters = [l for l in out.splitlines() if l.startswith("#   aten::") or l.startswith("# xdna ops")]
    return results, counters


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modules", nargs="+")
    ap.add_argument("--src", default=os.environ.get("XDNA_UPSTREAM_DIR", str(Path.home() / ".cache/torch-xdna2/upstream")))
    ap.add_argument("--tag", default="short")
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--forward-only", action="store_true")
    ap.add_argument("--out", default="operator_benchmark.json")
    args = ap.parse_args()

    report = {}
    for module in args.modules:
        samples: dict[str, dict[str, list[float]]] = {"cpu": {}, "xdna": {}}
        counters: list[str] = []
        for device in ("cpu", "xdna", "xdna", "cpu"):
            res, cnt = run(module, device, args)
            if device == "xdna":
                counters = cnt or counters
            for name, kinds in res.items():
                for kind, us in kinds.items():
                    samples[device].setdefault(f"{name}|{kind}", []).append(us)
        rows = []
        for key, cpu in samples["cpu"].items():
            xd = samples["xdna"].get(key)
            if not xd:
                continue
            c, x = statistics.median(cpu), statistics.median(xd)
            name, kind = key.split("|")
            rows.append({"case": name.replace("_DEV", ""), "pass": kind, "cpu_us": c, "xdna_us": x, "xdna_over_cpu": round(x / c, 3)})
        report[module] = {"rows": rows, "xdna_counters": counters}
        print(f"\n{module}: {len(rows)} cases")
        for r in rows:
            print(f"  {r['case'][:70]:70s} {r['pass']:8s} cpu {r['cpu_us']:10.1f} us  xdna {r['xdna_us']:10.1f} us  xdna/cpu {r['xdna_over_cpu']:.2f}")
        for line in counters:
            print(line)
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
