#!/usr/bin/env python3
"""Run PyTorch's own test suites (OpInfo test_ops.py and friends) on the xdna device.

The suites are not part of the PyTorch wheel, so ``fetch`` clones the matching
tag (sparse checkout, ~100 MB).  Nothing in them is modified: the xdna device is
registered as the PrivateUse1 backend, PyTorch's device-generic test machinery
instantiates the ``...PRIVATEUSE1`` / ``...XDNA`` test classes, and
``xdna_pytest_plugin`` only classifies understood failures
(``known_deviations.json``) and records which ops fell back to the CPU.

    python tests/upstream/run_suite.py fetch
    python tests/upstream/run_suite.py collect test_ops.py test_ops_gradients.py
    python tests/upstream/run_suite.py run   --ids results/ids.txt --out results/run.jsonl
    python tests/upstream/run_suite.py summary results/run.jsonl
    python tests/upstream/run_suite.py twins   results/run.jsonl --out results/twins.jsonl

``run`` splits the ids into chunks, one pytest process per chunk (``--jobs`` of
them at a time), and resumes: a crash or hang loses only the offending test, which
is recorded as ``crash``.  The OpInfo tests run CPU kernels almost exclusively, so
a few jobs are fine; do not run other NPU workloads next to it.
Needs pytest, pytest-timeout, pytest-reportlog, expecttest, hypothesis, scipy.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_SRC = Path(os.environ.get("XDNA_UPSTREAM_DIR", Path.home() / ".cache" / "torch-xdna2" / "upstream"))


def _torch_tag() -> str:
    import torch
    return "v" + torch.__version__.split("+")[0]


def _env(src: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(HERE), str(REPO), str(src / "pytorch" / "test"), env.get("PYTHONPATH", "")) if p)
    return env


def cmd_fetch(args) -> None:
    src = Path(args.src)
    src.mkdir(parents=True, exist_ok=True)
    tag = args.tag or _torch_tag()
    pt = src / "pytorch"
    if not pt.exists():
        subprocess.check_call(["git", "clone", "--depth", "1", "--branch", tag, "--filter=blob:none",
                               "--sparse", "https://github.com/pytorch/pytorch.git", str(pt)])
    # test/ holds test_ops*.py; the aten/tools/torchgen sources are read by
    # test_pointwise_tag_coverage; benchmarks/operator_benchmark is suite 2.
    subprocess.check_call(["git", "-C", str(pt), "sparse-checkout", "set", "test", "benchmarks/operator_benchmark",
                           "aten/src/ATen/native", "tools", "torchgen"])
    tb = src / "torchbench"
    if not tb.exists():
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/pytorch/benchmark.git", str(tb)])
    print(f"fetched PyTorch {tag} tests and TorchBench into {src}")


def cmd_collect(args) -> None:
    src = Path(args.src)
    pt = src / "pytorch"
    ids: list[str] = []
    for f in args.files:
        out = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "xdna_pytest_plugin", "-p", "no:cacheprovider", "-q",
             "--collect-only", f"test/{f}"], cwd=pt, env=_env(src), capture_output=True, text=True).stdout
        ids += [l for l in out.splitlines() if "::" in l and re.search(r"PRIVATEUSE1|XDNA", l, re.I)]
    Path(args.out).write_text("\n".join(ids) + "\n")
    print(f"{len(ids)} test ids -> {args.out}")


def _outcome(entries: list[dict]):
    """(outcome, message, duration, wasxfail) of one test from its report entries."""
    by_when = {e["when"]: e for e in entries}
    call = by_when.get("call")
    e = call or by_when.get("setup") or entries[0]
    msg = ""
    lr = e.get("longrepr")
    if isinstance(lr, dict):
        msg = lr.get("reprcrash", {}).get("message", "")
    elif isinstance(lr, list):
        msg = str(lr[-1])
    elif lr:
        msg = str(lr)[-400:]
    return e["outcome"], msg, e.get("duration", 0.0), e.get("wasxfail")


def _run_chunk(args, env, pt: Path, batch: list[str], out: Path, lock: threading.Lock) -> int:
    """Run `batch` until every test has an outcome; a test that crashes or hangs
    the process is recorded as `crash` and the rest of the batch continues."""
    pending = list(batch)
    while pending:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "report.jsonl"
            returncode = None
            try:
                returncode = subprocess.run(
                    [sys.executable, "-m", "pytest", "-p", "xdna_pytest_plugin", "-p", "no:cacheprovider", "-q",
                     "--timeout", str(args.timeout), "--timeout-method=thread", f"--report-log={log}", *pending],
                    cwd=pt, env=env, timeout=args.chunk_timeout, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL).returncode
            except subprocess.TimeoutExpired:
                pass
            if returncode in (3, 4, 5):
                # internal/usage error or nothing collected: the test ids do not exist in this
                # process, typically because the device could not be opened (another process
                # holds the NPU).  That says nothing about the tests: do not record a result.
                raise RuntimeError(f"pytest could not run {pending[0]} (exit code {returncode}); "
                                   "is the xdna device available and not used by another process?")
            reports: dict[str, list[dict]] = collections.defaultdict(list)
            if log.exists():
                for line in log.read_text().splitlines():
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if d.get("$report_type") == "TestReport":
                        reports[d["nodeid"]].append(d)
        finished = [i for i in pending if i in reports and any(e["when"] == "teardown" for e in reports[i])]
        started = [i for i in pending if i in reports and i not in finished]
        rows = []
        for i in finished:
            oc, msg, dur, xf = _outcome(reports[i])
            rows.append({"nodeid": i, "outcome": oc, "message": msg[:3000], "duration": dur, "wasxfail": xf})
        if not finished or started:
            # a crash or hang: the test that started but never finished is the culprit
            culprit = (started or [pending[0]])[0]
            rows.append({"nodeid": culprit, "outcome": "crash", "message": "process crashed or hung",
                         "duration": 0, "wasxfail": None})
            finished.append(culprit)
        with lock, out.open("a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        gone = set(finished)
        pending = [i for i in pending if i not in gone]
    return len(batch)


def cmd_run(args) -> None:
    src = Path(args.src)
    pt = src / "pytorch"
    ids = [l.strip() for l in Path(args.ids).read_text().splitlines() if l.strip()]
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["nodeid"] for l in out.read_text().splitlines() if l.strip()}
    pending = [i for i in ids if i not in done]
    stats = os.environ.get("XDNA_STATS_FILE") or str(out.with_suffix(".stats.jsonl"))
    env = _env(src)
    env.update(XDNA_PROFILE_FALLBACK="1", XDNA_PROFILE_MAPPED_CPU="1", XDNA_STATS_FILE=stats)
    if args.jobs > 1:
        # these tests run CPU kernels almost exclusively; keep the pool from oversubscribing the cores
        env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 8) // args.jobs)))
    print(f"{len(pending)} of {len(ids)} tests to run, {args.jobs} job(s)", flush=True)
    # One test file per process: PyTorch's device-generic machinery renames the
    # PrivateUse1 test base while it instantiates the first module, so test ids of a
    # second module in the same process may not exist.
    by_file: dict[str, list[str]] = collections.defaultdict(list)
    for i in pending:
        by_file[i.split("::")[0]].append(i)
    chunks = [ids_[i:i + args.chunk] for ids_ in by_file.values() for i in range(0, len(ids_), args.chunk)]
    lock = threading.Lock()
    finished = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for n in pool.map(lambda c: _run_chunk(args, env, pt, c, out, lock), chunks):
            finished += n
            print(f"  {len(ids) - len(pending) + finished}/{len(ids)} done", flush=True)


def _cpu_twin(nodeid: str) -> str:
    """The same upstream test instantiated for the CPU device."""
    return re.sub(r"(Test\w+?)(PRIVATEUSE1|XDNA)::", r"\1CPU::", nodeid).replace("_xdna", "_cpu")


def cmd_twins(args) -> None:
    """Run the CPU twin of every failed/crashed test: XDNA executes CPU kernels,
    so a test that the CPU is also expected to fail (OpInfo decorates it for
    device_type='cpu') or skips is not a defect of the device."""
    rows = [json.loads(l) for l in Path(args.results).read_text().splitlines() if l.strip()]
    last = {r["nodeid"]: r for r in rows}
    bad = sorted(i for i, r in last.items() if r["outcome"] in ("failed", "crash"))
    twins = {_cpu_twin(i): i for i in bad}
    src = Path(args.src)
    env = _env(src)
    out = Path(args.out)
    out.unlink(missing_ok=True)
    lock = threading.Lock()
    twin_args = argparse.Namespace(timeout=args.timeout, chunk_timeout=args.chunk_timeout)
    by_file: dict[str, list[str]] = collections.defaultdict(list)
    for t in twins:
        by_file[t.split("::")[0]].append(t)
    list(concurrent.futures.ThreadPoolExecutor(1).map(
        lambda c: _run_chunk(twin_args, env, src / "pytorch", c, out, lock),
        [ids_[i:i + 200] for ids_ in by_file.values() for i in range(0, len(ids_), 200)]))
    res = {json.loads(l)["nodeid"]: json.loads(l) for l in out.read_text().splitlines() if l.strip()}
    table = collections.Counter()
    for t, x in sorted(twins.items(), key=lambda kv: kv[1]):
        c = res.get(t, {"outcome": "missing", "wasxfail": None})
        kind = c["outcome"] + ("(xfail)" if c.get("wasxfail") else "")
        table[kind] += 1
        print(f"{x.split('::')[-1][:78]:78s} xdna: {last[x]['outcome']:7s} cpu: {kind}")
    print(dict(table))
    print("cpu passes where xdna fails -> a defect of the device; cpu xfail/skip/fail -> inherited from the CPU kernel")


def cmd_summary(args) -> None:
    rows = [json.loads(l) for l in Path(args.results).read_text().splitlines() if l.strip()]
    sys.path.insert(0, str(HERE))
    from deviations import classify

    last = {r["nodeid"]: r for r in rows}  # a later record (rerun) supersedes
    for r in last.values():  # the manifest applies retroactively
        if r["outcome"] == "failed":
            rule = classify(r["nodeid"].split("::")[-1], r["message"])
            if rule:
                r["outcome"], r["wasxfail"] = "skipped", f"known deviation [{rule['code']}]: {rule['why']}"
    counts = collections.Counter()
    deviations = collections.Counter()
    bad = []
    for r in last.values():
        if r["outcome"] == "skipped" and r.get("wasxfail"):
            counts["known-deviation"] += 1
            m = re.match(r"known deviation \[([^\]]+)\]", r["wasxfail"])
            deviations[m.group(1) if m else r["wasxfail"][:40]] += 1
        else:
            counts[r["outcome"]] += 1
            if r["outcome"] in ("failed", "crash"):
                bad.append(r)
    print(dict(counts))
    for code, n in deviations.most_common():
        print(f"  known deviation {code}: {n}")
    for r in sorted(bad, key=lambda r: r["nodeid"]):
        print(f"FAIL {r['nodeid'].split('::')[-1]}: {r['message'][:160]}")
    sys.exit(1 if bad else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="directory with the fetched suites")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch"); p.add_argument("--tag"); p.set_defaults(fn=cmd_fetch)
    p = sub.add_parser("collect"); p.add_argument("files", nargs="+"); p.add_argument("--out", default="ids.txt")
    p.set_defaults(fn=cmd_collect)
    p = sub.add_parser("run"); p.add_argument("--ids", required=True); p.add_argument("--out", required=True)
    p.add_argument("--chunk", type=int, default=300); p.add_argument("--jobs", type=int, default=1); p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--chunk-timeout", type=int, default=3600); p.set_defaults(fn=cmd_run)
    p = sub.add_parser("summary"); p.add_argument("results"); p.set_defaults(fn=cmd_summary)
    p = sub.add_parser("twins", help="run the CPU twin of every failed test and compare")
    p.add_argument("results"); p.add_argument("--out", required=True)
    p.add_argument("--timeout", type=int, default=600); p.add_argument("--chunk-timeout", type=int, default=7200)
    p.set_defaults(fn=cmd_twins)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
