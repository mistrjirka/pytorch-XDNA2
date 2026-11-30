#!/usr/bin/env python3
"""Prune ~/.cache/torch-xdna2 program and native build caches.

Keeps the named design program sets (programs/<design>) and native builds
(native/_torch_xdna2_<hash>), plus the N most recent native builds. Deletes the
rest. Prints what it would delete unless --apply is given. Gate results are not
touched: copy cited receipts to the evidence directory first, then delete gate
directories explicitly.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path.home() / ".cache/torch-xdna2"


def size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", nargs="+", required=True, help="design identities to keep under programs/")
    parser.add_argument("--keep-native", nargs="*", default=[], help="native hashes to keep")
    parser.add_argument("--keep-recent-native", type=int, default=2)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    programs = [p for p in (ROOT / "programs").iterdir() if p.is_dir()]
    missing = set(args.keep) - {p.name for p in programs}
    if missing:
        raise SystemExit(f"refusing: kept designs not present in programs/: {sorted(missing)}")
    victims = [p for p in programs if p.name not in args.keep]

    native = sorted((p for p in (ROOT / "native").iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
    recent = {p.name for p in native[: args.keep_recent_native]}
    keep_native = {f"_torch_xdna2_{h}" for h in args.keep_native} | recent
    victims += [p for p in native if p.name not in keep_native]

    total = 0
    for path in victims:
        n = size(path)
        total += n
        print(f"{'delete' if args.apply else 'would delete'} {n / 1e9:6.2f} GB {path}")
        if args.apply:
            shutil.rmtree(path)
    print(f"{'deleted' if args.apply else 'would free'} {total / 1e9:.1f} GB; kept designs {sorted(args.keep)}, native {sorted(keep_native)}")


if __name__ == "__main__":
    main()
