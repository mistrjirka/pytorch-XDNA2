#!/usr/bin/env python3
"""Verify and optionally reconstruct the exact archived Claude Code plan."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a reconstructed second copy to this path")
    args = parser.parse_args()
    manifest = json.loads((BASE / "archive" / "manifest.json").read_text(encoding="utf-8"))
    original = (BASE / manifest["archive"]).read_bytes()
    expected = manifest["original_sha256"]
    assert len(original) == manifest["original_bytes"], "Original size mismatch"
    assert digest(original) == expected, "Original SHA-256 mismatch"

    output = bytearray()
    parts_count = 0
    last_line = 0
    for sec in manifest["sections"]:
        for part in sec["parts"]:
            path = (BASE / part["path"]).resolve()
            assert path.is_relative_to(BASE), f"Path escapes project: {path}"
            assert path.is_file(), f"Missing leaf file: {path}"
            payload = path.read_bytes()
            assert part["bytes"] == len(payload), f"Size mismatch: {path}"
            assert part["sha256"] == digest(payload), f"SHA-256 mismatch: {path}"
            assert part["from_line"] == last_line + 1, f"Missing or overlapping source lines near {path}"
            assert len(payload.splitlines(keepends=True)) == part["to_line"] - part["from_line"] + 1, f"Line count mismatch: {path}"
            last_line = part["to_line"]
            output.extend(payload)
            parts_count += 1
    assert last_line == manifest["original_lines"], "Final line count mismatch"
    result = bytes(output)
    assert result == original, "Reconstructed bytes differ from original"
    assert digest(result) == expected, "Reconstructed hash differs from original"
    if args.output:
        target = args.output.expanduser().resolve()
        assert target != (BASE / manifest["archive"]).resolve(), "Refusing to overwrite source archive"
        assert not target.exists(), f"Output already exists: {target}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(result)
        print(f"Written recovered copy: {target}")
    print(f"PASS: {len(manifest['sections'])} sections, {parts_count} leaf files, {len(result):,} identical bytes")
    print(f"SHA-256 {expected}")

if __name__ == "__main__":
    main()
