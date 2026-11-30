#!/usr/bin/env python3
"""Lossless migration of the historical Claude plan into navigable project docs.

Run once before replacing the live plan with a short index.
Preserves original line order and exact bytes. Generates per-topic README links.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import re

ROOT = pathlib.Path("/home/jirka/programy/torch-xdna2-packed/docs/agent-context")
SOURCE = pathlib.Path.home() / ".claude/plans/typed-greeting-shore.md"
LIMIT = 18_000
GROUPS = {
    "updates/2026-11-16": "Current MAIN7 progress, 16 November 2026",
    "updates/2026-11-15": "MAIN7 progress, 15 November 2026",
    "updates/2026-11-14": "MAIN7 progress, 14 November 2026",
    "updates/2026-11-13": "MAIN7 progress and continuations, 13 November 2026",
    "updates/2026-11-12": "Progress and continuation, 12 November 2026",
    "updates/2026-11-11": "Progress and continuation, 11 November 2026",
    "updates/2026-11-09": "Historical status snapshot, 9 November 2026",
    "policies": "Recorded project rules and verification policies",
    "design/architecture": "Architecture, shortcut repair, engine refactor",
    "design/engine-catalogue": "Engine catalogue, scheduling and optimizer designs",
    "design/step4-extensions": "November step-4 follow-up designs",
    "history/early-work": "Original NPU development plans and prior stages",
    "history/b5-implementation": "B5 implementation and validation log, chronological",
    "history/coverage": "Engine coverage and gap analysis",
    "history/step7-dw": "Step 7 dW work, gradients and continued execution",
}

TODAY_PARTS = [
    "gradient-expressions-and-hardware",
    "bounded-gradient-views",
    "cross-order-field-and-row-gradients",
    "gradient-field-adapters",
    "column-fields-and-projections",
    "spatial-phases-and-dw",
    "strided-fields-and-registration",
    "future-expressions",
    "saved-and-backward-fields",
]
B5_PARTS = [
    "cold-result-publication",
    "shared-input-execution-and-host-cache",
    "host-view-reproduction-and-context",
    "image-identity-and-replay",
    "linked-code-cold-result-debugging",
    "resource-packets-and-row-extents",
    "producer-rows-and-storage-recipes",
    "optimizer-policy-and-transposed-dx",
    "upsample-and-graph-provenance",
    "program-provenance-and-prepared-owner",
    "common-prepared-execution",
    "selected-reads-and-fresh-state",
    "event-timeline-and-read-bounds",
    "after-node-scheduling-and-optimizer-nodes",
    "optimizer-node-integration",
    "optimizer-state-context",
    "gradient-demand-and-preparation",
    "gradient-repacking-and-coefficients",
    "forward-handler-retirement",
    "internal-rows-and-epilogue",
    "forward-candidates-and-matrix-rows",
    "normal-program-mode-and-tap-recipes",
    "tap-recipes-and-pooling",
    "pooling-and-dw-geometry",
    "dw-metadata-and-stream-needs",
    "image-request-probe-and-bootstrap",
    "image-bootstrap-and-forward-schedule",
    "forward-schedule-and-unary-proofs",
    "unary-arithmetic",
    "projected-unary-exports",
    "window-output-and-register-spills",
]

def sha(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()

def slug(x: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"^#+\s*", "", x).lower()).strip("-")[:52].rstrip("-") or "notes"

def group(line: int) -> str:
    if line == 1: return "design/architecture"
    if line == 3: return "updates/2026-11-16"
    if line == 151: return "updates/2026-11-15"
    if line == 221: return "updates/2026-11-14"
    if line in (251,274,280,287,311): return "updates/2026-11-13"
    if line == 294: return "policies"
    if line == 333: return "updates/2026-11-12"
    if line == 348: return "updates/2026-11-11"
    if 369 <= line <= 673: return "design/architecture"
    if 674 <= line <= 988: return "design/engine-catalogue"
    if 989 <= line <= 1165: return "history/early-work"
    if 1166 <= line <= 2483: return "history/b5-implementation"
    if line == 2484: return "updates/2026-11-09"
    if 2513 <= line <= 2557: return "design/step4-extensions"
    if 2558 <= line <= 2609: return "history/coverage"
    if 2610 <= line <= 2761: return "history/step7-dw"
    if line == 2762: return "policies"
    if line in (2766,2777): return "updates/2026-11-11"
    raise ValueError(f"No category for original line {line}")

def mkchunks(lines, source_start):
    chunks=[]
    buf=[]
    nbytes=0
    first=source_start
    for offset,line in enumerate(lines):
        line_no=source_start+offset
        b=len(line.encode("utf-8"))
        # Prefer splitting at complete bullet boundaries.
        if buf and (nbytes >= LIMIT and line.startswith(("- ", "## ", "### ", "1. "))) or (buf and nbytes+b>LIMIT+5_000):
            chunks.append((first,line_no-1,"".join(buf).encode("utf-8")))
            buf=[]
            nbytes=0
            first=line_no
        buf.append(line)
        nbytes+=b
    if buf:chunks.append((first,source_start+len(lines)-1,"".join(buf).encode("utf-8")))
    return chunks

def part_label(section_line, part_idx):
    if section_line == 3 and part_idx < len(TODAY_PARTS):
        return TODAY_PARTS[part_idx]
    if section_line == 1210 and part_idx < len(B5_PARTS):
        return B5_PARTS[part_idx]
    return f"chronological-{part_idx+1:02d}"

def run():
    if not SOURCE.is_file():
        raise RuntimeError(f"Missing source: {SOURCE}")
    raw=SOURCE.read_bytes()
    if len(raw)<1_000_000 or not raw.startswith(b"# Plan: composable NPU"):
        raise RuntimeError("Source does not look like the original large plan. Aborting.")
    src=raw.decode("utf-8")
    lines=src.splitlines(keepends=True)
    starts=[]
    for i,line in enumerate(lines):
        if re.match(r"^#{1,6}\s+\S",line):
            starts.append((i, len(line)-len(line.lstrip("#")),line.strip()))
    if len(starts)<50:raise RuntimeError("Missing expected source headings")

    ROOT.mkdir(parents=True,exist_ok=True)
    source_time=dt.datetime.fromtimestamp(SOURCE.stat().st_mtime).strftime("%Y%m%d-%H%M%S")
    archive=ROOT/"archive"/f"original-{source_time}.md"
    archive.parent.mkdir(parents=True,exist_ok=True)
    if archive.exists() and archive.read_bytes()!=raw:
        raise RuntimeError("Archive exists with mismatching bytes")
    archive.write_bytes(raw)

    manifest={"source":"~/.claude/plans/typed-greeting-shore.md",
              "archive":archive.relative_to(ROOT).as_posix(),
              "original_sha256":sha(raw),
              "original_bytes":len(raw),
              "original_lines":len(lines),
              "created_at":dt.datetime.now(dt.timezone.utc).isoformat(),
              "sections":[]}
    grouped={g:[] for g in GROUPS}
    allparts=[]
    for j,(start,depth,title) in enumerate(starts):
        last=starts[j+1][0] if j+1<len(starts) else len(lines)
        line=start+1
        g=group(line)
        secbase=f"{j+1:03d}-{slug(title)}"
        chunks=mkchunks(lines[start:last],line)
        parts=[]
        for n,(f,l,payload) in enumerate(chunks):
            if len(chunks)==1:
                path=pathlib.Path(g)/f"{secbase}.md"
            else:
                path=pathlib.Path(g)/secbase/f"part-{n+1:02d}-{part_label(line,n)}.md"
            out=ROOT/path
            out.parent.mkdir(parents=True,exist_ok=True)
            out.write_bytes(payload)
            info={"path":path.as_posix(),"from_line":f,"to_line":l,"bytes":len(payload),"sha256":sha(payload)}
            parts.append(info)
            allparts.append(info)
        sect={"heading":title,"level":depth,"start_line":line,"end_line":last,"group":g,"parts":parts}
        manifest["sections"].append(sect)
        grouped[g].append(sect)

    assembled=b"".join((ROOT/p["path"]).read_bytes() for p in allparts)
    if assembled != raw:raise RuntimeError("LOSSLESS ROUNDTRIP FAILED")
    manifest_path=ROOT/"archive"/"manifest.json"
    manifest_path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

    for g,sects in grouped.items():
        out=[f"# {GROUPS[g]}","",
             "Original text has been preserved without rewording. Read only the relevant topic or dated update.",
             "The source line numbers refer to the immutable full archive.","",
             "| Original lines | Topic | Parts | Size |",
             "|---|---|---:|---:|"]
        for sec in sects:
            source_label=re.sub(r"^#+\s*", "", sec["heading"]).replace("|","/")
            first=sec["parts"][0]["path"]
            link=pathlib.Path(first).relative_to(g).as_posix()
            n=sum(p["bytes"] for p in sec["parts"])
            out.append(f"| {sec['start_line']}–{sec['end_line']} | [{source_label}](./{link}) | {len(sec['parts'])} | {n/1024:.1f} KB |")
            if len(sec["parts"])>1:
                for i,p in enumerate(sec["parts"]):
                    link=pathlib.Path(p["path"]).relative_to(g).as_posix()
                    label=pathlib.Path(link).stem.replace("part-","").replace("-"," ")
                    out.append(f"| {p['from_line']}–{p['to_line']} | ↳ [{label}](./{link}) | | {p['bytes']/1024:.1f} KB |")
        if (ROOT / g / "notes.md").is_file():
            out.extend(["", "**New progress after migration:** [notes.md](./notes.md)."])
        depth_back = "../" * len(pathlib.PurePosixPath(g).parts)
        out+=["",f"**Historical evidence is not a current task order.** Consult [CURRENT.md]({depth_back}CURRENT.md) and [POLICIES.md]({depth_back}POLICIES.md) first.",""]
        (ROOT/g/"README.md").write_text("\n".join(out),encoding="utf-8")
    print(json.dumps({"result":"pass","source_bytes":len(raw),"sections":len(starts),"chunks":len(allparts),
                       "sha256":sha(raw),"source_archive":str(archive),
                       "output_root":str(ROOT),"index_paths":[str(ROOT/g/"README.md") for g in GROUPS]},
                      indent=2))
if __name__=="__main__":
    run()
