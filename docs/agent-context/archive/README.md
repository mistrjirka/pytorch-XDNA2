# Exact original-plan archive

The original **1,158,182-byte** Claude Code plan is saved as [original-20261116-133035.md](./original-20261116-133035.md).

SHA-256:

```text
0c6ad7f8d445eaa4f7aef6cc86186fb0371d3e280906f7f2c852e4f9c3d2a6e2
```

The [manifest](./manifest.json) maps 81 original heading sections to 130 immutable leaf files. It lists source line ranges, byte sizes, and checksums. Concatenating those leaf files in manifest order reproduces the original **byte for byte**, including blank lines.

From the repository root:

```bash
python3 -B docs/agent-context/tools/verify_archive.py
python3 -B docs/agent-context/tools/verify_archive.py --output /tmp/recovered-npu-plan.md
```

Do not replace the small Claude plan pointer with the recovered giant file unless restoring it is explicitly intended.
