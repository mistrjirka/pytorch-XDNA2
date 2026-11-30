"""The shared program identity must cover every local design dependency.

Program images and cached kernel objects are keyed by design_sources(). A
local import or #include missing from that list lets an edited file run
against a stale image or object, so derive the closure from the sources.
"""
import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xdna_tools.design_sources import design_sources  # noqa: E402

DESIGNS = ROOT / "xdna_train" / "_designs"
INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)


def local_dependencies(path):
    if path.suffix == ".py":
        names = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names.add(node.module.split(".")[0])
        candidates = [DESIGNS / f"{name}.py" for name in names]
    else:
        candidates = [(path.parent / name) for name in INCLUDE.findall(path.read_text())]
    return {c.resolve() for c in candidates if c.is_file()}


class DesignSourcesClosureTest(unittest.TestCase):
    def test_shared_program_lists_every_local_dependency(self):
        listed = {p.resolve() for p in design_sources(DESIGNS, "shared_program")}
        # Kernel sources named by KernelSpec are compiled by name, not
        # imported; a listed design must also list its kernel translation unit.
        missing = {}
        for path in sorted(listed):
            if not path.is_file():
                continue
            needed = local_dependencies(path)
            if path.suffix == ".py" and (kernel := path.with_name(path.stem + "_kernel.cc")).is_file():
                if re.search(rf"\b{re.escape(kernel.name)}\b|KernelSpec\(", path.read_text()):
                    needed.add(kernel.resolve())
            for dependency in needed - listed:
                missing.setdefault(dependency.name, []).append(path.name)
        self.assertEqual(missing, {}, "design_sources('shared_program') misses local dependencies")


if __name__ == "__main__":
    unittest.main()
