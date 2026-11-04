"""Guard compiler cache invalidation without importing PyTorch or IRON."""
import ast
import os
import tempfile
from pathlib import Path
import unittest

from xdna_tools.design_sources import design_sources, program_source_identity


DESIGNS = Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"


class DesignSourcesTest(unittest.TestCase):
    def test_program_source_identity_tracks_every_compiler_input(self):
        with tempfile.TemporaryDirectory() as folder:
            # Keep the relative layout: shared native headers live beside _designs.
            directory = Path(folder) / "_designs"
            for source in design_sources(DESIGNS, "shared_program"):
                target = directory / os.path.relpath(source, DESIGNS)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read_bytes())
            first = program_source_identity(directory)
            self.assertEqual(first, program_source_identity(DESIGNS))
            source = directory / "program_catalogue.py"
            source.write_text(source.read_text() + "\n# changed contract\n")
            self.assertNotEqual(first, program_source_identity(directory))

    def test_transitive_local_imports_are_hashed(self):
        for family in ("conv3x3w", "conv3x3w_dw", "adam", "weight_update", "window_shared", "shared_program"):
            sources = design_sources(DESIGNS, family)
            pending = [sources[0]]
            visited = set()
            while pending:
                source = pending.pop()
                if source in visited:
                    continue
                visited.add(source)
                self.assertIn(source, sources, f"{family}: untracked compiler source {source.name}")
                for node in ast.walk(ast.parse(source.read_text())):
                    modules = []
                    if isinstance(node, ast.Import):
                        modules = [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        modules = [node.module]
                    for module in modules:
                        local = DESIGNS / (module.replace(".", "/") + ".py")
                        if local.is_file():
                            pending.append(local)


if __name__ == "__main__":
    unittest.main()
