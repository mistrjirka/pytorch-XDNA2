"""Guard compiler cache invalidation without importing PyTorch or IRON."""
import ast
import hashlib
from pathlib import Path
import unittest

from xdna_tools.design_sources import design_sources


DESIGNS = Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"


def fingerprint(sources):
    h = hashlib.sha256()
    for source in sources:
        h.update(source.read_bytes())
    return h.hexdigest()


class DesignSourcesTest(unittest.TestCase):
    def test_transitive_local_imports_are_hashed(self):
        for family in ("conv3x3w", "conv3x3w_dw", "adam"):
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

    def test_unextracted_family_cache_identities_stay_valid(self):
        for family in ("conv3x3w_dw", "adam"):
            old = (DESIGNS / f"{family}.py", DESIGNS / f"{family}_kernel.cc")
            self.assertEqual(fingerprint(old), fingerprint(design_sources(DESIGNS, family)))


if __name__ == "__main__":
    unittest.main()
