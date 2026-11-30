"""Program proposals are independent of IRON and network shapes."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from shared_program import ImageEngine, MemoryKind, ProgramMemoryConflict, place_program
from stage_storage import FrameStorage, StageStorage, StorageType as T


def engine(name, frame_bytes=1024, stack=512, words=6, persistent=64, depth=2):
    storage = lambda stack: StageStorage(name, (FrameStorage("in", (frame_bytes,), T.BYTE),), stack)
    return ImageEngine(name, name, storage(stack), storage(0), persistent, words, depth, lambda: None)


class SharedProgramTest(unittest.TestCase):
    def test_drained_stages_alias_arena_instead_of_summing_frames(self):
        proposal = place_program((engine("a", 40000), engine("b", 45000, stack=1024)))
        self.assertEqual(proposal.core.arena_bytes, 45056)
        self.assertEqual(proposal.core.stack_bytes, 1024)
        self.assertEqual(proposal.core.stage("a").frames[0].offset, proposal.core.stage("b").frames[0].offset)
        self.assertEqual(proposal.parameter_count, 7)

    def test_resource_observations_can_rebudget_an_old_reservation(self):
        engines = (engine("a", 60000, stack=8192, words=63, persistent=1392),)
        conflict = place_program(engines)
        self.assertIsInstance(conflict, ProgramMemoryConflict)
        self.assertEqual(conflict.memory, MemoryKind.CORE)
        fitted = place_program(engines, stack_bytes=1024)
        self.assertLessEqual(fitted.core.required_bytes, 65536)
        self.assertEqual(fitted.selector, 63)

    def test_full_engine_rtp_prefix_does_not_include_selector(self):
        proposal = place_program((engine("window", words=64), engine("other")))
        self.assertEqual(proposal.selector, 64)
        self.assertEqual(proposal.parameter_count, 65)
        self.assertGreaterEqual(proposal.core.persistent_bytes, 32 + 4 * 65)

    def test_static_identity_changes_with_placement_variant_and_dispatch_order(self):
        a, b = engine("a"), engine("b")
        base = place_program((a, b))
        self.assertEqual(base.identity, place_program((a, b)).identity)
        self.assertNotEqual(base.identity, place_program((b, a)).identity)
        self.assertNotEqual(base.identity, place_program((replace(a, variant="other"), b)).identity)
        self.assertNotEqual(base.identity, place_program((a, b), stack_bytes=256).identity)
        self.assertNotEqual(base.identity, place_program((engine("a", 2048), b)).identity)

    def test_invalid_dispatch_and_duplicate_engines_fail_before_placement(self):
        for engines in ((), (engine("a"), engine("a"))):
            with self.subTest(engines=engines), self.assertRaises(ValueError):
                place_program(engines)
        for options in ({"words": 65}, {"depth": 16}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                engine("a", **options)


if __name__ == "__main__":
    unittest.main()
