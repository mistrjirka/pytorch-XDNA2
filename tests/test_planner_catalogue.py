"""The planner catalogue must name only fragments and stage kinds the
compiler side and the C++ planner implement."""
from pathlib import Path
import re
import sys
import unittest
import unittest.mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xdna_train import planner_catalogue as pc
import window_program


class PlannerCatalogueTest(unittest.TestCase):
    def test_fragments_match_the_compiled_programs(self):
        self.assertEqual(pc.FRAGMENTS, window_program.FRAGMENTS)

    def test_every_check_and_source_is_one_the_planner_dispatches(self):
        # The loader rejects names outside kChecks / kGradientSources; each of
        # those must have its dispatch branch, so no listed name is dead.
        d = Path(__file__).resolve().parents[1] / "xdna_train/_native"
        native = "".join(f.read_text() for f in [d / "torch_xdna_device.cpp", *sorted(d.glob("*.inc"))])
        listed = {name: set(re.findall(r'"(\w+)"', re.search(name + r" = \{(.*?)\};", native, re.S)[1]))
                  for name in ("kChecks", "kGradientSources")}
        for entry in pc.LOWERINGS:
            self.assertIn(entry["check"], listed["kChecks"])
            self.assertLessEqual({f["source"] for f in entry.get("gradient_forms", ())}, listed["kGradientSources"])
        for check in listed["kChecks"]:
            self.assertIn(f'check == "{check}"', native)
        for source in listed["kGradientSources"]:
            self.assertIn(f'source == "{source}"', native)

    def test_an_op_with_two_lowerings_is_rejected(self):
        twice = (*pc.LOWERINGS, dict(pc.LOWERINGS[0], name="again"))
        with unittest.mock.patch.object(pc, "LOWERINGS", twice), self.assertRaisesRegex(ValueError, "two lowerings"):
            pc.catalogue()

    def test_unknown_fragment_or_stage_kind_is_rejected(self):
        for field, value, reason in (("needs", ("missing",), "fragments"), ("stages", ("missing",), "stage kinds")):
            bad = (dict(pc.LOWERINGS[0], **{field: value}), *pc.LOWERINGS[1:])
            with self.subTest(field=field), unittest.mock.patch.object(pc, "LOWERINGS", bad), \
                    self.assertRaisesRegex(ValueError, reason):
                pc.catalogue()

    def test_executor_of_an_unknown_profile_is_rejected(self):
        bad = dict(pc.EXECUTORS, fwd={"profile": "missing"})
        with unittest.mock.patch.object(pc, "EXECUTORS", bad), self.assertRaisesRegex(ValueError, "unknown profile"):
            pc.catalogue()

    def test_shared_families_name_their_image(self):
        # device.py configures these families from shared_image: a family
        # missing from the profiles would get its own program silently.
        self.assertEqual(pc.shared_image("conv3x3w_dw"), ("weight_update", "dw"))
        self.assertEqual(pc.shared_image("adam"), ("weight_update", "adam"))
        self.assertEqual(pc.shared_image("conv3x3w"), ("", ""))


if __name__ == "__main__":
    unittest.main()
