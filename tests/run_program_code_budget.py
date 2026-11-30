"""Build the real regression images and verify their linked core budgets, without an NPU.

Run from tests/ with the managed IRON Python and PYTHONPATH=.:../xdna_train/_designs.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from engine_catalogue import ProgramSelection
from program_catalogue import (
    FloatBNRequest, FloatLossRequest, MaxPoolStripeRequest, ParameterPackRequest,
    ProgramRequest, WindowRequest,
)
from program_streams import build_catalogue_image


class ProgramCodeBudgetTest(unittest.TestCase):
    def test_linked_images_fit(self):
        combinations = (
            (WindowRequest(ProgramSelection(("conv",), ("prologue", "epilogue"))),),
            (WindowRequest(ProgramSelection(("conv", "coef"), ("prologue", "stats"))),),
            (ParameterPackRequest(), FloatLossRequest(("frame",))),
            (MaxPoolStripeRequest(), FloatBNRequest()),
        )
        with TemporaryDirectory(prefix="xdna-code-budget-") as tmp:
            for engines in combinations:
                request = ProgramRequest(engines)
                with self.subTest(request=request.to_dict()):
                    directory, _ = build_catalogue_image(Path(tmp), request)
                    report = json.loads((directory / "program.resources.json").read_text())
                    self.assertTrue(report["code_verified"] and report["stack_verified"])
                    self.assertLessEqual(max(core["code_end"] for core in report["cores"]), report["code_limit"])
                    self.assertTrue((directory / "program.xclbin").is_file())


if __name__ == "__main__":
    unittest.main()
