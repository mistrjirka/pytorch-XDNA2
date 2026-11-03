"""Build requested engine sets without a mandatory window computation."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "xdna_train/_designs")]
from shared_engines import dw_engine, optimizer_engine
from shared_program import build_program_image

ap = argparse.ArgumentParser()
ap.add_argument("output", type=Path)
ap.add_argument("engines", choices=("dw", "state", "dw+state"))
args = ap.parse_args()
providers = {"dw": dw_engine, "state": optimizer_engine}
engines = tuple(providers[name]() for name in args.engines.split("+"))
build_program_image(args.output, engines, keep_prj=True)
print("IMAGE BUILT", args.engines)
