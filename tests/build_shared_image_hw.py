"""Build requested engine sets without a mandatory window computation."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "xdna_train/_designs")]
from shared_engines import dw_engine, optimizer_engine
from shared_program import build_program_stream

ap = argparse.ArgumentParser()
ap.add_argument("output", type=Path)
ap.add_argument("engines", choices=("dw", "state", "dw+state"))
args = ap.parse_args()
providers = {"dw": dw_engine, "state": optimizer_engine}
engines = tuple(providers[name]() for name in args.engines.split("+"))
types = (np.ndarray[(16,), np.dtype[np.uint8]],) * 5
build_program_stream(args.output, engines, types,
                     lambda program, dma, *arguments: program.select_engine(engines[0].name), "probe", keep_prj=True)
print("IMAGE BUILT", args.engines)
