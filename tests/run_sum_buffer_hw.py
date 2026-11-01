"""Check prefetched coefficient slots on prebuilt shared or legacy images."""
import argparse
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("probe", type=Path)
parser.add_argument("caches", nargs="+", type=Path)
args = parser.parse_args()
key = "g15_w38_c2_s2x128-2x128_p_a2"
for cache in args.caches:
    image = cache / "conv3x3w-coef+epilogue.xclbin"
    stream = cache / (key + ".bin")
    if not image.is_file() or not stream.is_file():
        raise SystemExit(f"Prebuild {key} and its coef+epilogue image in {cache}")
    print(cache, flush=True)
    subprocess.run([str(args.probe.resolve()), str(image), str(stream)], check=True, timeout=90)
