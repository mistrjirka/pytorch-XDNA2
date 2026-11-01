"""Check a measured program's context leases using the prebuilt shim probe."""
import json
from pathlib import Path
import subprocess
import sys

metadata = json.loads(Path(sys.argv[1]).read_text())
subprocess.run([metadata["probe"], metadata["image"], metadata["stream"], metadata["source"], metadata["request"], metadata["abi"],
                *(str(size) for size in metadata["bytes"])], check=True, timeout=90)
