"""A strided host leaf feeds its NPU consumer without materializing the expression."""
from pathlib import Path
import runpy
import sys

sys.argv[1:1]=['--boundary']
runpy.run_path(str(Path(__file__).with_name('run_strided_lazy_sources.py')),run_name='__main__')
