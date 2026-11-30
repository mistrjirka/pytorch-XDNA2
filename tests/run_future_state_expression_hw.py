"""A future optimizer field supplies one functional expression and its NPU prologue."""
from pathlib import Path
import runpy
import sys

sys.argv[1:1]=['--consumer','forward','--expression','leaky']
runpy.run_path(str(Path(__file__).with_name('run_future_state_rows_hw.py')),run_name='__main__')
