"""A future strided field read remains a lazy forward input."""
from pathlib import Path
import runpy
import sys

sys.argv[1:1]=['--consumer','forward','--expression','leaky','--view','channel']
runpy.run_path(str(Path(__file__).with_name('run_future_state_rows_hw.py')),run_name='__main__')
