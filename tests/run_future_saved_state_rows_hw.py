"""Exercise independently declared gradient, original input and saved buffer fields."""
from pathlib import Path
import runpy
import sys

sys.argv[1:1]=['--consumer','log_sigmoid']
runpy.run_path(str(Path(__file__).with_name('run_future_state_rows_hw.py')),run_name='__main__')
