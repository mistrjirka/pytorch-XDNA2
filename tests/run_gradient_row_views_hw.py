"""Bounded completed-row gradient reads cross real physical channel planes."""
from pathlib import Path
import runpy
import sys

sys.argv[1:1]=['--view']
runpy.run_path(str(Path(__file__).with_name('run_row_gradients_hw.py')),run_name='__main__')
