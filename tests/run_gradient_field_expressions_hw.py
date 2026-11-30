"""Declared activation copies hand real field-expression rows to optimizer G."""
from pathlib import Path
import runpy
import sys

sys.argv[1:1]=['--view','--expression','leaky']
runpy.run_path(str(Path(__file__).with_name('run_state_field_gradients_hw.py')),run_name='__main__')
