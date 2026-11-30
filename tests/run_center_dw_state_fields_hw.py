"""The center-tap dW recipe keeps original field input ownership."""
from pathlib import Path
import runpy
import sys

sys.argv[1:1]=['--kernel','1']
runpy.run_path(str(Path(__file__).with_name('run_dw_state_field_inputs_hw.py')),run_name='__main__')
