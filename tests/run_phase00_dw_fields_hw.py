"""Stride-two 1x1 dW captures sampled state fields before overwrite."""
from pathlib import Path
import runpy
import sys

sys.argv[1:1]=['--kernel','1','--stride','2']
runpy.run_path(str(Path(__file__).with_name('run_dw_state_field_inputs_hw.py')),run_name='__main__')
