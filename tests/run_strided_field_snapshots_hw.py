"""Strided saved field expressions share one immutable root per field."""
from pathlib import Path
import runpy
import sys

sys.argv[1:1]=['--partial','--strided','--consume-rows']
runpy.run_path(str(Path(__file__).with_name('run_state_field_snapshots_hw.py')),run_name='__main__')
