"""Retain independently shaped partial field reads across a later optimizer write."""
from pathlib import Path
import runpy
import sys

sys.argv[1:1]=['--partial','--consume-rows']
if '--case' not in sys.argv:sys.argv.extend(['--case','flat','--case','native'])
runpy.run_path(str(Path(__file__).with_name('run_state_field_snapshots_hw.py')),run_name='__main__')
