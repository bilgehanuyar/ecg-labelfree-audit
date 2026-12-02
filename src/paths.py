"""Central path configuration.

ECG_ROOT : project root containing data_proc/ and results/ (default: repository root)
ECG_DATA : directory with the raw downloaded datasets (default: <ECG_ROOT>/data_raw)
The original analysis ran with ECG_ROOT=/home/claude/proj and ECG_DATA=/home/claude/data.
"""
import os
ROOT = os.environ.get('ECG_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get('ECG_DATA', os.path.join(ROOT, 'data_raw'))
