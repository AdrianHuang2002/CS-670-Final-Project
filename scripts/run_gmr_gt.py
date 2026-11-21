#!/usr/bin/env python3
"""Run the GMR stage using an existing human reference in the gmr environment."""
import subprocess
import sys
from pathlib import Path

script = Path(__file__).with_name("run_gt_baseline.py")
raise SystemExit(subprocess.call([sys.executable, str(script), "--stage", "gmr", *sys.argv[1:]]))
