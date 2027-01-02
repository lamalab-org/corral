"""Intermediate WetLab replay files. Only the expanded panel is exported."""

import os
from pathlib import Path

from analysis.hypothesis_falsification.trajectory import ROOT

OUT = Path(
    os.environ.get("CORRAL_PILOT_OUTPUT", ROOT / ".corral/scientific-efficiency/wetlab")
)
