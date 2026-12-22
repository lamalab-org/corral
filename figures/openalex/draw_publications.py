"""Draw supplementary Figure S1 from the annual OpenAlex counts.

python figures/openalex/draw_publications.py --paper-dir corral-paper
"""

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.openalex.openalex_results import openalex_results
from scripts.export_paper_results import publish_figure

HERE = Path(__file__).resolve().parent
PLOTTER = HERE.parents[1] / "analysis/openalex/plot_ai_scientists_yearly.py"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    pdf = args.output_dir / "yearly_strict_vs_expanded.pdf"
    # Freeze one copy for both the plotted points and paper commands.
    with TemporaryDirectory() as tmp:
        counts = Path(tmp) / "yearly_counts.csv"
        shutil.copyfile(HERE / counts.name, counts)
        source, entries = openalex_results(counts)
        subprocess.run(
            [sys.executable, PLOTTER, "--counts", counts, "--comparison-output", pdf],
            check=True,
        )
    if args.paper_dir is not None:
        source.update(
            annual_counts="figures/openalex/yearly_counts.csv",
            plot_script_sha256=hashlib.sha256(PLOTTER.read_bytes()).hexdigest(),
        )
        publish_figure(
            args.paper_dir, "openalex", __file__, entries, pdf, source=source
        )
