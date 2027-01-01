"""Draw supplementary Figure S1 from the annual OpenAlex counts.

python figures/openalex/draw_publications.py --paper-dir corral-paper
"""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from figures.openalex.openalex_results import openalex_from_hf
from figures.scripts.export_paper_results import publish_figure

HERE = Path(__file__).resolve().parent
PLOTTER = HERE / "plot_ai_scientists_yearly.py"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    pdf = args.output_dir / "yearly_strict_vs_expanded.pdf"
    counts = args.output_dir / "yearly_counts.csv"
    source, entries = openalex_from_hf(counts=counts)
    subprocess.run(
        [sys.executable, PLOTTER, "--counts", counts, "--comparison-output", pdf],
        check=True,
    )
    source.update(
        plot_script_sha256=hashlib.sha256(PLOTTER.read_bytes()).hexdigest(),
    )
    publish_figure(
        args.paper_dir,
        "openalex",
        __file__,
        entries,
        pdf,
        source=source,
        snapshot=args.output_dir / "openalex.json",
    )
