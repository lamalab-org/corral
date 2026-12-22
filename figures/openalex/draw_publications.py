"""Draw supplementary Figure S1 from the annual OpenAlex counts.

python figures/openalex/draw_publications.py --paper-dir corral-paper
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLOTTER = ROOT / "analysis/openalex/plot_ai_scientists_yearly.py"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    pdf = args.output_dir / "yearly_strict_vs_expanded.pdf"
    if args.paper_dir is None:
        subprocess.run(
            [
                sys.executable,
                PLOTTER,
                "--counts",
                HERE / "yearly_counts.csv",
                "--comparison-output",
                pdf,
            ],
            check=True,
        )
    else:
        # The paper's build runs the same plotter and records the PDF checksum
        # alongside the counts and macros. Keep that transaction intact.
        subprocess.run(
            [
                sys.executable,
                "scripts/results_build.py",
                "--corral-root",
                ROOT,
                "--refresh",
            ],
            cwd=args.paper_dir,
            check=True,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.paper_dir / "figures/appendix" / pdf.name, pdf)
