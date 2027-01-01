"""Stage the manuscript artwork, TeX tables and numerical commands together."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parents[1]
RESULTS = Path("results/results.json")
COMMANDS = Path("generated/results_commands.tex")
REFUSALS = Path("generated/tables/scaffold_refusals.tex")
DEFINITIONS = (
    "epistemic_nodes",
    "epistemic_edges",
    "productive_motifs",
    "reasoning_breakdowns",
    "per_trace_checks",
)
EXTENDED = "environment-reasoning-vignettes-workflow-style"
# These standalone cost plots are exported as PDFs only.
COST_PLOTS = (
    "pass5-vs-trace-cost-best-agent-per-release.pdf",
    "average-across-agents.pdf",
)
# Paths without extensions. Figure 4 retains its historical filename in the paper.
ARTWORK = {
    "overview/fig1-overview": "fig1-overview",
    "performance/fig2-performance": "fig2-performance",
    "epistemic-annotation/epistemic-annotation-five-panel-categories": None,
    "hypothesis-falsification/fig4-evidence": "fig5-evidence",
    "epistemic-scaffold/scaffold-and-trial-feedback": None,
    f"extended-data-1/{EXTENDED}": f"extended_data/{EXTENDED}",
}


def manuscript_results(current, incoming):
    """Preserve paper-only commands, tables and their order on every refresh."""
    groups = {r["id"].partition(".")[0] for r in incoming["results"]}
    entries = [
        r for r in current["results"] if r["id"].partition(".")[0] not in groups
    ] + incoming["results"]
    source = current["source"].copy()
    for group in groups:
        source[group] = incoming["source"][group]
    if entries != current["results"] or source != current["source"]:
        source.update(incoming["source"])
    incoming_tables = {t["id"] for t in incoming.get("tables", [])}
    tables = [t for t in current.get("tables", []) if t["id"] not in incoming_tables]
    return {
        **current,
        "source": source,
        "results": entries,
        "tables": tables + incoming.get("tables", []),
    }


def prepare(paper, stage):
    """Validate the entire export in a temporary directory, including for check_paper."""
    snapshot = stage / RESULTS
    original = json.loads((paper / RESULTS).read_text(encoding="utf-8"))
    data = manuscript_results(
        original, json.loads(snapshot.read_text(encoding="utf-8"))
    )
    snapshot.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if (stage / REFUSALS).read_bytes() != (
        HERE / "epistemic-scaffold/scaffold_refusals.tex"
    ).read_bytes():
        raise ValueError("The paper and standalone refusal tables differ")

    # The paper's own validator checks Figure 2, the appendix PDFs, scalar
    # digests, table references and command collisions before any installation.
    for table in original.get("tables", []):
        path = Path(table["path"])
        if path == REFUSALS:
            continue
        if path.parts[:1] != ("generated",) or ".." in path.parts:
            raise ValueError(f"Unexpected paper table path {path}")
        (stage / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(paper / path, stage / path)
    subprocess.run(
        [sys.executable, paper / "scripts/results_build.py"], cwd=stage, check=True
    )
    assets = [
        RESULTS,
        COMMANDS,
        REFUSALS,
        Path("tables/epistemic_prevalence_by_environment.tex"),
    ]
    assets.extend(
        sorted(p.relative_to(stage) for p in (stage / "figures/appendix").iterdir())
    )
    for name in DEFINITIONS:
        path = Path("tables") / f"{name}.tex"
        shutil.copyfile(HERE / "epistemic-annotation" / path.name, stage / path)
        assets.append(path)
    for filename in COST_PLOTS:
        path = Path("figures/cost-frontier") / filename
        (stage / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / "cost-frontier" / filename, stage / path)
        assets.append(path)
    for src, dst in ARTWORK.items():
        for suffix in (".pdf", ".svg"):
            path = Path("figures") / ((dst or src) + suffix)
            (stage / path).parent.mkdir(parents=True, exist_ok=True)
            source = HERE / (src + suffix)
            if (stage / path).exists():
                if (stage / path).read_bytes() != source.read_bytes():
                    raise ValueError(
                        f"{path} differs from the validated results export"
                    )
            else:
                shutil.copyfile(source, stage / path)
            assets.append(path)
    return assets


def sync(paper, stage, *, check):
    changes = []
    for path in prepare(paper, stage):
        rendered = (stage / path).read_bytes()
        dest = paper / path
        if not dest.is_file() or dest.read_bytes() != rendered:
            changes.append(path)
    if check and changes:
        raise SystemExit("Stale paper files:\n" + "\n".join(map(str, changes)))
    for path in changes:
        dest = paper / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            tmp.write((stage / path).read_bytes())
        updated = Path(tmp.name)
        updated.chmod(0o644)
        updated.replace(dest)
        sys.stdout.write(f"Updated {dest}\n")
    sys.stdout.write(
        "Verified Figures 1 to 5, both cost plots, Extended Data 1, Figures S1 to S13, Tables S1 to S7 and figure commands.\n"
    )
