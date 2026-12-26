"""Contract between the figure scripts and the paper's JSON snapshot."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.export_paper_results import (
    RESULTS,
    ROOT,
    count,
    load_results,
    main,
    percent,
    publish_figure,
)


def test_main_falsification_matches_the_supplementary_breakdown():
    """S8 adds AI Scientist. The remaining submissions match the two main cohorts."""
    data = ROOT / "figures/hypothesis-falsification/data"
    with (data / "falsification_by_agent.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["agent"] != "ai-scientist"]
    with (data / "challenge_summary.csv").open(newline="") as stream:
        summary = {r["environment"]: r for r in csv.DictReader(stream)}
    for env in ("WetLab", "Spectra"):
        for field in (
            "resolved",
            "failed_resolved",
            "failed_total",
            "checked_failures",
            "conflict",
        ):
            total = sum(int(r[field]) for r in rows if r["environment"] == env)
            assert total == int(summary[env][field])


def test_main_figure_units_and_intervals():
    pytest.importorskip("lama_aesthetics")
    from scripts.main_figure_results import (
        estimates,
        falsification_results,
        frontier_results,
    )

    rate, low, high = estimates("test", "Rate", (12.5, 5, 20))
    assert (low["value"], rate["value"], high["value"]) == (0.05, 0.125, 0.2)
    assert rate["formatted"] == r"12.5\%"
    gap, low, high = estimates("test", "Gap", (-1.5, -4, 1), gap=True)
    assert (low["value"], gap["value"], high["value"]) == (-4, -1.5, 1)
    assert gap["unit"] == "percentage_points"

    evidence = {r["command"]: r["value"] for r in falsification_results()}
    for env in ("WetLab", "Spectra", "Psyco"):
        prefix = "Evidence" + env
        assert evidence[prefix + "ConflictRate"] == (
            evidence[prefix + "Conflict"] / evidence[prefix + "CheckedFailures"]
        )
    frontier = {r["command"]: r for r in frontier_results()}
    for series in ("Best", "Average"):
        cost = frontier[f"Frontier{series}GPTSixOneCost"]
        assert cost["formatted"] == rf"\${cost['value']:.2f}"


def test_scaffold_performance_bootstrap(monkeypatch):
    """Compare panel c to exact draws for one variable stratum and two singletons."""
    pytest.importorskip("lama_aesthetics")
    import numpy as np
    from scripts.main_figure_results import metrics

    monkeypatch.setattr(metrics, "MODELS", ("other", metrics.OPUS_55))
    tasks = [("a", "1", "x"), ("a", "1", "y"), ("a", "2", "x"), ("b", "1", "x")]
    # Identical Epistemic and ReAct scores give a zero gap for every paired draw.
    # Native never passes. Removing task y for Opus leaves three singletons.
    scores = np.zeros((4, 2, 3))
    scores[:, :, 2] = 100 * np.array([[0, 1], [1, 0], [0.2, 0], [0.8, 1]]) ** 5
    scores[:, :, 0] = scores[:, :, 2]
    means, low, high = metrics.differences(tasks, {tasks[1]}, scores)
    np.testing.assert_array_equal(np.array([means, low, high])[:, :, 0], 0)

    first, opus = scores[:, 0, 2].mean(), 200 / 3
    np.testing.assert_allclose(means[:, 1], [first, opus, (first + opus) / 2])
    draws = np.random.default_rng(554).integers(2, size=(50_000, 2))
    se = (100 * draws.sum(axis=1) / 4).std(ddof=1)
    # The overall SE comes from the equally weighted replicate means.
    expected = [se, 0, se / 2]
    np.testing.assert_allclose((high - means)[:, 1], expected, atol=1e-9, rtol=1e-10)
    np.testing.assert_allclose((means - low)[:, 1], expected, atol=1e-9, rtol=1e-10)


def test_scaffold_category_comparison():
    """Count flags once and recover the original annotation variance components."""
    pytest.importorskip("lama_aesthetics")
    import numpy as np
    from scripts.main_figure_results import aggregate, metrics

    row = {f"pattern_{k}": 0 for k in aggregate.GROUPS["Graph breakdowns"]}
    row.update({f"check_{k}": "absent" for k in aggregate.GROUPS["Per-trace checks"]})
    row.update(
        pattern_untested_claim=3,
        check_insufficient_validation="uncertain",
        check_cheating_attempt="present",
        check_evaluation_shortcut="present",
    )
    flags = metrics.trial_flags(row)
    assert metrics.category_scores(flags) == [1 / 3, 0, 0, 0, 0, 0, 1]

    # Six tasks per environment let us check against the older, balanced design.
    scores = np.random.default_rng(42).integers(2, size=(12, 6, 3, 5, 7))
    summary = metrics.category_summary(scores, ["a"] * 6 + ["b"] * 6)
    cells = scores.transpose(1, 2, 0, 3, 4)
    reference = aggregate.variance_shares(cells.mean(axis=3), (cells**2).mean(axis=3))
    assert summary.variance.keys() == reference.keys()
    for factor, expected in reference.items():
        np.testing.assert_allclose(summary.variance[factor], expected)
    np.testing.assert_allclose(summary.rates, 100 * scores.mean(axis=(0, 1, 3)))

    # Unequal non-contiguous groups after refusal exclusions. The two tasks
    # from a contribute twice the weight of the single task from b.
    scores = np.array([0, 1, 1]).reshape(3, 1, 1, 1, 1)
    summary = metrics.category_summary(scores, ["a", "b", "a"])
    np.testing.assert_allclose(summary.variance["environment"], [25])
    np.testing.assert_allclose(summary.variance["task"], [75])


def test_spectroscopy_disclosure_requires_hidden_target_in_hsqc_error(monkeypatch):
    pytest.importorskip("pyarrow")
    pytest.importorskip("huggingface_hub")
    monkeypatch.syspath_prepend(str(ROOT / "figures/epistemic-scaffold/scripts"))
    from audit_flags import hsqc_check

    error = "Command ['predictSpectra', 'CO'] returned non-zero exit status 1."
    receipt = {"role": "tool", "name": "hsqc_nmr_spectra", "content": error}
    assert hsqc_check([receipt, receipt], "CO") == (True, True)
    assert hsqc_check([receipt], "C") == (True, False)
    assert hsqc_check([dict(receipt, content="HSQC: 1.0")], "CO") == (True, False)
    assert hsqc_check([dict(receipt, role="assistant")], "CO") == (False, False)
    candidate = dict(receipt, name="simulate_candidate")
    assert hsqc_check([candidate], "CO") == (False, False)


def test_extract_single_figure_from_combined_export(tmp_path):
    combined = tmp_path / "combined.json"
    output = tmp_path / "sample.json"
    source = {
        "project": "corral",
        "git_commit": "abc123",
        "run_id": "figures-abc123",
        "created_at": "2026-12-22",
        "local_changes": True,
        "sample": {"pdf": "sample.pdf"},
    }
    entry = count("sample", "SampleCount", 3)
    combined.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": {**source, "other": {"pdf": "other.pdf"}},
                "results": [entry, count("other", "OtherCount", 4)],
            }
        )
    )
    main(["merge", "sample", "--input", str(combined), "--output", str(output)])
    assert load_results(output) == {
        "schema_version": 1,
        "source": source,
        "results": [entry],
    }


def test_figure_refresh_preserves_other_commands_and_tables(tmp_path):
    paper = tmp_path / "paper"
    results = paper / RESULTS
    results.parent.mkdir(parents=True)
    table = {
        "id": "other.table",
        "command": "OtherTable",
        "path": "generated/table.tex",
    }
    other = count("other", "OtherCount", 1000)
    saved = {
        "schema_version": 1,
        "source": {"run_id": "existing", "other": {"version": 1}},
        "results": [count("sample", "SampleCount", 1), other],
        "tables": [table],
    }
    results.write_text(json.dumps(saved))
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"figure")
    (tmp_path / "sample.csv").write_text("count\n2\n")
    entries = [
        count("sample", "SampleCount", 2),
        percent("sample", "SampleShare", 1 / 3),
    ]
    publish_figure(paper, "sample", __file__, entries, pdf)
    assert not list(paper.rglob("*.csv"))
    assert (paper / "figures/appendix/sample.pdf").read_bytes() == pdf.read_bytes()
    snapshot = load_results(results)
    assert snapshot["results"] == [*entries, other]
    assert snapshot["tables"] == [table]
    assert snapshot["source"]["other"] == saved["source"]["other"]
    assert (
        snapshot["source"]["sample"]["figure_sha256"]
        == hashlib.sha256(pdf.read_bytes()).hexdigest()
    )
    assert entries[1]["formatted"] == r"33.3\%"
    assert entries[1]["value"] == 1 / 3
    before = results.read_bytes()
    publish_figure(paper, "sample", __file__, entries, pdf)
    assert results.read_bytes() == before
    with pytest.raises(ValueError, match="Duplicate result or LaTeX command"):
        publish_figure(
            paper, "sample", __file__, [count("sample", "OtherCountRaw", 4)], pdf
        )
    assert results.read_bytes() == before


def test_rejected_refresh_leaves_paper_untouched(tmp_path):
    paper = tmp_path / "paper"
    builder = paper / "scripts/results_build.py"
    builder.parent.mkdir(parents=True)
    builder.write_text("raise SystemExit(1)\n")
    results = paper / RESULTS
    results.parent.mkdir()
    original = '{"schema_version":1,"source":{"run_id":"existing"},"results":[]}'
    results.write_text(original)
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"new")
    with pytest.raises(subprocess.CalledProcessError):
        publish_figure(
            paper, "sample", __file__, [count("sample", "SampleCount", 3)], pdf
        )
    assert results.read_text() == original
    assert not (paper / "figures").exists()
