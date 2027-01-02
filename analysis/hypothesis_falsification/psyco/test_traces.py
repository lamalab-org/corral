"""Tests for numerical evidence in Psyco traces."""

import json

import pytest
from analysis.hypothesis_falsification.trajectory import Event

from .traces import (
    hsns_match,
    observation,
    paired_fit,
    submitted_distance,
    visible_fits,
)


def test_numeric_evidence_requires_the_item_mapping():
    target = {i: i / 20 for i in range(1, 11)}
    output = "\n".join(f"HSNS{i} ~ Factor {v}" for i, v in target.items())
    assert not hsns_match(output, target, 0.62)
    output += "\nFactor covariance 0.62"
    assert hsns_match(output, target, 0.62)
    assert not hsns_match(output, target, 0.62, shift=1)


def test_final_estimates_must_match_one_whole_model():
    # Picking the closest value independently for each item would give zero.
    references = {
        "first": ({1: 0.50, 2: 0.45}, 0.6),
        "second": ({1: 0.48, 2: 0.47}, 0.6),
    }
    match = submitted_distance({1: 0.50, 2: 0.47}, 0.6, references)
    assert match["best_max_error"] == pytest.approx(0.02)
    assert submitted_distance({1: 0.50, 2: 0.45}, 0.65, references)[
        "best_max_error"
    ] == pytest.approx(0.05)


def test_fit_match_and_error_filter():
    model = {
        "dataset": "data",
        "candidate": "ref",
        "chi2": 235.12,
        "df": 32,
        "CFI": 0.948,
    }
    result = "chi2 235.119 df 32 CFI 0.948"
    assert list(visible_fits(result, [model])) == ["data/ref"]
    assert not list(visible_fits(result.replace("32", "31"), [model]))
    failed = Event(
        "terminal", {}, json.dumps({"exit_code": 1, "output": result}), True, 1
    )
    assert observation(failed) == ""


def test_replication_needs_both_numeric_fits():
    models = [
        {"candidate": "reference", "dataset": "data", "CFI": 0.909, "RMSEA": 0.09},
        {
            "candidate": "reference",
            "dataset": "replication",
            "CFI": 0.999,
            "RMSEA": 0.006,
        },
    ]
    assert not paired_fit(
        "dev and replication results for 5000 and 3000 people", models
    )
    assert not paired_fit("dev full .909 .090", models)
    assert paired_fit("dev full .909 .090\nrep full .999 .006", models)
