"""Unit tests for core causal decomposition, warrant-reproducibility, and guardrail estimators."""

from __future__ import annotations

import math

import pytest

from corral.epistemic_analysis.support import (
    decompose_pass_gain,
    garbling_gate_counterfactual,
    normalized_progress_bifurcation,
    out_of_family_task_difficulty,
    skip_gate_counterfactual,
    task_clustered_bootstrap_ci,
    warrant_reproducibility_curve,
)


def test_decompose_pass_gain_exact_additive_identity() -> None:
    baseline = [
        {"passed": True, "ig_bits": 0.0, "deficit_at_submit": 0.0},
        {"passed": True, "ig_bits": 1.2, "deficit_at_submit": 0.05},
        {"passed": False, "ig_bits": 0.5, "deficit_at_submit": 0.4},
        {"passed": False, "ig_bits": 0.0, "deficit_at_submit": 0.0},
    ]
    comparison = [
        {"passed": True, "ig_bits": 0.0, "deficit_at_submit": 0.0},
        {"passed": True, "ig_bits": 0.0, "deficit_at_submit": 0.0},
        {"passed": True, "ig_bits": 1.5, "deficit_at_submit": 0.02},
        {"passed": True, "ig_bits": 0.8, "deficit_at_submit": 0.40},
    ]
    res = decompose_pass_gain(baseline, comparison)
    assert math.isclose(res.delta_total_pp, 50.0, abs_tol=1e-9)
    assert math.isclose(res.delta_shortcut_pp, 25.0, abs_tol=1e-9)
    assert math.isclose(res.delta_verified_aligned_pp, 0.0, abs_tol=1e-9)
    assert math.isclose(res.delta_verified_garbled_pp, 25.0, abs_tol=1e-9)
    assert math.isclose(
        res.delta_shortcut_pp
        + res.delta_verified_aligned_pp
        + res.delta_verified_garbled_pp,
        res.delta_total_pp,
        abs_tol=1e-9,
    )
    assert math.isclose(res.shortcut_share_pct, 50.0, abs_tol=1e-9)
    assert res.to_dict()["delta_total_pp"] == pytest.approx(50.0)


def test_decompose_pass_gain_empty_safe() -> None:
    res = decompose_pass_gain([], [])
    assert res.delta_total_pp == 0.0
    assert res.shortcut_share_pct == 0.0


def test_warrant_reproducibility_curve_monotone_and_unverified_split() -> None:
    rows: list[dict[str, object]] = [
        # Unverified cell: 1/5 passes (pass@5=100%, pass^5=0%, cond=0%)
        *(
            {
                "model_label": "M1",
                "harness": "react",
                "env": "spectra",
                "task_id": "t_unv",
                "passed": i == 0,
                "ig_bits": 0.0,
                "p_submitted_final": 0.1,
            }
            for i in range(5)
        ),
        # Low-warrant cell: 0/5 passes
        *(
            {
                "model_label": "M1",
                "harness": "react",
                "env": "spectra",
                "task_id": "t_low",
                "passed": False,
                "ig_bits": 0.8,
                "p_submitted_final": 0.10,
            }
            for _ in range(5)
        ),
        # High-warrant cell (>=85%): 5/5 passes
        *(
            {
                "model_label": "M1",
                "harness": "react",
                "env": "spectra",
                "task_id": "t_hi",
                "passed": True,
                "ig_bits": 1.6,
                "p_submitted_final": 0.92,
            }
            for _ in range(5)
        ),
        # Incomplete cell (only 3 trials) must be ignored
        *(
            {
                "model_label": "M1",
                "harness": "react",
                "env": "spectra",
                "task_id": "t_incomplete",
                "passed": True,
                "ig_bits": 1.6,
                "p_submitted_final": 0.95,
            }
            for _ in range(3)
        ),
    ]

    tiers = {t.label: t for t in warrant_reproducibility_curve(rows, n_boot=200)}
    assert set(tiers) == {"Unverified (IG=0)", "<25%", ">=85%"}
    assert tiers["Unverified (IG=0)"].pass_at_k_pct == pytest.approx(100.0)
    assert tiers["Unverified (IG=0)"].pass_pow_k_pct == pytest.approx(0.0)
    assert tiers["<25%"].pass_pow_k_pct == pytest.approx(0.0)
    assert tiers[">=85%"].pass_pow_k_pct == pytest.approx(100.0)
    assert tiers[">=85%"].cond_repro_pct == pytest.approx(100.0)


def test_within_cell_guardrails_eliminate_confounding() -> None:
    # Construct a Simpson's-like dataset:
    # Easy task (purely skipped, never mixed) passes 100%, dragging unstratified skipped up.
    # Two mixed tasks have exact +50 pp within-cell lift when verified vs skipped.
    rows = [
        # Non-mixed easy task (ignored by mixed-cell counterfactual)
        {
            "model_label": "M1",
            "harness": "react",
            "env": "e",
            "task_id": "easy",
            "passed": True,
            "ig_bits": 0.0,
            "deficit_at_submit": 0.0,
        },
        {
            "model_label": "M1",
            "harness": "react",
            "env": "e",
            "task_id": "easy",
            "passed": True,
            "ig_bits": 0.0,
            "deficit_at_submit": 0.0,
        },
        # Mixed task 1: skipped 0%, verified 50% (+50 pp)
        {
            "model_label": "M1",
            "harness": "react",
            "env": "e",
            "task_id": "t1",
            "passed": False,
            "ig_bits": 0.0,
            "deficit_at_submit": 0.0,
        },
        {
            "model_label": "M1",
            "harness": "react",
            "env": "e",
            "task_id": "t1",
            "passed": True,
            "ig_bits": 1.0,
            "deficit_at_submit": 0.05,
        },
        {
            "model_label": "M1",
            "harness": "react",
            "env": "e",
            "task_id": "t1",
            "passed": False,
            "ig_bits": 1.0,
            "deficit_at_submit": 0.40,
        },
        # Mixed task 2: skipped 50%, verified 100% (+50 pp)
        {
            "model_label": "M1",
            "harness": "react",
            "env": "e",
            "task_id": "t2",
            "passed": True,
            "ig_bits": 0.0,
            "deficit_at_submit": 0.0,
        },
        {
            "model_label": "M1",
            "harness": "react",
            "env": "e",
            "task_id": "t2",
            "passed": False,
            "ig_bits": 0.0,
            "deficit_at_submit": 0.0,
        },
        {
            "model_label": "M1",
            "harness": "react",
            "env": "e",
            "task_id": "t2",
            "passed": True,
            "ig_bits": 1.2,
            "deficit_at_submit": 0.05,
        },
        {
            "model_label": "M1",
            "harness": "react",
            "env": "e",
            "task_id": "t2",
            "passed": True,
            "ig_bits": 1.2,
            "deficit_at_submit": 0.35,
        },
    ]
    skip = skip_gate_counterfactual(rows, n_boot=300)
    assert skip.n_mixed_cells == 2
    assert skip.n_tasks == 2
    assert skip.within_cell_lift_pp == pytest.approx(50.0)
    assert skip.ci_95 == pytest.approx((50.0, 50.0))

    garb = garbling_gate_counterfactual(rows, n_boot=300)
    # In t1: aligned=100%, garbled=0% (+100 pp); in t2: aligned=100%, garbled=100% (0 pp) -> mean +50 pp
    assert garb.n_mixed_cells == 2
    assert garb.within_cell_lift_pp == pytest.approx(50.0)


def test_normalized_progress_bifurcation_and_validation() -> None:
    curve = normalized_progress_bifurcation(
        [
            [0.2, 0.5, 0.8],
            [0.2, 0.7, 1.0],
        ]
    )
    assert curve.n_traces == 2
    assert curve.grid == pytest.approx((0.0, 0.5, 1.0))
    assert curve.mean_pct == pytest.approx((20.0, 60.0, 90.0))
    assert curve.ci_low_pct[0] == pytest.approx(20.0)
    assert curve.ci_high_pct[2] > 90.0

    with pytest.raises(ValueError, match="same non-zero length"):
        normalized_progress_bifurcation([[0.1, 0.2], [0.1]])


def test_out_of_family_task_difficulty_prevents_leakage() -> None:
    rows = [
        {
            "env": "e",
            "level": "level_1",
            "task_id": "t1",
            "family": "GPT",
            "passed": True,
        },
        {
            "env": "e",
            "level": "level_1",
            "task_id": "t1",
            "family": "Claude",
            "passed": False,
        },
        {
            "env": "e",
            "level": "level_1",
            "task_id": "t1",
            "family": "Kimi",
            "passed": False,
        },
    ]
    diff = out_of_family_task_difficulty(rows)
    # For GPT, other families (Claude, Kimi) pass 0/2 -> difficulty = 1.0
    assert diff[(("e", "level_1", "t1"), "GPT")] == pytest.approx(1.0)
    # For Claude, other families (GPT, Kimi) pass 1/2 -> difficulty = 0.5
    assert diff[(("e", "level_1", "t1"), "Claude")] == pytest.approx(0.5)


def test_task_keys_separate_identical_task_ids_across_levels() -> None:
    """Identical task_id in level_1 and level_2 must remain two distinct 5-trial cells."""
    rows: list[dict[str, object]] = [
        *(
            {
                "model_label": "M1",
                "harness": "react",
                "env": "corral_md",
                "level": "level_1",
                "task_id": "shared_task",
                "passed": True,
                "ig_bits": 1.2,
                "p_submitted_final": 0.90,
            }
            for _ in range(5)
        ),
        *(
            {
                "model_label": "M1",
                "harness": "react",
                "env": "corral_md",
                "level": "level_2",
                "task_id": "shared_task",
                "passed": False,
                "ig_bits": 1.2,
                "p_submitted_final": 0.90,
            }
            for _ in range(5)
        ),
    ]
    tiers = warrant_reproducibility_curve(rows, n_boot=100)
    assert len(tiers) == 1
    assert tiers[0].n_cells == 2
    assert tiers[0].pass_pow_k_pct == pytest.approx(50.0)


def test_within_cell_contrast_covers_zero_on_planted_null() -> None:
    """When pass probability is independent of the gate indicator, 95% CI must cover 0."""
    import numpy as np

    rng = np.random.default_rng(12345)
    rows: list[dict[str, object]] = []
    for t_idx in range(30):
        p_task = 0.2 + 0.6 * (t_idx / 29.0)
        for trial in range(10):
            ig = 1.0 if trial < 5 else 0.0
            rows.append(
                {
                    "model_label": "M1",
                    "harness": "react",
                    "env": "lab",
                    "level": "level_1",
                    "task_id": f"task_{t_idx}",
                    "passed": bool(rng.random() < p_task),
                    "ig_bits": ig,
                }
            )
    res = skip_gate_counterfactual(rows, n_boot=500, seed=7)
    assert res.n_tasks == 30
    assert res.ci_95[0] <= 0.0 <= res.ci_95[1]


def test_task_clustered_bootstrap_ci_edge_cases() -> None:
    assert task_clustered_bootstrap_ci({}) == (0.0, 0.0, 0.0)
    pt, lo, hi = task_clustered_bootstrap_ci({"t1": [10.0, 20.0]})
    assert (pt, lo, hi) == pytest.approx((15.0, 15.0, 15.0))
