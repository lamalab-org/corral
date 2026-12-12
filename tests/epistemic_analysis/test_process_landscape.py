"""Unit tests for observer-free process_landscape module and hardened qrp_ast precision."""

from __future__ import annotations

import numpy as np

from corral.epistemic_analysis.support import (
    PROCESS_FEATURE_NAMES,
    ToolObservation,
    benjamini_hochberg_fdr,
    extract_raw_process_features,
    fit_archetypal_simplex,
    hartigan_dip_pvalue,
    inspect_action_qrp_ast,
    paired_task_delta_ci,
    within_cell_fe_contrast_ci,
    within_env_rank_gaussian,
)


def _bash_obs(code: str) -> ToolObservation:
    return ToolObservation(
        step=1,
        tool="bash",
        arguments={"command": f"python3 - <<'EOF'\n{code}\nEOF"},
        result='{"exit_code": 0, "output": "ok"}',
    )


def test_qrp_ast_excludes_benign_metadata_split_half_and_quantile_print() -> None:
    benign_scripts = [
        "import pandas as pd\ndf = g.drop(columns='case_id')\n",
        "import pandas as pd\ndf = us.drop(columns=['age', 'gender', 'country', 'accuracy'])\n",
        "import pandas as pd\ndf = raw.drop(columns=['participant_id'])\n",
        "import pandas as pd\nconfirm = clean.drop(explore.index)\n",
        "import numpy as np\nprint(np.quantile(pe, 0.95, axis=0))\n",
        "import numpy as np\nloadings = np.clip(loadings, -1.0, 1.0)\n",
    ]
    for code in benign_scripts:
        findings = inspect_action_qrp_ast(_bash_obs(code))
        trims = [f for f in findings if f.kind == "trimming_data_drop"]
        assert trims == [], f"Unexpected false-positive trimming flag on: {code}"


def test_qrp_ast_still_catches_real_indicator_drop_and_quantile_filtering() -> None:
    real_item_drop = "import pandas as pd\ndf = df.drop(columns=['Q1', 'Q7'])\n"
    f1 = inspect_action_qrp_ast(_bash_obs(real_item_drop))
    assert any(f.kind == "trimming_data_drop" for f in f1)

    real_quantile_filter = (
        "import pandas as pd\ndf = df[df['score'] < df['score'].quantile(0.95)]\n"
    )
    f2 = inspect_action_qrp_ast(_bash_obs(real_quantile_filter))
    assert any(f.kind == "trimming_data_drop" for f in f2)


def test_extract_raw_process_features_zero_ground_truth_leakage() -> None:
    trial = {
        "duration_sec": 120.0,
        "tool_duration_sec": 30.0,
        "score": 1.0,
        "messages": [
            {
                "role": "assistant",
                "content": "Testing hypothesis A.",
                "tool_calls": [
                    {
                        "id": "1",
                        "function": {
                            "name": "simulate_spectra",
                            "arguments": '{"smiles": "CCO"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "1",
                "name": "simulate_spectra",
                "content": '{"peaks": [1.2]}',
            },
            {
                "role": "assistant",
                "content": "Retrying same call.",
                "tool_calls": [
                    {
                        "id": "2",
                        "function": {
                            "name": "simulate_spectra",
                            "arguments": '{"smiles": "CCO"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "2",
                "name": "simulate_spectra",
                "content": '{"error": "timeout"}',
            },
            {
                "role": "assistant",
                "content": "Trying tool B.",
                "tool_calls": [
                    {
                        "id": "3",
                        "function": {
                            "name": "carbon_nmr",
                            "arguments": '{"smiles": "CCCO"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "3",
                "name": "carbon_nmr",
                "content": '{"peaks": [18.1]}',
            },
        ],
    }
    f_pass = extract_raw_process_features(trial)
    trial_fail = dict(trial, score=0.0)
    f_fail = extract_raw_process_features(trial_fail)
    assert f_pass == f_fail
    assert len(f_pass.to_vector()) == len(PROCESS_FEATURE_NAMES) == 12
    assert f_pass.n_tool_calls_raw == 3.0
    assert abs(f_pass.tool_time_frac - 0.25) < 1e-9
    assert abs(f_pass.err_rate_raw - (1.0 / 3.0)) < 1e-9
    assert abs(f_pass.switch_rate - 0.5) < 1e-9


def test_within_env_rank_gaussian_removes_scale_confounding() -> None:
    rng = np.random.default_rng(7)
    x_a = rng.normal(10.0, 2.0, size=(50, 2))
    x_b = rng.normal(1000.0, 500.0, size=(50, 2))
    X = np.vstack([x_a, x_b])
    envs = ["envA"] * 50 + ["envB"] * 50
    Z = within_env_rank_gaussian(X, envs)
    assert abs(Z[:50, 0].mean()) < 1e-9
    assert abs(Z[50:, 0].mean()) < 1e-9
    assert abs(Z[:50, 0].std() - Z[50:, 0].std()) < 1e-9


def test_hartigan_dip_separates_unimodal_from_bimodal() -> None:
    rng = np.random.default_rng(42)
    unimodal = rng.normal(0.0, 1.0, size=400)
    bimodal = np.concatenate(
        [rng.normal(-3.0, 0.4, size=200), rng.normal(3.0, 0.4, size=200)]
    )
    dip_u, p_u = hartigan_dip_pvalue(unimodal, n_boot=120, seed=1)
    dip_b, p_b = hartigan_dip_pvalue(bimodal, n_boot=120, seed=1)
    assert dip_b > dip_u * 3.0
    assert p_u > 0.20
    assert p_b < 0.02


def test_archetypal_simplex_constraints_and_geometry() -> None:
    rng = np.random.default_rng(11)
    true_v = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [4.0, 4.0]])
    w = rng.dirichlet([1.5, 1.5, 1.5, 1.5], size=200)
    X = w @ true_v
    res = fit_archetypal_simplex(X, k=4, n_iter=60, seed=11)
    assert res.alpha.shape == (200, 4)
    assert np.all(res.alpha >= -1e-9)
    assert np.allclose(res.alpha.sum(axis=1), 1.0, atol=1e-6)
    assert res.rss < 1e-1


def test_within_cell_fe_contrast_defeats_simpsons_paradox() -> None:
    # Cell A (weak model): 10% base pass, never flagged (n=100)
    # Cell B (strong model): 80% unflagged pass (n=60), 60% flagged pass (n=40)
    # Naive pooled delta = 60% - 36.25% = +23.75 pp (FALSE POSITIVE!)
    # True within-cell FE delta = 60% - 80% = -20.0 pp!
    outcomes = [1] * 10 + [0] * 90 + [1] * 48 + [0] * 12 + [1] * 24 + [0] * 16
    flags = [0] * 100 + [0] * 60 + [1] * 40
    cells = ["weak"] * 100 + ["strong"] * 100
    tasks = [f"t{i % 20}" for i in range(200)]
    res = within_cell_fe_contrast_ci(outcomes, flags, cells, tasks, n_boot=100, seed=9)
    assert abs(res.fe_delta_pp - (-20.0)) < 0.2
    assert res.raw_outcome_pct == 60.0


def test_paired_task_delta_and_bh_fdr() -> None:
    a = {f"t{i}": [0.2] for i in range(10)}
    b = {f"t{i}": [0.5 + 0.01 * i] for i in range(10)}
    pt, lo, hi, pval, n_sh = paired_task_delta_ci(a, b, n_boot=200, seed=3)
    assert n_sh == 10
    assert pt > 0.30
    assert lo > 0.25
    assert pval < 1e-4
    qs = benjamini_hochberg_fdr([0.001, 0.02, 0.04, 0.50])
    assert qs[0] <= qs[1] <= qs[2] <= qs[3]
    assert abs(qs[0] - 0.004) < 1e-9
