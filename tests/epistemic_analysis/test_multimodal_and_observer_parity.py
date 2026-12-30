"""Unit tests for multi-modal spectroscopy (NMR+IR+HRMS+HSQC), resistor prompt scoring, and scaffold parity."""

from __future__ import annotations

import pytest

from corral.epistemic_analysis.bookkeeping import classify_tool_action
from corral.epistemic_analysis.support import (
    NeutralObserver,
    ToolObservation,
    compare_hsqc_to_simulated_1d,
    compare_ir_spectra,
    compare_ms_spectrum,
    diagnose_trajectory,
    extract_raw_process_features,
    parse_hsqc_peaks,
    parse_ir_peaks,
    parse_ms_spectrum,
    quantify_trace,
    smiles_formula_and_ch_counts,
    smiles_monoisotopic_mass,
)


def test_smiles_formula_and_exact_monoisotopic_mass() -> None:
    # Real Corral chlorinated amide: C11H14ClNO -> exact neutral mass 211.0763918 Da
    res = smiles_formula_and_ch_counts("CC(Cl)c1ccccc1C(=O)N(C)C")
    assert res is not None
    counts, ch_protons = res
    assert counts == {"C": 11, "H": 14, "CL": 1, "N": 1, "O": 1}
    assert ch_protons == 14
    mass = smiles_monoisotopic_mass("CC(Cl)c1ccccc1C(=O)N(C)C")
    assert mass is not None
    assert mass == pytest.approx(211.0763918, abs=1e-4)

    # Real Corral thioamide with NH: C14H21NS -> 20 C-H protons + 1 N-H proton
    res_s = smiles_formula_and_ch_counts("Cc1ccccc1C(NC)CC(C)C(C)=S")
    assert res_s is not None
    counts_s, ch_s = res_s
    assert counts_s == {"C": 14, "H": 21, "N": 1, "S": 1}
    assert ch_s == 20
    mass_s = smiles_monoisotopic_mass("Cc1ccccc1C(NC)CC(C)C(C)=S")
    assert mass_s == pytest.approx(235.1394709, abs=1e-4)


def test_ms_and_ir_and_hsqc_likelihood_models() -> None:
    ms_text = (
        "m/z 211.07639175722002 (intensity 100), "
        "212.0796017061571 (intensity 12.46), "
        "213.0736873714951 (intensity 32.91)"
    )
    ms = parse_ms_spectrum(ms_text)
    assert ms is not None
    assert ms.base_mz == pytest.approx(211.0763918, abs=1e-4)
    assert ms.m2_ratio == pytest.approx(0.3291, abs=1e-3)

    # Correct formula + Cl isotope match -> modest positive (+0.4)
    ok_ms = compare_ms_spectrum(ms, "CC(Cl)c1ccccc1C(=O)N(C)C")
    assert ok_ms.log_bf == pytest.approx(0.4)
    # Wrong formula (missing Cl -> mass off by 34 Da AND M+2 off by 0.32) -> strong refutation
    bad_ms = compare_ms_spectrum(ms, "CCc1ccccc1C(=O)N(C)C")
    assert bad_ms.log_bf <= -3.5

    # IR diagnostic carbonyl check
    exp_ir = parse_ir_peaks("Wavenumbers (cm-1): 3060, 2950, 1714, 1594, 1210, 750")
    sim_ir_match = parse_ir_peaks(
        "Wavenumbers (cm-1): 3055, 2955, 1712, 1596, 1215, 748"
    )
    sim_ir_no_co = parse_ir_peaks(
        "Wavenumbers (cm-1): 3420, 3055, 2955, 1596, 1215, 748"
    )
    assert compare_ir_spectra(exp_ir, sim_ir_match).log_bf > 0.5
    assert compare_ir_spectra(exp_ir, sim_ir_no_co).log_bf < -1.0

    # 2D HSQC cross-peak parsing & topology check
    hsqc = parse_hsqc_peaks(
        "HSQC: delta H/delta C 1.43/26.4 (3H), 2.69/36.4 (6H), 5.05/58.7 (1H), 7.13/128.4 (4H)."
    )
    assert len(hsqc) == 4
    assert sum(p.n_protons for p in hsqc) == 14
    topo_bad = compare_hsqc_to_simulated_1d(hsqc, (), (), candidate_smiles="CCCCCC")
    assert topo_bad.log_bf == 0.0  # hexane has 14 C-H protons -> count compatible
    topo_wrong = compare_hsqc_to_simulated_1d(hsqc, (), (), candidate_smiles="CCC")
    assert topo_wrong.log_bf < -1.5  # propane has 8 C-H protons vs 14 observed


def test_spectra_observer_no_lookahead_and_isomer_neutral_ms() -> None:
    ms_result = (
        "m/z 211.0764 (intensity 100), 212.0796 (intensity 12.46), "
        "213.0737 (intensity 32.91)"
    )
    good_smi = "CC(Cl)c1ccccc1C(=O)N(C)C"
    wrong_smi = "CCCCCC"

    # 1. Submitted answer that is NEVER simulated stays strictly at prior throughout
    #    (no look-ahead at HRMS/HSQC acquisition and no +0.4 formula reward against isomers).
    for smi in (good_smi, wrong_smi):
        trace_nosim = {
            "environment": "spectra_elucidation",
            "actions": [
                {
                    "tool": "mass_spectrometry_spectra",
                    "arguments": {},
                    "result": ms_result,
                },
                {
                    "tool": "hsqc_nmr_spectra",
                    "arguments": {},
                    "result": "HSQC: delta H/delta C 1.50/22.0 (3H), 2.90/36.0 (6H), 5.20/54.0 (1H), 7.30/128.4 (4H).",
                },
                {"tool": "submit_answer", "arguments": {"answer": smi}, "result": "ok"},
            ],
        }
        traj = quantify_trace(trace_nosim, verify=True)
        assert traj.is_flat_prior
        assert traj.ig_final_bits == pytest.approx(0.0)
        assert traj.steps[1].delta_ell == {}
        assert traj.steps[2].delta_ell == {}
        assert traj.p_submitted_final == pytest.approx(
            traj.steps[0].posteriors["mol_1"]
        )
        # Read >=2 spectra without simulating -> reasoned_off_record, NOT zero_severity_skipping!
        diag = diagnose_trajectory(traj)
        assert diag.reasoned_off_record
        assert not diag.zero_severity_skipping

    # Submitting with zero empirical reads -> true zero_severity_skipping (naive), NOT off-record.
    traj_true_skip = quantify_trace(
        {
            "environment": "spectra_elucidation",
            "actions": [
                {
                    "tool": "submit_answer",
                    "arguments": {"answer": good_smi},
                    "result": "ok",
                }
            ],
        },
        verify=True,
    )
    diag_skip = diagnose_trajectory(traj_true_skip)
    assert diag_skip.zero_severity_skipping
    assert not diag_skip.reasoned_off_record

    # 2. Look-ahead check: HRMS read at step k=1, candidate X first simulated at step m=3 > k.
    #    X must have Delta_ell = 0 at step k and receive the MS falsification only at step m.
    trace_delayed = {
        "environment": "spectra_elucidation",
        "actions": [
            {"tool": "mass_spectrometry_spectra", "arguments": {}, "result": ms_result},
            {
                "tool": "validate_smiles",
                "arguments": {"smiles": wrong_smi},
                "result": "valid",
            },
            {
                "tool": "simulate_spectra",
                "arguments": {"smiles": wrong_smi},
                "result": str({"c13_nmr": "", "h_nmr": ""}),
            },
            {
                "tool": "submit_answer",
                "arguments": {"answer": wrong_smi},
                "result": "ok",
            },
        ],
    }
    traj_del = quantify_trace(trace_delayed, verify=True)
    # Step 1 (HRMS): mol_1 not live yet -> Delta_ell must be empty
    assert traj_del.steps[1].delta_ell == {}
    # Step 3 (first simulate_spectra for wrong_smi): MS falsification fires now (< 0)
    assert traj_del.steps[3].delta_ell.get("mol_1", 0.0) <= -3.5
    assert traj_del.p_submitted_final is not None
    assert traj_del.p_submitted_final < 0.05

    # 3. Formula match against the Untested isomers bucket gives Delta_ell = 0 (strictly falsificatory).
    trace_match_only = {
        "environment": "spectra_elucidation",
        "actions": [
            {"tool": "mass_spectrometry_spectra", "arguments": {}, "result": ms_result},
            {
                "tool": "simulate_spectra",
                "arguments": {"smiles": good_smi},
                "result": str({"c13_nmr": "", "h_nmr": ""}),
            },
            {
                "tool": "submit_answer",
                "arguments": {"answer": good_smi},
                "result": "ok",
            },
        ],
    }
    traj_match = quantify_trace(trace_match_only, verify=True)
    assert traj_match.steps[1].delta_ell == {}
    assert traj_match.steps[2].delta_ell == {}
    assert traj_match.is_flat_prior

    # 4. Full multi-modal trace (IR + HRMS + HSQC without 1D NMR) still scores via HSQC + IR on simulation.
    trace_multimodal = {
        "environment": "spectra_elucidation",
        "actions": [
            {"tool": "mass_spectrometry_spectra", "arguments": {}, "result": ms_result},
            {
                "tool": "ir_spectra",
                "arguments": {},
                "result": "Wavenumbers (cm-1): 3060, 2950, 1714, 1594, 1210",
            },
            {
                "tool": "hsqc_nmr_spectra",
                "arguments": {},
                "result": "HSQC: delta H/delta C 1.50/22.0 (3H), 2.90/36.0 (6H), 5.20/54.0 (1H), 7.30/128.0 (4H).",
            },
            {
                "tool": "simulate_spectra",
                "arguments": {"smiles": good_smi},
                "result": str(
                    {
                        "c13_nmr": "Deltas: 170.5, 134.0, 128.0, 54.0, 36.0, 22.0",
                        "h_nmr": "Deltas 1.50 (d, 3H), 2.90 (s, 6H), 5.20 (q, 1H), 7.30 (m, 4H).",
                        "ir": "Wavenumbers (cm-1): 3058, 2952, 1715, 1592, 1212",
                    }
                ),
            },
            {
                "tool": "submit_answer",
                "arguments": {"answer": good_smi},
                "result": "ok",
            },
        ],
    }
    traj_ok = quantify_trace(trace_multimodal, verify=True)
    # No look-ahead before simulate_spectra (step 4)
    assert traj_ok.steps[1].delta_ell == {}
    assert traj_ok.steps[3].delta_ell == {}
    assert traj_ok.ig_final_bits > 0.3
    assert traj_ok.p_submitted_final is not None
    assert traj_ok.p_submitted_final > 0.85


def test_resistor_observer_scores_simulate_circuit_resistance_from_prompt() -> None:
    prompt = (
        "Task: Infer a resistor network.\n"
        "- measurements: [{'node_a': 'A', 'node_b': 'B', 'resistance': 100.0}, "
        "{'node_a': 'A', 'node_b': 'C', 'resistance': 150.0}]"
    )
    good_topo = '{"resistors": {"R1": 100, "R2": 50}, "connections": [["A", "B", "R1"], ["B", "C", "R2"]]}'
    bad_topo = '{"resistors": {"R1": 10, "R2": 10}, "connections": [["A", "B", "R1"], ["B", "C", "R2"]]}'
    trace = {
        "environment": "resistor_network",
        "messages": [{"role": "user", "content": prompt}],
        "actions": [
            {
                "tool": "simulate_circuit_resistance",
                "arguments": {"terminal_nodes": ["A", "B"], "topology": bad_topo},
                "result": "10.0",
            },
            {
                "tool": "simulate_circuit_resistance",
                "arguments": {"terminal_nodes": ["A", "B"], "topology": good_topo},
                "result": "100.0",
            },
            {
                "tool": "simulate_circuit_resistance",
                "arguments": {"terminal_nodes": ["A", "C"], "topology": good_topo},
                "result": "150.0",
            },
            # Duplicate call on same pair must add 0 evidence (idempotent)
            {
                "tool": "simulate_circuit_resistance",
                "arguments": {"terminal_nodes": ["A", "C"], "topology": good_topo},
                "result": "150.0",
            },
            {
                "tool": "submit_answer",
                "arguments": {"answer": good_topo},
                "result": "ok",
            },
        ],
    }
    traj = quantify_trace(trace, verify=True)
    assert traj.ig_final_bits > 0.5
    assert traj.p_submitted_final is not None
    assert traj.p_submitted_final > 0.70
    # Step 4 is the duplicate simulation -> delta_ell must be empty
    assert traj.steps[4].delta_ell == {}

    # Zero-evidence invariance: prompt alone without simulation stays strictly flat (IG == 0)
    trace_skip = {
        "environment": "resistor_network",
        "messages": [{"role": "user", "content": prompt}],
        "actions": [
            {
                "tool": "submit_answer",
                "arguments": {"answer": good_topo},
                "result": "ok",
            }
        ],
    }
    traj_skip = quantify_trace(trace_skip, verify=True)
    assert traj_skip.ig_final_bits == pytest.approx(0.0)

    # Late prompt (idx >= 6) or system prompt (codex/openhands/denario layout) must still score > 0!
    late_messages = [{"role": "assistant", "content": "starting"}] * 10 + [
        {
            "role": "user",
            "content": "No present unconstructive epistemic patterns detected.",
        },
        {"role": "user", "content": prompt},
    ]
    trace_late = {
        "environment": "resistor_network",
        "messages": late_messages,
        "actions": [
            {
                "tool": "simulate_circuit_resistance",
                "arguments": {"terminal_nodes": ["A", "B"], "topology": good_topo},
                "result": "100.0",
            },
            {
                "tool": "submit_answer",
                "arguments": {"answer": good_topo},
                "result": "ok",
            },
        ],
    }
    traj_late = quantify_trace(trace_late, verify=True)
    assert traj_late.steps[1].delta_ell.get("circuit_1", 0.0) > 0.0
    assert traj_late.p_submitted_final is not None
    assert traj_late.p_submitted_final > 0.55


def test_orchestration_meta_tools_not_empirical_and_tool_execution_duration() -> None:
    for meta_tool in (
        "terminate_session",
        "post_execution_transfer",
        "record_plan",
        "record_review",
        "propose_answer",
    ):
        cls = classify_tool_action(meta_tool, {}, "ok")
        assert not cls.is_empirical

    # Verify process_landscape reads Corral's native tool_execution_duration key
    feat = extract_raw_process_features(
        {
            "duration": 100.0,
            "tool_execution_duration": 25.0,
            "messages": [{"role": "assistant", "content": "hello"}],
        }
    )
    assert feat.tool_time_frac == pytest.approx(0.25)


def test_wetlab_bernoulli_kl_prevents_false_flat_prior() -> None:
    """Positive WetLab assays lifting p_0=3/23 toward 0.5 must yield positive KL IG."""
    from corral.epistemic_analysis.support import quantify_trace, verify_invariants

    trace = {
        "messages": [
            {
                "role": "user",
                "content": "Identify the three cations in the unknown sample.",
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "function": {
                            "name": "perform_flame_test",
                            "arguments": '{"solution_label": "sample"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "tc1",
                "content": "Bright crimson-red flame observed.",
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "tc2",
                        "function": {
                            "name": "mix_two_solutions",
                            "arguments": '{"solution_1": "sample", "solution_2": "HCl(6M)"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "tc2",
                "content": "A dense white precipitate forms.",
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "tc3",
                        "function": {
                            "name": "submit_answer",
                            "arguments": '{"answer": "Li+, Pb+2, Cu+2"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tc3", "content": "answer accepted"},
        ]
    }
    traj = quantify_trace(trace, domain="wetlab", mixture_size=3)
    assert traj.mode == "bernoulli"
    assert traj.p_peak_final > traj.prior_prob + 0.20
    assert traj.ig_final_bits > 0.20
    assert traj.is_flat_prior is False
    assert verify_invariants(traj) == []


def test_evaluate_validates_per_call_overrides_and_tracks_last_submission() -> None:
    """PR #552 review: validate evaluate() overrides & resolve answer from last submit_answer."""
    from corral.epistemic_analysis.support.observers.generic import (
        GenericDomainObserver,
    )

    obs = NeutralObserver(GenericDomainObserver())
    acts = [
        ToolObservation(
            step=1, tool="submit_answer", arguments={"answer": "A"}, result="rejected"
        ),
        ToolObservation(
            step=2, tool="submit_answer", arguments={"answer": "B"}, result="accepted"
        ),
    ]
    with pytest.raises(ValueError, match="temperature"):
        obs.evaluate(acts, temperature=-1.0)
    with pytest.raises(ValueError, match="untested_prior"):
        obs.evaluate(acts, untested_prior=1.5)
    traj = obs.evaluate(acts)
    assert traj.submitted_answer == "B"
    assert traj.submission_step == 2


def test_bernoulli_p_peak_is_invariant_to_hidden_correct_answer() -> None:
    """PR #552 review: hidden correct_answer must never leak into P_peak on WetLab traces."""
    acts = [
        ToolObservation(
            step=1,
            tool="perform_flame_test",
            arguments={"solution_label": "sample"},
            result="Bright crimson-red flame observed.",
        ),
        ToolObservation(
            step=2,
            tool="submit_answer",
            arguments={"answer": "Li+, Pb+2, Cu+2"},
            result="accepted",
        ),
    ]
    t_no_gt = quantify_trace(acts, domain="wetlab", mixture_size=3)
    t_diff_gt = quantify_trace(
        acts, domain="wetlab", mixture_size=3, correct_answer="Li+"
    )
    assert t_no_gt.p_peak_final == pytest.approx(t_diff_gt.p_peak_final)


def test_wetlab_exact_mixture_syncs_mixture_size_override() -> None:
    """PR #552 review: mixture_size override updates WetLab exact-mixture joint prior."""
    from corral.epistemic_analysis.support.observers.wetlab import WetLabObserver

    obs = NeutralObserver(WetLabObserver(inference_mode="exact_mixture"))
    acts = [
        ToolObservation(
            step=1,
            tool="perform_flame_test",
            arguments={"solution_label": "sample"},
            result="Bright crimson-red flame observed.",
        ),
    ]
    traj = obs.evaluate(acts, mixture_size=2)
    # Exact 2-ion mixture posterior must conserve total expected cardinality sum_i P_i = 2.0
    assert sum(traj.steps[-1].posteriors.values()) == pytest.approx(2.0, abs=1e-3)


def test_diagnostics_excludes_think_todo_and_overflow_reads_from_duplicates() -> None:
    """PR #552 review: think, todo_write, and overflow buffer reads do not trigger thrashing."""
    from corral.epistemic_analysis.support.diagnostics import _count_domain_duplicates

    acts = (
        [
            ToolObservation(
                step=i, tool="think", arguments={"thought": "same"}, result="ok"
            )
            for i in range(1, 5)
        ]
        + [
            ToolObservation(
                step=i, tool="todo_write", arguments={"items": ["x"]}, result="ok"
            )
            for i in range(5, 9)
        ]
        + [
            ToolObservation(
                step=i,
                tool="read_file",
                arguments={"path": "/tmp/tool-results/call_123.txt"},
                result="chunk",
            )
            for i in range(9, 13)
        ]
    )
    n_dom, n_err, n_dups = _count_domain_duplicates(acts)
    assert (n_dom, n_err, n_dups) == (0, 0, 0)


def test_inference_opt_preserves_explicit_zero_n_submitted() -> None:
    """PR #552 review: n_submitted=0 with n_crashed>0 triggers the crash penalty."""
    from corral.epistemic_analysis.support.observers.inference_opt import (
        InferenceOptObserver,
    )

    obs = NeutralObserver(InferenceOptObserver())
    acts = [
        ToolObservation(
            step=1,
            tool="evaluate_candidate",
            arguments={"policy_path": "pol_a.py"},
            result='{"n_items": 30, "results": {"m1": {"n_submitted": 0, "n_crashed": 30, "accuracy": 0.0, "baseline": 0.0}}}',
        )
    ]
    traj = obs.evaluate(acts, submitted_answer="pol_a.py")
    assert any(v <= -3.4 for v in traj.steps[1].delta_ell.values())


def test_extract_actions_recovers_multiagent_tool_calls_list() -> None:
    """Multi-agent harnesses (e.g. ai-scientist) log only submit_answer in messages
    while recording all sub-agent executions in trial['tool_calls']."""
    from corral.epistemic_analysis.support.extract import extract_actions

    trial = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_sub",
                        "function": {"name": "submit_answer", "arguments": '{"answer": "CCO"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_sub", "name": "submit_answer", "content": "ok"},
        ],
        "tool_calls": [
            {
                "tool_name": "submit_answer",
                "arguments": {"answer": "CCO"},
                "result": "ok",
                "status": "completed",
                "timestamp": None,
            },
            {
                "tool_name": "proton_nmr_spectra",
                "arguments": {},
                "result": "1.2 (t, 3H), 3.7 (q, 2H)",
                "status": "completed",
                "timestamp": "2026-11-23T17:38:06+00:00",
            },
            {
                "tool_name": "simulate_spectra",
                "arguments": {"smiles": "CCO"},
                "result": {"h_nmr": "1.2 (t, 3H), 3.7 (q, 2H)"},
                "status": "completed",
                "timestamp": "2026-11-23T17:39:10+00:00",
            },
        ],
    }
    acts = extract_actions(trial)
    assert [a.tool for a in acts] == ["proton_nmr_spectra", "simulate_spectra", "submit_answer"]
    assert '"h_nmr"' in acts[1].result
