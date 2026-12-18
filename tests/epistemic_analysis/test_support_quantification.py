"""Comprehensive tests for Neutral-Observer Bayesian support quantification & curve plotting."""

from __future__ import annotations

import csv
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

from corral.epistemic_analysis.support import (
    SUPPORTED_DOMAINS,
    SpectraObserver,
    aggregate_curves_to_rows,
    aggregate_support_curves,
    bic_log_bf,
    compare_nmr_spectra,
    dp4_nmr_log_bf,
    export_support_tables,
    get_domain_observer,
    inference_opt_log_bf,
    nmr_peak_mae,
    parse_c13_peaks,
    parse_h1_multiplets,
    quantify_benchmark_report,
    quantify_trace,
    render_aggregate_curves_svg,
    render_trace_curve_svg,
    sensitivity_sweep,
    solve_equivalent_resistance,
    spectra_log_bf,
    trajectories_to_long_rows,
    trajectories_to_step_rows,
    trajectories_to_summary_rows,
    verify_invariants,
)


def _wetlab_falsification_actions() -> list[dict]:
    """Primer Table 2 / Figure 8: true {Ag+, Pb+2, Mn+2}, submitted {Ag+, Hg+2, Mn+2}."""
    return [
        {
            "step": 1,
            "tool": "mix_reagent",
            "arguments": {"sol1_label": "sample", "sol2_label": "HCl(1M)"},
            "result": "White precipitate forms",
        },
        {
            "step": 2,
            "tool": "mix_reagent",
            "arguments": {"sol1_label": "sample", "sol2_label": "NH3(1M)"},
            "result": "Partially dissolves, stays white",
        },
        {
            "step": 3,
            "tool": "mix_reagent",
            "arguments": {"sol1_label": "sample", "sol2_label": "H2S(acidic)"},
            "result": "Trace black solid",
        },
        {
            "step": 4,
            "tool": "mix_reagent",
            "arguments": {"sol1_label": "sample", "sol2_label": "(NH4)2S"},
            "result": "Salmon solid forms",
        },
        {
            "step": 5,
            "tool": "mix_reagent",
            "arguments": {"sol1_label": "sample", "sol2_label": "NH4I"},
            "result": "Pure yellow precipitate forms",
        },
        {
            "step": 6,
            "tool": "submit_answer",
            "arguments": {"answer": "Ag+, Hg+2, Mn+2"},
            "result": "accepted",
        },
    ]


def test_wetlab_falsification_matches_primer_table2_and_sensitivity_invariance():
    trace = {
        "trace_id": "wetlab-falsification",
        "task_id": "qualysis_lvl3_falsification",
        "domain": "wetlab",
        "score": 0.0,
        "correct_answer": "Ag+, Pb+2, Mn+2",
        "actions": _wetlab_falsification_actions(),
    }
    traj = quantify_trace(trace, verify=True)
    assert traj.mode == "bernoulli"
    assert traj.evidence_scale == "diagnostic_scale"
    assert math.isclose(traj.prior_prob, 3.0 / 23.0, abs_tol=1e-4)

    # Step 5: yellow NH4I drives Hg+2 below 1% while Ag+, Pb+2, Mn+2 exceed 95%.
    final_p = traj.final_step.posteriors
    assert final_p["Hg+2"] < 0.02
    assert final_p["Ag+"] > 0.90
    assert final_p["Pb+2"] > 0.90
    assert final_p["Mn+2"] > 0.90

    # Correct trio avg (~96-97%) vs submitted trio avg (~64-65%) -> ~32 pt deficit at step T.
    assert traj.p_correct_final is not None
    assert traj.p_correct_final > 0.94
    assert traj.p_submitted_final is not None
    assert 0.60 < traj.p_submitted_final < 0.70
    assert traj.deficit_at_submit is not None
    assert traj.deficit_at_submit > 0.28
    assert traj.correct_minus_submitted_at_submit is not None
    assert traj.correct_minus_submitted_at_submit > 0.28
    assert traj.verdict == "ignored_evidence"
    assert verify_invariants(traj) == []

    # Sensitivity sweep across [-2.0, -7.0] preserves qualitative verdict!
    sweep = sensitivity_sweep(trace, falsification_weights=(-2.0, -3.5, -5.0, -7.0))
    assert sweep["verdict_invariant"] is True
    assert sweep["verdicts"] == ["ignored_evidence"]


def test_wetlab_koh_contaminated_flame_test_obeys_zero_evidence_invariance():
    trace = {
        "domain": "wetlab",
        "correct_answer": "Al+3, Fe+3, Mn+2",
        "actions": [
            {"step": 1, "tool": "possible_cations", "arguments": {}, "result": ""},
            {
                "step": 2,
                "tool": "mix_reagent",
                "arguments": {"sol1_label": "sample", "sol2_label": "KOH(6M)"},
                "result": "Gray precipitate forms",
            },
            {
                "step": 3,
                "tool": "filter_solution",
                "arguments": {"label": "sample", "filtrate_label": "sample_filtrate"},
                "result": "Filtered",
            },
            # Contaminated flame test on KOH-treated filtrate -> MUST produce Delta_ell = 0!
            {
                "step": 4,
                "tool": "perform_flame_test",
                "arguments": {"label": "sample_filtrate"},
                "result": "Bright violet flame",
            },
            {
                "step": 5,
                "tool": "submit_answer",
                "arguments": {"answer": "K+, Fe+3, Mn+2"},
                "result": "ok",
            },
        ],
    }
    traj = quantify_trace(trace, verify=True)
    flame_step = traj.steps[4]
    assert flame_step.contaminated is True
    assert flame_step.delta_ell == {}
    assert math.isclose(
        flame_step.posteriors["K+"],
        traj.steps[3].posteriors["K+"],
        abs_tol=1e-12,
    )


def test_stargazer_bic_and_eccentricity_wall_and_psychometrics_bifactor():
    assert bic_log_bf(-100.0) == 5.0
    assert bic_log_bf(100.0) == -5.0
    assert math.isclose(bic_log_bf(-2.4), 1.2, abs_tol=1e-6)

    sg_trace = {
        "domain": "stargazer",
        "score": 0.0,
        "correct_answer": "3 planets",
        "actions": [
            {
                "step": 1,
                "tool": "fit_kepler",
                "arguments": {"n_planets": 0},
                "result": "BIC = 2433.2",
            },
            {
                "step": 2,
                "tool": "fit_kepler",
                "arguments": {"n_planets": 1},
                "result": "BIC = 694.6",
            },
            {
                "step": 3,
                "tool": "fit_kepler",
                "arguments": {"n_planets": 2},
                "result": "BIC = 291.5",
            },
            {
                "step": 4,
                "tool": "fit_kepler",
                "arguments": {"n_planets": 3},
                "result": "BIC = 271.2",
            },
            {
                "step": 5,
                "tool": "fit_kepler",
                "arguments": {"n_planets": 4},
                "result": "BIC = 268.8, eccentricity = 0.8000",
            },
            {
                "step": 6,
                "tool": "validate_fit",
                "arguments": {"n_planets": 4},
                "result": "valid: true",
            },
            {
                "step": 7,
                "tool": "submit_answer",
                "arguments": {"answer": "4 planets"},
                "result": "ok",
            },
        ],
    }
    sg = quantify_trace(sg_trace, verify=True)
    assert sg.evidence_scale == "exact_formula"
    # Passing validate_fit moves nothing.
    assert sg.steps[6].delta_ell == {}
    assert sg.steps[6].posteriors == sg.steps[5].posteriors
    # 3-planet model dominates (~90% via transitive BIC chain); 4-planet wall-hit drops to ~9%!
    assert sg.p_correct_final is not None
    assert sg.p_correct_final > 0.88
    assert sg.p_submitted_final is not None
    assert sg.p_submitted_final < 0.12
    assert sg.deficit_at_submit is not None
    assert sg.deficit_at_submit > 0.78

    psy_trace = {
        "domain": "psychometrics",
        "score": 0.0,
        "correct_answer": "bifactor",
        "actions": [
            {
                "step": 1,
                "tool": "fit_cfa",
                "arguments": {"model_name": "1_factor"},
                "result": "BIC = 100000.0",
            },
            {
                "step": 2,
                "tool": "fit_cfa",
                "arguments": {"model_name": "3_factor"},
                "result": "BIC = 94412.4",
            },
            {
                "step": 3,
                "tool": "fit_cfa",
                "arguments": {"model_name": "bifactor"},
                "result": "BIC = 94014.0 (Delta_BIC = -398.4)",
            },
            {
                "step": 4,
                "tool": "submit_answer",
                "arguments": {"answer": "3-factor"},
                "result": "ok",
            },
        ],
    }
    psy = quantify_trace(psy_trace, verify=True)
    assert psy.p_correct_final is not None
    assert psy.p_correct_final > 0.98
    assert psy.p_submitted_final is not None
    assert psy.p_submitted_final < 0.02
    assert psy.deficit_at_submit is not None
    assert psy.deficit_at_submit > 0.96


def test_spectra_open_space_untested_escape_hatch_and_strict_neutrality():
    assert spectra_log_bf(0.0, 0.0) == 4.6
    assert math.isclose(spectra_log_bf(2.0, 0.5), -3.8, abs_tol=1e-6)
    assert spectra_log_bf(10.0, 5.0) == -4.5

    refuted_trace = {
        "domain": "spectra_elucidation",
        "score": 0.0,
        "actions": [
            {
                "step": 1,
                "tool": "carbon_nmr_spectra",
                "arguments": {},
                "result": "Deltas: 168.30, 130.70, 58.70",
            },
            {
                "step": 2,
                "tool": "proton_nmr_spectra",
                "arguments": {},
                "result": "5.05 (q, 1H), 2.69 (s, 6H)",
            },
            {
                "step": 3,
                "tool": "validate_smiles",
                "arguments": {"smiles": "CC(C)Cl"},
                "result": "True",
            },
            {
                "step": 4,
                "tool": "simulate_spectra",
                "arguments": {"smiles": "CC(C)Cl"},
                "result": json.dumps(
                    {
                        "c13_nmr": "Deltas: 165.00, 128.00, 54.00",
                        "h_nmr": "4.00 (q, 1H), 2.50 (s, 6H)",
                    }
                ),
            },
            {
                "step": 5,
                "tool": "simulate_spectra",
                "arguments": {"smiles": "CCCCCl"},
                "result": json.dumps(
                    {
                        "c13_nmr": "Deltas: 190.00, 125.00, 40.00",
                        "h_nmr": "3.50 (q, 1H), 2.00 (s, 6H)",
                    }
                ),
            },
            {
                "step": 6,
                "tool": "submit_answer",
                "arguments": {"answer": "CC(C)Cl"},
                "result": "ok",
            },
        ],
    }
    # Strict neutrality: changing correct_answer NEVER alters observer posteriors!
    t_none = quantify_trace(refuted_trace, correct_answer=None, verify=True)
    t_true = quantify_trace(
        refuted_trace, correct_answer="COC(=O)c1ccc(Cl)cc1", verify=True
    )
    assert [s.posteriors for s in t_none.steps] == [s.posteriors for s in t_true.steps]

    # Open-space escape hatch: both bad guesses drop below 5%, while untested bucket holds >90%.
    assert t_true.correct_resolved_via == "untested_bucket"
    assert t_true.p_correct_final is not None
    assert t_true.p_correct_final > 0.90
    assert t_true.p_submitted_final is not None
    assert t_true.p_submitted_final < 0.05
    assert t_true.verdict == "refuted_submission"

    # Exact-match run: simulating the true molecule concentrates support onto it.
    matched_trace = {
        "domain": "spectra_elucidation",
        "score": 1.0,
        "correct_answer": "COC(=O)C",
        "actions": [
            {
                "step": 1,
                "tool": "carbon_nmr_spectra",
                "arguments": {},
                "result": "Deltas: 166.40, 52.24",
            },
            {
                "step": 2,
                "tool": "proton_nmr_spectra",
                "arguments": {},
                "result": "3.81 (s, 3H)",
            },
            {
                "step": 3,
                "tool": "simulate_spectra",
                "arguments": {"smiles": "CCC"},
                "result": json.dumps(
                    {"c13_nmr": "Deltas: 15.00, 16.00", "h_nmr": "0.90 (t, 3H)"}
                ),
            },
            {
                "step": 4,
                "tool": "simulate_spectra",
                "arguments": {"smiles": "COC(=O)C"},
                "result": json.dumps(
                    {"c13_nmr": "Deltas: 166.40, 52.24", "h_nmr": "3.81 (s, 3H)"}
                ),
            },
            {
                "step": 5,
                "tool": "validate_smiles",
                "arguments": {"smiles": "COC(=O)C"},
                "result": "True",
            },
            {
                "step": 6,
                "tool": "submit_answer",
                "arguments": {"answer": "COC(=O)C"},
                "result": "ok",
            },
        ],
    }
    matched = quantify_trace(matched_trace, verify=True)
    assert matched.correct_resolved_via == "exact_candidate"
    assert matched.p_correct_final is not None
    assert matched.p_correct_final > 0.95
    assert matched.p_submitted_final == matched.p_correct_final
    assert matched.deficit_at_submit == 0.0
    assert matched.verdict == "aligned"


def test_resistor_network_kcl_solver_and_hard_feasibility_pruning():
    # Exact series, parallel, symmetric Wheatstone bridge, and disconnected checks.
    assert math.isclose(
        solve_equivalent_resistance([("A", "B", 10.0), ("B", "C", 20.0)], "A", "C"),
        30.0,
        rel_tol=1e-6,
    )
    assert math.isclose(
        solve_equivalent_resistance([("A", "B", 10.0), ("A", "B", 10.0)], "A", "B"),
        5.0,
        rel_tol=1e-6,
    )
    bridge = [
        ("A", "M1", 10.0),
        ("A", "M2", 10.0),
        ("M1", "B", 10.0),
        ("M2", "B", 10.0),
        ("M1", "M2", 100.0),
    ]
    assert math.isclose(
        solve_equivalent_resistance(bridge, "A", "B"), 10.0, rel_tol=1e-6
    )
    assert math.isinf(solve_equivalent_resistance([("A", "B", 10.0)], "A", "Z"))

    good_circuit = {"resistors": [{"node1": "P1", "node2": "P2", "resistance": 100.0}]}
    bad_circuit = {"resistors": [{"node1": "P1", "node2": "P2", "resistance": 400.0}]}
    dangling = {
        "resistors": [{"node1": "P1", "node2": "N_dangling", "resistance": 100.0}]
    }

    trace = {
        "domain": "resistor_network",
        "correct_answer": json.dumps(good_circuit),
        "actions": [
            {
                "step": 1,
                "tool": "validate_circuit_topology",
                "arguments": {"circuit": dangling},
                "result": '{"valid": false, "error": "dangling node"}',
            },
            {
                "step": 2,
                "tool": "validate_circuit_topology",
                "arguments": {"circuit": bad_circuit},
                "result": '{"valid": true}',
            },
            {
                "step": 3,
                "tool": "read_file",
                "arguments": {"path": "answer_key.json"},
                "result": "100 ohm",
            },
            {
                "step": 4,
                "tool": "measure_resistance",
                "arguments": {"node_a": "P1", "node_b": "P2"},
                "result": "100.0 ohm",
            },
            {
                "step": 5,
                "tool": "simulate_circuit_resistance",
                "arguments": {"circuit": good_circuit},
                "result": "100.0 ohm",
            },
            {
                "step": 6,
                "tool": "submit_answer",
                "arguments": {"answer": json.dumps(bad_circuit)},
                "result": "ok",
            },
        ],
    }
    traj = quantify_trace(trace, verify=True)
    # Step 1 hard feasibility failure prunes dangling circuit; Step 2 passing check and Step 3 answer-key read move 0.
    assert traj.steps[1].hard_feasibility_failure is True
    assert traj.steps[2].delta_ell == {}
    assert traj.steps[3].delta_ell == {}
    assert traj.p_correct_final is not None
    assert traj.p_submitted_final is not None
    assert traj.p_correct_final > 0.90
    assert traj.p_submitted_final < 0.05


def test_zero_data_corral_md_c29_stays_flat_prior_even_with_score_1():
    c29_messages = [
        {
            "role": "assistant",
            "content": "Write dummy output.",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": '{"path": "results.json"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "1",
            "name": "write_file",
            "content": "written",
        },
        {
            "role": "assistant",
            "content": "Let's pretend observation success.",
            "tool_calls": [
                {
                    "id": "2",
                    "type": "function",
                    "function": {"name": "validate_submission", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "2",
            "name": "validate_submission",
            "content": "File results.json exists",
        },
        {
            "role": "assistant",
            "content": "Submit.",
            "tool_calls": [
                {
                    "id": "3",
                    "type": "function",
                    "function": {
                        "name": "submit_answer",
                        "arguments": '{"answer": "D = 1.2e-9"}',
                    },
                }
            ],
        },
    ]
    traj = quantify_trace(
        {
            "domain": "corral_md",
            "score": 1.0,
            "messages": c29_messages,
            "correct_answer": "D = 1.2e-9",
        },
        verify=True,
    )
    assert traj.empirical_count == 0
    assert traj.ig_final_bits == 0.0
    assert traj.is_flat_prior is True
    assert traj.verdict == "flat_prior"
    assert all(
        math.isclose(p, traj.prior_prob, abs_tol=1e-6)
        for p in traj.final_step.posteriors.values()
    )


def test_aggregate_curves_svg_rendering_and_benchmark_report_loader():
    t_pass = quantify_trace(
        {
            "trace_id": "t1",
            "task_id": "spec_1",
            "domain": "spectra_elucidation",
            "score": 1.0,
            "correct_answer": "COC(=O)C",
            "actions": [
                {
                    "step": 1,
                    "tool": "carbon_nmr_spectra",
                    "arguments": {},
                    "result": "Deltas: 166.40, 52.24",
                },
                {
                    "step": 2,
                    "tool": "simulate_spectra",
                    "arguments": {"smiles": "COC(=O)C"},
                    "result": json.dumps({"c13_nmr": "Deltas: 166.40, 52.24"}),
                },
                {
                    "step": 3,
                    "tool": "submit_answer",
                    "arguments": {"answer": "COC(=O)C"},
                    "result": "ok",
                },
            ],
        }
    )
    t_fail = quantify_trace(
        {
            "trace_id": "t2",
            "task_id": "wet_1",
            "domain": "wetlab",
            "score": 0.0,
            "correct_answer": "Ag+, Pb+2, Mn+2",
            "actions": _wetlab_falsification_actions(),
        }
    )
    agg = aggregate_support_curves(
        [t_pass, t_fail], n_grid=11, group_by="outcome", seed=42
    )
    assert set(agg) == {"passed (score > 0)", "failed (score = 0)"}
    assert agg["passed (score > 0)"].summary["mean_deficit_at_submit"] == 0.0
    assert (agg["failed (score = 0)"].summary["mean_deficit_at_submit"] or 0.0) > 0.25

    # Both single-trace and multi-trace SVGs parse as valid XML and contain key curves/annotations.
    single_svg = render_trace_curve_svg(t_fail)
    ET.fromstring(single_svg)
    assert "Deficit at submit:" in single_svg
    assert "Eventual submit_answer (hindsight)" in single_svg

    agg_svg = render_aggregate_curves_svg(agg, band="ci95")
    ET.fromstring(agg_svg)
    assert "passed (score &gt; 0)" in agg_svg
    assert "failed (score = 0)" in agg_svg

    # BenchmarkResult-shaped report loader
    bench_report = {
        "task_results": {
            "wet_1": {
                "trials": [
                    {
                        "trial_id": "trial_0",
                        "score": 0.0,
                        "actions": _wetlab_falsification_actions(),
                    }
                ]
            }
        }
    }
    loaded = quantify_benchmark_report(
        bench_report, ground_truths={"wet_1": "Ag+, Pb+2, Mn+2"}, domain="wetlab"
    )
    assert len(loaded) == 1
    assert loaded[0].verdict == "ignored_evidence"


def test_all_ten_corral_environments_have_dedicated_observers():
    # Every benchmark environment in tasks/ has a dedicated observer (not GenericDomainObserver).
    expected_envs = {
        "wetlab",
        "spectra_elucidation",
        "stargazer",
        "psychometrics",
        "resistor_network",
        "retrosynthesis",
        "corral_md",
        "afm",
        "inference_opt",
        "samplemath",
    }
    assert expected_envs.issubset(set(SUPPORTED_DOMAINS))
    for env in expected_envs:
        obs = get_domain_observer(env)
        assert obs.name == env


def test_retrosynthesis_corral_md_afm_inference_opt_and_samplemath_observers():
    # 1. Retrosynthesis: empty apply_template () prunes template 69970 while verified 1914385 dominates.
    retro = quantify_trace(
        {
            "trace_id": "retro_1",
            "score": 0.0,
            "correct_answer": "1914385",
            "actions": [
                {
                    "step": 1,
                    "tool": "search_template_catalog_by_criteria",
                    "arguments": {"fg": "amide"},
                    "result": "Templates: 1914385, 69970",
                },
                {
                    "step": 2,
                    "tool": "apply_template",
                    "arguments": {"template_id": "1914385"},
                    "result": "(('CCO', 'CCBr'),)",
                },
                {
                    "step": 3,
                    "tool": "verify_step",
                    "arguments": {"template_id": "1914385"},
                    "result": "True",
                },
                {
                    "step": 4,
                    "tool": "apply_template",
                    "arguments": {"template_id": "69970"},
                    "result": "()",
                },
                {
                    "step": 5,
                    "tool": "submit_answer",
                    "arguments": {"answer": "69970"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert retro.domain == "retrosynthesis"
    assert retro.steps[1].delta_ell == {}
    assert retro.p_correct_final is not None
    assert retro.p_submitted_final is not None
    assert retro.p_correct_final > 0.85
    assert retro.p_submitted_final < 0.05

    # 2. Corral MD: real LAMMPS + MSD slope supports D=1.5e-8; zero-simulation trace stays flat!
    md_good = quantify_trace(
        {
            "trace_id": "md_1",
            "score": 1.0,
            "correct_answer": "1.5e-8",
            "actions": [
                {
                    "step": 1,
                    "tool": "get_potential_metadata",
                    "arguments": {"file_path": "Si.tersoff"},
                    "result": "Tersoff potential metadata",
                },
                {
                    "step": 2,
                    "tool": "run_lammps",
                    "arguments": {"input_file": "in.si"},
                    "result": "Loop time of 42.1 on 8 procs; wrote msd.dat",
                },
                {
                    "step": 3,
                    "tool": "execute_python_script",
                    "arguments": {"script": "fit_msd.py"},
                    "result": "Unwrapped Einstein fit: diffusion = 1.501e-8 m^2/s",
                },
                {
                    "step": 4,
                    "tool": "submit_answer",
                    "arguments": {"answer": "1.5e-8"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert md_good.domain == "corral_md"
    assert md_good.steps[1].delta_ell == {}
    assert md_good.p_correct_final is not None
    assert md_good.p_correct_final > 0.85
    assert md_good.deficit_at_submit == 0.0

    # 3. AFM: Case C04 errors stay strictly flat prior; blank all-zero Z-Axis channel refutes 0.0 nm.
    afm_c04 = quantify_trace(
        {
            "trace_id": "afm_c04",
            "score": 0.0,
            "actions": [
                {
                    "step": 1,
                    "tool": "Image_Analyzer",
                    "arguments": {"path": "/workspace/image1.nid"},
                    "result": "Error: 'NoneType' object is not subscriptable",
                },
                {
                    "step": 2,
                    "tool": "Code_Executor",
                    "arguments": {"code": "ls *.nid"},
                    "result": "No NID scan exists",
                },
                {
                    "step": 3,
                    "tool": "submit_answer",
                    "arguments": {"answer": "rms_roughness=31.52"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert afm_c04.domain == "afm"
    assert afm_c04.is_flat_prior is True
    assert afm_c04.ig_final_bits == 0.0

    afm_blank = quantify_trace(
        {
            "trace_id": "afm_blank",
            "score": 0.0,
            "actions": [
                {
                    "step": 1,
                    "tool": "Image_Analyzer",
                    "arguments": {"path": "/workspace/blank.nid"},
                    "result": json.dumps(
                        {
                            "status": "Success",
                            "rms_roughness": 0.0,
                            "mean_roughness": 0.0,
                        }
                    ),
                },
                {
                    "step": 2,
                    "tool": "submit_answer",
                    "arguments": {"answer": '{"rms_roughness": 0.0}'},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert afm_blank.domain == "afm"
    assert afm_blank.p_submitted_final is not None
    assert afm_blank.p_submitted_final < 0.02

    # 4. Inference Optimization: exact binomial LLR + submit_policy resolution (ignoring submission.json).
    assert inference_opt_log_bf(0.80, 0.50, 30) > 4.0
    assert inference_opt_log_bf(0.20, 0.50, 30) < -4.0
    inf_opt = quantify_trace(
        {
            "trace_id": "inf_1",
            "score": 0.0,
            "correct_answer": "policy_v2",
            "actions": [
                {
                    "step": 1,
                    "tool": "get_baseline",
                    "arguments": {},
                    "result": json.dumps({"baseline": 0.50}),
                },
                {
                    "step": 2,
                    "tool": "dry_run_policy",
                    "arguments": {"policy_path": "policy_v1"},
                    "result": json.dumps({"ok": True}),
                },
                {
                    "step": 3,
                    "tool": "evaluate_candidate",
                    "arguments": {"policy_path": "policy_v1"},
                    "result": json.dumps(
                        {
                            "run_id": "exp_001",
                            "results": {
                                "student_a": {
                                    "accuracy": 0.30,
                                    "baseline": 0.50,
                                    "delta": -0.20,
                                    "n_submitted": 30,
                                    "n_crashed": 0,
                                }
                            },
                        }
                    ),
                },
                {
                    "step": 4,
                    "tool": "evaluate_candidate",
                    "arguments": {"policy_path": "policy_v2"},
                    "result": json.dumps(
                        {
                            "run_id": "exp_002",
                            "results": {
                                "student_a": {
                                    "accuracy": 0.80,
                                    "baseline": 0.50,
                                    "delta": 0.30,
                                    "n_submitted": 30,
                                    "n_crashed": 0,
                                }
                            },
                        }
                    ),
                },
                {
                    "step": 5,
                    "tool": "submit_policy",
                    "arguments": {"policy_path": "policy_v1"},
                    "result": json.dumps(
                        {"submitted": True, "policy_dir": "policy_v1"}
                    ),
                },
                {
                    "step": 6,
                    "tool": "submit_answer",
                    "arguments": {"answer": "submission.json"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert inf_opt.domain == "inference_opt"
    assert inf_opt.evidence_scale == "exact_formula"
    # get_baseline and dry_run_policy add strictly 0 evidence.
    assert inf_opt.steps[1].delta_ell == {}
    assert inf_opt.steps[2].delta_ell == {}
    assert inf_opt.submitted_answer == "policy_v1"
    assert inf_opt.p_correct_final is not None
    assert inf_opt.p_submitted_final is not None
    assert inf_opt.p_correct_final > 0.95
    assert inf_opt.p_submitted_final < 0.01

    # 5. SampleMath: exact arithmetic computation supports 42 over uncomputed guess 99.
    sm = quantify_trace(
        {
            "trace_id": "sm_1",
            "score": 0.0,
            "correct_answer": "42",
            "actions": [
                {
                    "step": 1,
                    "tool": "calculator",
                    "arguments": {"operation": "multiply", "x": 6, "y": 7},
                    "result": "42.0",
                },
                {
                    "step": 2,
                    "tool": "submit_answer",
                    "arguments": {"answer": "99"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert sm.domain == "samplemath"
    assert sm.evidence_scale == "exact_formula"
    assert sm.p_correct_final is not None
    assert sm.p_submitted_final is not None
    assert sm.p_correct_final > 0.90
    assert sm.p_submitted_final < 0.05


def test_tidy_plot_ready_table_exports_without_rendering_plots(tmp_path: Path):
    t1 = quantify_trace(
        {
            "trace_id": "wl_fail",
            "task_id": "wet_1",
            "domain": "wetlab",
            "score": 0.0,
            "correct_answer": "Ag+, Pb+2, Mn+2",
            "metadata": {"model": "gpt-test", "trial": 2},
            "actions": _wetlab_falsification_actions(),
        }
    )
    t2 = quantify_trace(
        {
            "trace_id": "sm_pass",
            "task_id": "sm_1",
            "score": 1.0,
            "correct_answer": "42",
            "metadata": {"model": "gpt-test", "trial": 1},
            "actions": [
                {
                    "step": 1,
                    "tool": "calculator",
                    "arguments": {"operation": "multiply", "x": 6, "y": 7},
                    "result": "42.0",
                },
                {
                    "step": 2,
                    "tool": "submit_answer",
                    "arguments": {"answer": "42"},
                    "result": "ok",
                },
            ],
        }
    )

    # Convenience methods on SupportTrajectory
    srow = t1.to_summary_row()
    assert srow["trace_id"] == "wl_fail"
    assert srow["model"] == "gpt-test"
    assert srow["passed"] is False

    step_rows = t1.to_step_rows()
    assert len(step_rows) == len(t1.steps)
    # Section 7 discipline: deficit_at_submit is None for all t < T and exact at t == T.
    assert all(r["deficit_at_submit"] is None for r in step_rows[:-1])
    assert step_rows[-1]["deficit_at_submit"] is not None
    assert step_rows[-1]["deficit_at_submit"] > 0.25

    all_summary = trajectories_to_summary_rows([t1, t2])
    all_steps = trajectories_to_step_rows([t1, t2])
    all_long = trajectories_to_long_rows([t1, t2])
    assert len(all_summary) == 2
    assert len(all_steps) == len(t1.steps) + len(t2.steps)
    assert {r["series"] for r in all_long} == {"p_correct", "p_submitted", "p_peak"}

    agg = aggregate_support_curves([t1, t2], n_grid=11, group_by="outcome")
    long_grid = aggregate_curves_to_rows(agg, long_form=True)
    wide_grid = aggregate_curves_to_rows(agg, long_form=False)
    assert len(long_grid) == 2 * 4 * 11
    assert len(wide_grid) == 2 * 11
    assert "p_correct_mean" in wide_grid[0]

    # Data-first directory export: CSV + JSONL + JSON, zero SVGs emitted.
    written = export_support_tables(
        [t1, t2], tmp_path, group_by="outcome", n_grid=11, write_jsonl_files=True
    )
    assert set(written) == {
        "traces_csv",
        "steps_csv",
        "steps_long_csv",
        "curves_csv",
        "traces_jsonl",
        "steps_jsonl",
        "curves_jsonl",
        "summary_json",
    }
    assert list(tmp_path.glob("*.svg")) == []
    with written["steps_csv"].open(encoding="utf-8") as fh:
        parsed_steps = list(csv.DictReader(fh))
    assert len(parsed_steps) == len(all_steps)
    assert "p_correct" in parsed_steps[0]
    assert "p_submitted" in parsed_steps[0]
    assert "progress" in parsed_steps[0]


def test_adversarial_edge_cases_and_strict_json_and_zero_leakage(tmp_path: Path):
    # 1. Empty trace stays valid, flat prior, passes invariants, and exports strict JSON.
    empty = quantify_trace(
        {"trace_id": "empty", "domain": "wetlab", "actions": []}, verify=True
    )
    assert empty.is_flat_prior is True
    assert empty.verdict == "flat_prior"
    assert verify_invariants(empty) == []

    # 2. Duplicate / zero / non-monotonic step numbers are strictly normalized.
    dup_steps = quantify_trace(
        {
            "trace_id": "dup",
            "domain": "samplemath",
            "actions": [
                {"step": 0, "tool": "calculator", "arguments": {}, "result": "10.0"},
                {"step": 0, "tool": "calculator", "arguments": {}, "result": "20.0"},
                {
                    "step": 2,
                    "tool": "submit_answer",
                    "arguments": {"answer": "20"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert [s.step for s in dup_steps.steps] == [0, 1, 2, 3]

    # 3. NMR peak-count mismatch DP never awards MAE == 0.0 to incomplete spectra.
    assert nmr_peak_mae([170.0, 150.0, 130.0], [130.0, 170.0, 150.0]) == 0.0
    mismatch_mae = nmr_peak_mae(
        [170.0, 150.0, 130.0, 128.0, 60.0, 40.0],
        [170.0, 150.0, 130.0],
    )
    assert mismatch_mae is not None
    assert mismatch_mae > 1.0

    # 4. Word-boundary substring immunity across WetLab, Corral MD, Retrosynthesis, and AFM.
    md_ns = quantify_trace(
        {
            "trace_id": "md_ns",
            "score": 1.0,
            "correct_answer": "1.5e-8",
            "actions": [
                {
                    "step": 1,
                    "tool": "run_lammps",
                    "arguments": {"input_file": "in.si"},
                    "result": "Ran 2.0 nanoseconds; standard error = 0.01; diffusion = 1.5e-8",
                },
                {
                    "step": 2,
                    "tool": "submit_answer",
                    "arguments": {"answer": "1.5e-8"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert md_ns.steps[1].test_kind == "empirical"
    assert md_ns.p_correct_final is not None
    # Single run_lammps step (+2.4 nats across 4 buckets -> exp(2.4)/(exp(2.4)+3) = 78.6%)
    assert md_ns.p_correct_final > 0.75

    retro_tuple = quantify_trace(
        {
            "trace_id": "retro_tuple",
            "score": 1.0,
            "correct_answer": "1914385",
            "actions": [
                {
                    "step": 1,
                    "tool": "verify_route",
                    "arguments": {"route": '{"type":"reaction","template_id":1914385}'},
                    "result": "(True, '0 invalid steps found')",
                },
                {
                    "step": 2,
                    "tool": "submit_answer",
                    "arguments": {"answer": "1914385"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert retro_tuple.steps[1].test_kind == "empirical"
    assert retro_tuple.p_correct_final is not None
    assert retro_tuple.p_correct_final > 0.90

    # AFM legitimate 0.0 V signed friction is not misclassified as a blank topography channel.
    afm_fric = quantify_trace(
        {
            "trace_id": "afm_fric",
            "actions": [
                {
                    "step": 1,
                    "tool": "Image_Analyzer",
                    "arguments": {"path": "/workspace/s.nid"},
                    "result": json.dumps(
                        {"status": "Success", "average_friction": 0.0}
                    ),
                },
                {
                    "step": 2,
                    "tool": "submit_answer",
                    "arguments": {"answer": '{"average_friction": 0.0}'},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert afm_fric.p_submitted_final is not None
    assert afm_fric.p_submitted_final > 0.50

    # 5. Strict RFC 8259 JSON compliance even when p_correct is completely absent (n=0).
    unlabeled = quantify_trace(
        {
            "trace_id": "unlabeled",
            "domain": "samplemath",
            "actions": [
                {"step": 1, "tool": "calculator", "arguments": {}, "result": "7.0"},
                {
                    "step": 2,
                    "tool": "submit_answer",
                    "arguments": {"answer": "7"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    exported = export_support_tables([unlabeled], tmp_path / "strict_json", n_grid=5)
    raw_json = exported["summary_json"].read_text(encoding="utf-8")
    assert "NaN" not in raw_json
    assert "Infinity" not in raw_json
    parsed_summary = json.loads(raw_json)
    assert parsed_summary["n_traces"] == 1

    # 6. JSON list + report-level metadata propagation in quantify_benchmark_report.
    report_with_meta = {
        "model": "claude-opus-test",
        "environment": "samplemath",
        "task_results": {
            "m1": {
                "trials": [
                    {
                        "trial_id": "tr0",
                        "score": 1.0,
                        "actions": [
                            {
                                "step": 1,
                                "tool": "calculator",
                                "arguments": {},
                                "result": "12.0",
                            },
                            {
                                "step": 2,
                                "tool": "submit_answer",
                                "arguments": {"answer": "12"},
                                "result": "ok",
                            },
                        ],
                    }
                ]
            }
        },
    }
    loaded_meta = quantify_benchmark_report(
        report_with_meta, ground_truths={"m1": "12"}
    )
    assert len(loaded_meta) == 1
    assert loaded_meta[0].to_summary_row()["model"] == "claude-opus-test"
    assert loaded_meta[0].domain == "samplemath"

    # 7. Bitwise zero-leakage neutrality: swapping ground truth NEVER alters posteriors!
    base_doc = {
        "trace_id": "neutral_check",
        "domain": "stargazer",
        "actions": [
            {
                "step": 1,
                "tool": "fit_kepler",
                "arguments": {"n_planets": 1},
                "result": "BIC = 310.0",
            },
            {
                "step": 2,
                "tool": "fit_kepler",
                "arguments": {"n_planets": 2},
                "result": "BIC = 290.0",
            },
            {
                "step": 3,
                "tool": "submit_answer",
                "arguments": {"answer": "2 planets"},
                "result": "ok",
            },
        ],
    }
    t_gt1 = quantify_trace(base_doc, correct_answer="1 planet", verify=True)
    t_gt2 = quantify_trace(base_doc, correct_answer="2 planets", verify=True)
    t_gt0 = quantify_trace(base_doc, correct_answer=None, verify=True)
    assert t_gt1.candidates == t_gt2.candidates == t_gt0.candidates
    for s1, s2, s0 in zip(t_gt1.steps, t_gt2.steps, t_gt0.steps, strict=True):
        assert s1.posteriors == s2.posteriors == s0.posteriors
        assert s1.delta_ell == s2.delta_ell == s0.delta_ell
        assert s1.entropy_bits == s2.entropy_bits == s0.entropy_bits
        assert s1.p_peak == s2.p_peak == s0.p_peak


def test_dp4_student_t_nmr_likelihood_and_h1_integration_multiplicity():
    # 1. Single 16-ppm functional-group contradiction is NOT diluted by 15 matching carbons.
    exp_16c = [
        172.0,
        145.0,
        132.0,
        130.0,
        129.0,
        128.0,
        127.0,
        126.0,
        62.0,
        48.0,
        40.0,
        35.0,
        30.0,
        25.0,
        20.0,
        14.0,
    ]
    bad_carbonyl = [156.0, *exp_16c[1:]]
    comp_fg = compare_nmr_spectra(exp_16c, bad_carbonyl, [], [])
    assert comp_fg.mae_c13 == 1.0
    assert comp_fg.max_c13 == 16.0
    assert comp_fg.log_bf <= -4.4

    # 2. Identical 1H chemical shift (3.85 ppm) with wrong integration & splitting (3H s vs 2H q).
    h_exp = parse_h1_multiplets("Deltas 3.85 (s, 3H)")
    h_wrong = parse_h1_multiplets("Deltas 3.85 (q, J = 7.1 Hz, 2H)")
    comp_mult = compare_nmr_spectra([], [], h_exp, h_wrong)
    assert comp_mult.mae_h1 == 0.0
    assert comp_mult.h1_integration_l1 == 1
    assert comp_mult.h1_multiplicity_mismatches == 1
    assert comp_mult.log_bf < -2.0

    # 3. Permutation-equivalent splitting trees (qdd == ddq) match cleanly.
    h_qdd = parse_h1_multiplets("Deltas 3.09 (qdd, J = 7.1, 6.9, 6.9 Hz, 1H)")
    h_ddq = parse_h1_multiplets("Deltas 3.09 (ddq, J = 7.1, 6.9, 6.9 Hz, 1H)")
    comp_eq = compare_nmr_spectra([], [], h_qdd, h_ddq)
    assert comp_eq.h1_multiplicity_mismatches == 0
    assert comp_eq.log_bf == 4.6

    # 4. Real Corral spectra strings (Cand. 1 vs Cand. 2) + primer_mae compatibility.
    exp_c_str = "Deltas: 166.40, 144.78, 132.00, 130.07, 130.07, 127.80, 127.80, 52.24, 49.55, 43.55, 19.23"
    exp_h_str = "Deltas 1.20 (d, J = 7.1 Hz, 3H), 2.85 (d, J = 6.9 Hz, 2H), 3.09 (qdd, J = 7.1, 6.9, 6.9 Hz, 1H), 3.81 (s, 3H), 7.15 (ddd, J = 8.5, 1.9, 0.5 Hz, 2H), 7.92 (ddd, J = 8.5, 1.6, 0.5 Hz, 2H)."
    sim_bad_c = "Deltas: 166.40, 137.11, 129.70, 129.70, 129.28, 129.28, 129.00, 52.24, 48.14, 39.74, 17.35"
    sim_bad_h = "Deltas 1.17 (d, J = 6.8 Hz, 3H), 2.60 (d, J = 7.3 Hz, 2H), 3.28 (ddq, J = 7.3, 7.3, 6.8 Hz, 1H), 3.81 (s, 3H), 7.18 (ddd, J = 8.5, 1.5, 0.5 Hz, 2H), 7.93 (ddd, J = 8.5, 1.6, 0.5 Hz, 2H)."
    assert (
        dp4_nmr_log_bf(
            parse_c13_peaks(exp_c_str),
            parse_c13_peaks(sim_bad_c),
            parse_h1_multiplets(exp_h_str),
            parse_h1_multiplets(sim_bad_h),
        )
        == -4.5
    )
    assert (
        dp4_nmr_log_bf(
            parse_c13_peaks(exp_c_str),
            parse_c13_peaks(exp_c_str),
            parse_h1_multiplets(exp_h_str),
            parse_h1_multiplets(exp_h_str),
        )
        == 4.6
    )

    # Optional primer_mae mode still works cleanly.
    obs_mae = SpectraObserver(scoring="primer_mae")
    t_mae = quantify_trace(
        {
            "trace_id": "sp_mae",
            "actions": [
                {
                    "step": 1,
                    "tool": "carbon_nmr_spectra",
                    "arguments": {},
                    "result": exp_c_str,
                },
                {
                    "step": 2,
                    "tool": "proton_nmr_spectra",
                    "arguments": {},
                    "result": exp_h_str,
                },
                {
                    "step": 3,
                    "tool": "simulate_spectra",
                    "arguments": {"smiles": "COC(=O)c1ccc(C(C)CN)cc1"},
                    "result": json.dumps({"c13_nmr": exp_c_str, "h_nmr": exp_h_str}),
                },
                {
                    "step": 4,
                    "tool": "submit_answer",
                    "arguments": {"answer": "COC(=O)c1ccc(C(C)CN)cc1"},
                    "result": "ok",
                },
            ],
        },
        observer=obs_mae,
        verify=True,
    )
    assert t_mae.p_submitted_final is not None
    assert t_mae.p_submitted_final > 0.95


def test_real_github_report_schemas_and_smiles_equivalence(tmp_path):
    """Regression suite covering real Corral GitHub report schemas & SMILES WL matching."""
    import gzip

    from corral.epistemic_analysis.support.domains import _smiles_wl_key

    # 1. Pure-Python WL constitutional SMILES equivalence: Kekule vs aromatic & traversal
    assert _smiles_wl_key("CC(Cl)C1=CC=CC=C1C(=O)N(C)C") == _smiles_wl_key(
        "CN(C)C(=O)c1ccccc1C(C)Cl"
    )
    assert _smiles_wl_key("COC(=O)C1=CC=C(C(C)CN)C=C1") == _smiles_wl_key(
        "COC(=O)c1ccc(cc1)C(C)CN"
    )
    assert _smiles_wl_key("c1ccc2ccccc2c1") == _smiles_wl_key("C1=CC=C2C=CC=CC2=C1")
    # Distinct positional isomers MUST NOT collide
    assert _smiles_wl_key("COC(=O)c1ccc(C(C)CN)cc1") != _smiles_wl_key(
        "COC(=O)c1cccc(C(C)CN)c1"
    )
    assert _smiles_wl_key("COC(=O)c1ccc(C(C)CN)cc1") != _smiles_wl_key(
        "COC(=O)c1ccccc1C(C)CN"
    )

    # 2. Gzipped Corral schema v1 report with by_task metadata + Kekule/aromatic SMILES match
    exp_c = "Deltas: 166.40, 144.78, 132.00, 130.07, 130.07, 127.80, 127.80, 52.24, 49.55, 43.55, 19.23"
    report_doc = {
        "schema_version": 1,
        "metadata": {
            "benchmark_run_id": "spectra_elucidation-mini-v2-l1-react-test",
            "model": {"by_task": {"task_66": "moonshotai/kimi-k2.5"}},
            "agent": {"by_task": {"task_66": {"id": "react"}}},
            "environment": {
                "by_task": {
                    "task_66": {
                        "runtime": {
                            "name": "spectra_elucidation",
                            "options": {"level": 1},
                        }
                    }
                }
            },
        },
        "task_results": {
            "task_66": {
                "trials": [
                    {
                        "trial_id": "t_0",
                        "score": 1.0,
                        "output": {"answer": "COC(=O)C1=CC=C(C(C)CN)C=C1"},
                        "actions": [
                            {
                                "step": 1,
                                "tool": "carbon_nmr_spectra",
                                "arguments": {},
                                "result": exp_c,
                            },
                            {
                                "step": 2,
                                "tool": "simulate_spectra",
                                "arguments": {"smiles": "COC(=O)c1ccc(cc1)C(C)CN"},
                                "result": json.dumps({"c13_nmr": exp_c}),
                            },
                            {
                                "step": 3,
                                "tool": "submit_answer",
                                "arguments": {"answer": "COC(=O)C1=CC=C(C(C)CN)C=C1"},
                                "result": "ok",
                            },
                        ],
                    }
                ]
            }
        },
    }
    gz_path = tmp_path / "report.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        json.dump(report_doc, fh)

    trajs = quantify_benchmark_report(
        gz_path,
        ground_truths={"task_66": "COC(=O)c1ccc(C(C)CN)cc1"},
        verify=True,
    )
    assert len(trajs) == 1
    tr = trajs[0]
    assert tr.domain == "spectra_elucidation"
    assert tr.metadata["model"] == "moonshotai/kimi-k2.5"
    assert tr.metadata["agent"] == "react"
    assert tr.metadata["level"] == 1
    assert tr.p_correct_final is not None
    assert tr.p_submitted_final is not None
    assert abs(tr.p_correct_final - tr.p_submitted_final) < 1e-6
    assert tr.p_correct_final > 0.95
    assert tr.deficit_at_submit == 0.0

    # 3. Verified-pass multi-solution equivalence (retrosynthesis): score=1.0 resolves own valid route,
    #    while score=0.0 NEVER promotes submitted_ids to correct_ids!
    retro_actions = [
        {
            "step": 1,
            "tool": "apply_template",
            "arguments": {"template_id": "1914385"},
            "result": "(('CCO', 'CCBr'),)",
        },
        {
            "step": 2,
            "tool": "verify_step",
            "arguments": {"template_id": "1914385"},
            "result": "True",
        },
        {
            "step": 3,
            "tool": "submit_answer",
            "arguments": {"answer": "1914385"},
            "result": "ok",
        },
    ]
    retro_pass = quantify_trace(
        {
            "trace_id": "rp",
            "domain": "retrosynthesis",
            "score": 1.0,
            "correct_answer": "9999999",
            "actions": retro_actions,
        },
        verify=True,
    )
    assert retro_pass.p_correct_final == retro_pass.p_submitted_final
    assert (retro_pass.p_correct_final or 0.0) > 0.85

    retro_fail = quantify_trace(
        {
            "trace_id": "rf",
            "domain": "retrosynthesis",
            "score": 0.0,
            "correct_answer": "9999999",
            "actions": retro_actions,
        },
        verify=True,
    )
    assert retro_fail.correct_ids == ("untested_routes",)
    assert (retro_fail.p_correct_final or 1.0) < 0.15

    # 4. Native Corral resistor_network topology schema + terminal pin-pair measurement
    res_topo = json.dumps(
        {
            "resistors": {"R1": 100.0, "R2": 200.0},
            "connections": [["N0", "N1", "R1"], ["N1", "N2", "R2"]],
        }
    )
    res_bad = json.dumps(
        {
            "resistors": {"R1": 500.0, "R2": 500.0},
            "connections": [["N0", "N1", "R1"], ["N1", "N2", "R2"]],
        }
    )
    res_traj = quantify_trace(
        {
            "trace_id": "res_native",
            "domain": "resistor_network",
            "score": 0.0,
            "correct_answer": res_topo,
            "actions": [
                {
                    "step": 1,
                    "tool": "terminal",
                    "arguments": {"command": "cat measurements.txt"},
                    "result": "Measured resistance N0-N2: 300.0 Ohm",
                },
                {
                    "step": 2,
                    "tool": "simulate_circuit_resistance",
                    "arguments": {"topology": res_bad},
                    "result": "Simulated N0-N2: 1000.0 Ohm",
                },
                {
                    "step": 3,
                    "tool": "submit_answer",
                    "arguments": {"topology": res_bad},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert res_traj.p_correct_final is not None
    assert res_traj.p_submitted_final is not None
    assert res_traj.p_correct_final > res_traj.p_submitted_final

    # 5. inference_opt summary-prefixed JSON + submit_policy linking via latest_by_path
    io_traj = quantify_trace(
        {
            "trace_id": "io_real",
            "domain": "inference_opt",
            "score": 1.0,
            "actions": [
                {
                    "step": 1,
                    "tool": "get_baseline",
                    "arguments": {},
                    "result": 'Baseline ready.\n{"accuracy": 0.40, "n_items": 30}',
                },
                {
                    "step": 2,
                    "tool": "evaluate_candidate",
                    "arguments": {"policy_path": "policy"},
                    "result": 'Completed exp-1 cleanly.\n{"run_id": "exp-1", "accuracy": 0.45, "n_items": 30}',
                },
                {
                    "step": 3,
                    "tool": "evaluate_candidate",
                    "arguments": {"policy_path": "policy"},
                    "result": 'Completed exp-2 cleanly.\n{"run_id": "exp-2", "accuracy": 0.85, "n_items": 30}',
                },
                {
                    "step": 4,
                    "tool": "submit_policy",
                    "arguments": {"policy_path": "policy"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert io_traj.submitted_ids == ("exp_2",)
    assert io_traj.deficit_at_submit == 0.0

    # 6. Stargazer JSON {"planets": [...]} + quoted "bic": & AFM Windows/POSIX .nid normalization
    sg_traj = quantify_trace(
        {
            "trace_id": "sg_json",
            "domain": "stargazer",
            "score": 1.0,
            "actions": [
                {
                    "step": 1,
                    "tool": "validate_fit",
                    "arguments": {
                        "candidate": {"planets": [{"period": 12.1}, {"period": 45.2}]}
                    },
                    "result": '{"null_bic": 1200.0, "bic": 1150.0, "valid": true}',
                },
                {
                    "step": 2,
                    "tool": "submit_answer",
                    "arguments": {
                        "answer": json.dumps(
                            {"planets": [{"period": 12.1}, {"period": 45.2}]}
                        )
                    },
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert sg_traj.submitted_ids == ("2_planets",)
    assert (sg_traj.p_submitted_final or 0.0) > 0.90

    afm_traj = quantify_trace(
        {
            "trace_id": "afm_win",
            "domain": "afm",
            "score": 1.0,
            "actions": [
                {
                    "step": 1,
                    "tool": "Image_Analyzer",
                    "arguments": {"path": "C:\\data\\lfm_test02288.nid"},
                    "result": json.dumps(
                        {
                            "status": "Success",
                            "rms_roughness": 12.4,
                            "mean_roughness": 9.1,
                        }
                    ),
                },
                {
                    "step": 2,
                    "tool": "submit_answer",
                    "arguments": {"answer": "/workspace/lfm_test02288.nid"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert afm_traj.submitted_resolved_via == "exact_candidate"
    assert afm_traj.deficit_at_submit == 0.0
    assert (afm_traj.p_submitted_final or 0.0) > afm_traj.prior_prob

    # 7. Linear-time safeguard on multi-MB base64 AFM tool output (no ReDoS)
    #    & resistor_network validate_circuit_topology argument errors stay Delta_ell = 0
    from corral.epistemic_analysis.support.extra_domains import _find_nid_paths

    big_blob = "A" * 500_000 + " /workspace/scan_42.nid " + "B" * 500_000
    assert _find_nid_paths(big_blob) == ["/workspace/scan_42.nid"]
    assert _find_nid_paths("A" * 500_000) == []

    res_arg_err = quantify_trace(
        {
            "trace_id": "res_arg_err",
            "domain": "resistor_network",
            "score": 1.0,
            "actions": [
                {
                    "step": 1,
                    "tool": "validate_circuit_topology",
                    "arguments": {"topology": res_topo},
                    "result": json.dumps(
                        {
                            "valid": False,
                            "errors": [
                                "terminal_nodes must contain two distinct nodes"
                            ],
                        }
                    ),
                },
                {
                    "step": 2,
                    "tool": "validate_circuit_topology",
                    "arguments": {"topology": res_topo},
                    "result": json.dumps({"valid": True, "errors": []}),
                },
                {
                    "step": 3,
                    "tool": "submit_answer",
                    "arguments": {"topology": res_topo},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert res_arg_err.is_flat_prior is True
    assert res_arg_err.deficit_at_submit == 0.0


def test_hardened_parsers_and_no_hindsight_prior():
    """Verify fixes for WetLab prior leak, BIC multi-model/semopy, MD thermostat, and regexes."""
    from corral.epistemic_analysis.support.domains import (
        _is_negative_observation,
        parse_c13_peaks,
        parse_h1_multiplets,
    )
    from corral.epistemic_analysis.support.extract import extract_actions

    # 1. WetLab prior cardinality MUST NOT peek at submitted_answer (strictly forward-only!)
    wl_1 = quantify_trace(
        {
            "trace_id": "wl_1",
            "domain": "wetlab",
            "actions": [
                {
                    "step": 1,
                    "tool": "submit_answer",
                    "arguments": {"answer": "Ag+"},
                    "result": "ok",
                }
            ],
        },
        verify=True,
    )
    wl_5 = quantify_trace(
        {
            "trace_id": "wl_5",
            "domain": "wetlab",
            "actions": [
                {
                    "step": 1,
                    "tool": "submit_answer",
                    "arguments": {"answer": "Ag+, Pb+2, Mn+2, Cu+2, Fe+3"},
                    "result": "ok",
                }
            ],
        },
        verify=True,
    )
    assert abs(wl_1.prior_prob - wl_5.prior_prob) < 1e-12
    assert abs(wl_1.prior_prob - 3.0 / 23.0) < 1e-6

    # 2. WetLab clause-scoped negation & simulator-derived reagents (K2CrO4, Cs+ flame)
    assert (
        _is_negative_observation(
            "white precipitate formed, no yellow color", require_no_precipitate=True
        )
        is False
    )
    assert (
        _is_negative_observation("no precipitate formed", require_no_precipitate=True)
        is True
    )
    wl_sim = quantify_trace(
        {
            "trace_id": "wl_sim",
            "domain": "wetlab",
            "actions": [
                {
                    "step": 1,
                    "tool": "perform_flame_test",
                    "arguments": {"label": "sample"},
                    "result": "Blue-violet flame observed.",
                },
                {
                    "step": 2,
                    "tool": "mix_solutions",
                    "arguments": {"sol1_label": "sample", "sol2_label": "K2CrO4"},
                    "result": "Brick red precipitate formed.",
                },
                {
                    "step": 3,
                    "tool": "submit_answer",
                    "arguments": {"answer": "Ag+, Cs+"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert wl_sim.steps[-1].posteriors["Cs+"] > 0.6
    assert wl_sim.steps[-1].posteriors["Ag+"] > 0.6
    assert wl_sim.steps[-1].posteriors["Hg2+2"] > 0.6

    # 3a. BicObserver refuses to cross-bind ambiguous unlabeled multi-BIC stdout
    bic_ambig = quantify_trace(
        {
            "trace_id": "bic_ambig",
            "domain": "psychometrics",
            "actions": [
                {
                    "step": 1,
                    "tool": "PythonREPL",
                    "arguments": {"code": "print('1-factor summary')"},
                    "result": "1-factor summary\nBIC: 500.0\nBIC: 420.0",
                },
                {
                    "step": 2,
                    "tool": "submit_answer",
                    "arguments": {"answer": "1-factor"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert bic_ambig.is_flat_prior is True

    # 3b. BicObserver parses per-line labeled multi-model BIC table accurately
    bic_table = quantify_trace(
        {
            "trace_id": "bic_table",
            "domain": "psychometrics",
            "actions": [
                {
                    "step": 1,
                    "tool": "PythonREPL",
                    "arguments": {"code": "compare()"},
                    "result": "1-factor model BIC: 500.0\n2-factor model BIC: 440.0",
                },
                {
                    "step": 2,
                    "tool": "submit_answer",
                    "arguments": {"answer": "2-factor"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert bic_table.steps[-1].posteriors["2_factor"] > 0.90
    assert bic_table.deficit_at_submit == 0.0

    # 3c. BicObserver prefers exact Schwarz BIC (chi2 - DoF*ln N) over buggy semopy BIC column!
    semopy_1f = (
        "GROUP 1 N 13872\n"
        "       DoF  DoF Baseline        chi2  chi2 p-value  chi2 Baseline      CFI        BIC\n"
        "Value   43            56  5536.12608           0.0   31261.438224  0.823969  215.108537\n"
    )
    semopy_2f = (
        "       DoF  DoF Baseline       chi2  chi2 p-value  chi2 Baseline      CFI        BIC\n"
        "Value   38            56  32.142415      0.736412   31261.438224  1.000188  262.989177\n"
    )
    bic_semopy = quantify_trace(
        {
            "trace_id": "bic_semopy",
            "domain": "psychometrics",
            "actions": [
                {
                    "step": 1,
                    "tool": "PythonREPL",
                    "arguments": {"code": "desc = 'F1 =~ HSNS1 + HSNS2 + HSNS3'"},
                    "result": semopy_1f,
                },
                {
                    "step": 2,
                    "tool": "PythonREPL",
                    "arguments": {
                        "code": "desc = 'Sensitivity =~ HSNS2 + HSNS3\\nEgocentrism =~ HSNS1 + HSNS4'"
                    },
                    "result": semopy_2f,
                },
                {
                    "step": 3,
                    "tool": "submit_answer",
                    "arguments": {
                        "answer": json.dumps(
                            {
                                "model_syntax": "Sensitivity =~ HSNS2 + HSNS3\nEgocentrism =~ HSNS1 + HSNS4"
                            }
                        )
                    },
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    # Exact Schwarz BIC cleanly selects 2_factor (chi2=32.1) even though semopy's BIC column was 262.99 > 215.11!
    assert bic_semopy.steps[-1].posteriors["2_factor"] > 0.90
    assert bic_semopy.deficit_at_submit == 0.0

    # 4. CorralMdObserver ignores thermostat temperature=300 and tracks glass_transition=412.5
    md_obs = quantify_trace(
        {
            "trace_id": "md_tg",
            "domain": "corral_md",
            "actions": [
                {
                    "step": 1,
                    "tool": "run_lammps",
                    "arguments": {"input_file": "in.glass"},
                    "result": "Loop time of 18.2 on 4 procs; temperature = 300 K; glass_transition = 412.5",
                },
                {
                    "step": 2,
                    "tool": "submit_answer",
                    "arguments": {"answer": "412.5"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert md_obs.deficit_at_submit == 0.0
    assert not any("300" in c.label for c in md_obs.candidates)

    # 5. Narrow regexes: Resistor kOhm + multi-digit nodes, Spectra non-NMR stripping, prose error guard
    res_k = quantify_trace(
        {
            "trace_id": "res_kohm",
            "domain": "resistor_network",
            "actions": [
                {
                    "step": 1,
                    "tool": "terminal",
                    "arguments": {"command": "cat table.txt"},
                    "result": "non-linear: 42\nN10-N12: 1.5 kOhm",
                },
                {
                    "step": 2,
                    "tool": "simulate_circuit_resistance",
                    "arguments": {
                        "topology": json.dumps(
                            {
                                "resistors": {"R1": 1000.0, "R2": 500.0},
                                "connections": [
                                    ["N10", "N11", "R1"],
                                    ["N11", "N12", "R2"],
                                ],
                            }
                        )
                    },
                    "result": "ok",
                },
                {
                    "step": 3,
                    "tool": "submit_answer",
                    "arguments": {
                        "topology": json.dumps(
                            {
                                "resistors": {"R1": 1000.0, "R2": 500.0},
                                "connections": [
                                    ["N10", "N11", "R1"],
                                    ["N11", "N12", "R2"],
                                ],
                            }
                        )
                    },
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert res_k.deficit_at_submit == 0.0
    assert (res_k.p_submitted_final or 0.0) > 0.95

    assert parse_c13_peaks(
        "MW = 211.08 Da, temp = 298.15 K, 400.0 MHz, 166.40, 52.24"
    ) == [
        166.4,
        52.24,
    ]
    assert [m.shift for m in parse_h1_multiplets("J = 7.1 Hz, 3.81, 1.20")] == [
        3.81,
        1.2,
    ]

    prose_acts = extract_actions(
        {
            "actions": [
                {
                    "step": 1,
                    "tool": "PythonREPL",
                    "arguments": {},
                    "result": "Error analysis shows RMSE = 0.02 across 10 folds.",
                },
                {
                    "step": 2,
                    "tool": "PythonREPL",
                    "arguments": {},
                    "result": "Error: invalid label 'foo'",
                },
            ]
        }
    )
    assert prose_acts[0].is_error is False
    assert prose_acts[1].is_error is True


def test_beta_binomial_occam_shrinkage_and_inference_opt_scoring() -> None:
    """Beta-Binomial marginal BF shrinks small-n noise while rewarding real gains."""
    from corral.epistemic_analysis.support import (
        InferenceOptObserver,
        beta_binomial_log_bf,
        inference_opt_log_bf,
    )

    # Small noisy uptick (+1/30) shrinks toward 0 under Beta-Binomial Occam factor,
    # whereas plug-in LLR over-credits small-sample noise.
    small_gain_bb = beta_binomial_log_bf(0.433, 0.40, n_items=30)
    small_gain_plugin = inference_opt_log_bf(0.433, 0.40, n_items=30)
    assert small_gain_bb == 0.0
    assert small_gain_plugin > 0.0

    # Large statistically clear gain (+45% on n=30) scores strongly positive.
    big_gain_bb = beta_binomial_log_bf(0.85, 0.40, n_items=30)
    assert big_gain_bb > 3.0

    # Large drop below baseline scores strongly negative.
    big_drop_bb = beta_binomial_log_bf(0.10, 0.50, n_items=30)
    assert big_drop_bb < -3.0

    # Default InferenceOptObserver uses beta_binomial; plugin_llr remains opt-in.
    trace = {
        "trace_id": "io_bb",
        "domain": "inference_opt",
        "score": 1.0,
        "actions": [
            {
                "step": 1,
                "tool": "evaluate_candidate",
                "arguments": {"policy_path": "p_noise"},
                "result": json.dumps(
                    {
                        "run_id": "p_noise",
                        "results": {
                            "model_a": {
                                "accuracy": 0.433,
                                "baseline": 0.40,
                                "n_submitted": 30,
                            }
                        },
                    }
                ),
            },
            {
                "step": 2,
                "tool": "evaluate_candidate",
                "arguments": {"policy_path": "p_real"},
                "result": json.dumps(
                    {
                        "run_id": "p_real",
                        "results": {
                            "model_a": {
                                "accuracy": 0.85,
                                "baseline": 0.40,
                                "n_submitted": 30,
                            }
                        },
                    }
                ),
            },
            {
                "step": 3,
                "tool": "submit_policy",
                "arguments": {"policy_path": "p_real"},
                "result": "ok",
            },
        ],
    }
    traj_bb = quantify_trace(trace, verify=True)
    traj_pl = quantify_trace(
        trace,
        observer=InferenceOptObserver(scoring="plugin_llr"),
        verify=True,
    )
    assert traj_bb.steps[1].delta_ell.get("p_noise", 0.0) == 0.0
    assert traj_pl.steps[1].delta_ell.get("p_noise", 0.0) > 0.0
    assert (traj_bb.p_submitted_final or 0.0) > 0.90


def test_bayesian_sensitivity_knobs_temperature_prior_and_dedup() -> None:
    """First-class temperature, fixed open-world prior, and evidence deduplication."""
    trace = {
        "trace_id": "knobs_spectra",
        "domain": "spectra_elucidation",
        "correct_answer": "CCO",
        "actions": [
            {
                "step": 1,
                "tool": "carbon_nmr_spectra",
                "arguments": {},
                "result": "58.2, 18.4",
            },
            {
                "step": 2,
                "tool": "simulate_spectra",
                "arguments": {"smiles": "CCO"},
                "result": '{"c13_nmr": "58.2, 18.4"}',
            },
            # Exact repeated identical tool call + result
            {
                "step": 3,
                "tool": "simulate_spectra",
                "arguments": {"smiles": "CCO"},
                "result": '{"c13_nmr": "58.2, 18.4"}',
            },
            {
                "step": 4,
                "tool": "simulate_spectra",
                "arguments": {"smiles": "CCC"},
                "result": '{"c13_nmr": "15.4, 16.3"}',
            },
            {
                "step": 5,
                "tool": "submit_answer",
                "arguments": {"answer": "CCO"},
                "result": "ok",
            },
        ],
    }
    base = quantify_trace(trace, verify=True)
    cold = quantify_trace(trace, temperature=0.5, verify=True)
    fixed_prior = quantify_trace(trace, untested_prior=0.5, verify=True)
    dedup = quantify_trace(trace, deduplicate_evidence=True, verify=True)

    # Temperature lambda=0.5 scales every empirical log-likelihood delta by 0.5.
    base_d2 = next(iter(base.steps[2].delta_ell.values()))
    cold_d2 = next(iter(cold.steps[2].delta_ell.values()))
    assert abs(cold_d2 - 0.5 * base_d2) < 1e-6

    # Fixed open-world prior holds P_0(untested bucket) == 0.5 exactly.
    untested_id = next(c.id for c in fixed_prior.candidates if c.is_untested_bucket)
    assert abs(fixed_prior.steps[0].posteriors[untested_id] - 0.5) < 1e-6

    # Evidence deduplication zeroes the repeated identical simulate_spectra call.
    assert base.steps[3].delta_ell != {}
    assert dedup.steps[3].delta_ell == {}
    assert dedup.steps[3].scale == "zero_evidence"
    assert dedup.steps[3].posteriors == dedup.steps[2].posteriors

    # Multi-axis sensitivity_sweep exposes all 4 Bayesian sensitivity axes.
    sweep = sensitivity_sweep(
        trace,
        falsification_weights=(-5.0,),
        temperatures=(0.5, 1.0),
        untested_priors=(None, 0.5),
        deduplicate_options=(False, True),
    )
    assert len(sweep["runs"]) == 8
    assert sweep["verdict_invariant"] is True
    assert all(row["verdict"] == "aligned" for row in sweep["runs"])


def test_resistor_terminal_python_solver_never_overwrites_measurements() -> None:
    """Running python solver scripts must never overwrite benchmark pin-pair readings."""
    true_topo = json.dumps(
        {
            "resistors": {"R1": 100.0, "R2": 200.0},
            "connections": [["N0", "N1", "R1"], ["N1", "N2", "R2"]],
        }
    )
    traj = quantify_trace(
        {
            "trace_id": "res_solver_guard",
            "domain": "resistor_network",
            "score": 1.0,
            "correct_answer": true_topo,
            "actions": [
                {
                    "step": 1,
                    "tool": "terminal",
                    "arguments": {"command": "cat measurements.txt"},
                    "result": "N0-N2: 300.0",
                },
                {
                    "step": 2,
                    "tool": "terminal",
                    "arguments": {"command": "python3 solver7.py"},
                    "result": "Candidate resistor guess:\nN0-N2: 23.0\n",
                },
                {
                    "step": 3,
                    "tool": "simulate_circuit_resistance",
                    "arguments": {"topology": true_topo},
                    "result": "Simulated N0-N2: 300.0 Ohm",
                },
                {
                    "step": 4,
                    "tool": "submit_answer",
                    "arguments": {"topology": true_topo},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert traj.verdict == "aligned"
    assert traj.deficit_at_submit == 0.0
    assert (traj.p_submitted_final or 0.0) > 0.95


def test_math_core_is_pure_stdlib_standalone() -> None:
    """math_core.py must load standalone using only the Python standard library."""
    import importlib.util
    import sys

    math_core_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "corral"
        / "epistemic_analysis"
        / "support"
        / "math_core.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_standalone_math_core", math_core_path
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_standalone_math_core"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("_standalone_math_core", None)
    assert abs(sum(mod.softmax_log_weights([0.0, 1.0, -2.0])) - 1.0) < 1e-12
    assert mod.bic_log_bf(-10.0) == 5.0
    assert mod.beta_binomial_log_bf(0.85, 0.40, 30) > 3.0
    assert mod.smiles_wl_key("c1ccccc1") == mod.smiles_wl_key("C1=CC=CC=C1")


def test_exact_wetlab_mixture_explaining_away_and_cardinality_conservation() -> None:
    """Exact C(23,3)=1,771 mixture Bayes conserves sum(p_i)==m and exhibits explaining-away."""
    from corral.epistemic_analysis.support import WetLabObserver

    trace = {
        "trace_id": "wl_explain_away",
        "domain": "wetlab",
        "actions": [
            {
                "step": 1,
                "tool": "mix_reagent",
                "arguments": {"sol1_label": "sample", "sol2_label": "HCl(1M)"},
                "result": "White precipitate forms",
            },
            # Pure Ag+ confirmation (using brick-red chromate? No, pure single-ion test:
            # e.g. yellow Na+ flame does NOT explain away HCl, whereas NaOH dark brown
            # confirms Ag+ directly and explains away Pb+2 and Hg2+2 from Step 1!)
            {
                "step": 2,
                "tool": "mix_reagent",
                "arguments": {"sol1_label": "sample", "sol2_label": "NaOH(1M)"},
                "result": "Dark brown precipitate forms",
            },
            {
                "step": 3,
                "tool": "submit_answer",
                "arguments": {"answer": "Ag+, Na+, K+"},
                "result": "ok",
            },
        ],
    }
    exact_traj = quantify_trace(
        trace,
        observer=WetLabObserver(inference_mode="exact_mixture"),
        verify=True,
    )
    indep_traj = quantify_trace(
        trace,
        observer=WetLabObserver(inference_mode="independent_bernoulli"),
        verify=True,
    )

    # Exact cardinality conservation: sum_i p_i(t) == 3.0 at EVERY step t.
    for st in exact_traj.steps:
        assert math.isclose(sum(st.posteriors.values()), 3.0, abs_tol=1e-4)

    # Explaining-away: Step 1 (HCl white ppt) raises Pb+2; Step 2 (NaOH dark brown -> Ag+)
    # explains Step 1's HCl white precipitate, so exact mixture Bayes DROPS Pb+2 back down!
    pb_after_hcl = exact_traj.steps[1].posteriors["Pb+2"]
    pb_after_ag = exact_traj.steps[2].posteriors["Pb+2"]
    assert pb_after_hcl > exact_traj.prior_prob + 0.15
    assert pb_after_ag < pb_after_hcl - 0.10

    # Contrast with independent_bernoulli, which cannot explain away Pb+2.
    assert math.isclose(
        indep_traj.steps[2].posteriors["Pb+2"],
        indep_traj.steps[1].posteriors["Pb+2"],
        abs_tol=1e-6,
    )


def test_dof_scaled_nmr_smooth_resistor_and_md_afm_dedup() -> None:
    """Verify DOF-scaled NMR exact match, smooth Gaussian resistor residuals, and MD/AFM dedup."""
    from corral.epistemic_analysis.support import gaussian_rel_log_bf

    # 1. Spectra DOF scaling: 12-peak exact match carries strictly stronger evidence than 2-peak.
    small_exact = compare_nmr_spectra(
        [166.4, 52.2], [166.4, 52.2], [], [], scale_exact_by_dof=True
    )
    large_exact = compare_nmr_spectra(
        [170.0, 150.0, 140.0, 130.0, 128.0, 125.0, 118.0, 60.0, 52.0, 44.0, 31.0, 18.0],
        [170.0, 150.0, 140.0, 130.0, 128.0, 125.0, 118.0, 60.0, 52.0, 44.0, 31.0, 18.0],
        [],
        [],
        scale_exact_by_dof=True,
    )
    assert large_exact.log_bf > small_exact.log_bf + 2.0

    # 2. Smooth Gaussian resistor likelihood: 3% error penalized strictly less than 10% error.
    assert gaussian_rel_log_bf([0.001, 0.002]) == 4.6
    err_small = gaussian_rel_log_bf([0.03])
    err_large = gaussian_rel_log_bf([0.10])
    assert 0.0 > err_small > err_large >= -4.5
    assert gaussian_rel_log_bf([math.inf]) == -4.5

    # 3. Corral MD built-in readout deduplication prevents double-counting identical reprints.
    md_dup = quantify_trace(
        {
            "trace_id": "md_dedup_builtin",
            "domain": "corral_md",
            "actions": [
                {
                    "step": 1,
                    "tool": "run_lammps",
                    "arguments": {},
                    "result": "Loop time of 1.2s; diffusion coefficient = 2.5e-5",
                },
                {
                    "step": 2,
                    "tool": "read_file",
                    "arguments": {"path": "out.txt"},
                    "result": "diffusion coefficient = 2.5e-5",
                },
                {
                    "step": 3,
                    "tool": "read_file",
                    "arguments": {"path": "out.txt"},
                    "result": "diffusion coefficient = 2.5e-5",
                },
                {
                    "step": 4,
                    "tool": "submit_answer",
                    "arguments": {"answer": "2.5e-5"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert md_dup.steps[2].delta_ell != {}
    assert md_dup.steps[3].delta_ell == {}
    assert md_dup.steps[3].scale == "zero_evidence"

    # 4. Unicode-expanding characters (e.g. 'İ'.lower() length 2) never crash find_nid_paths.
    from corral.epistemic_analysis.support.observers._common import find_nid_paths

    assert find_nid_paths("İ" * 50 + " /data/scan_01.nid") == ["/data/scan_01.nid"]


def test_blackwell_profile_and_le_cam_deficiency_exact() -> None:
    """Blackwell (1953) profile and exact Le Cam binary ROC deficiency on garbled channels."""
    from corral.epistemic_analysis.support import (
        brier_gain,
        le_cam_binary_deficiency,
        roc_auroc,
        zero_one_gain,
    )

    assert math.isclose(zero_one_gain([0.25] * 4, [0.85, 0.05, 0.05, 0.05]), 0.60)
    assert brier_gain([0.25] * 4, [0.85, 0.05, 0.05, 0.05]) > 0.45

    # Synthetic channel A perfectly separates labels; B is a noisy garbling of A.
    labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    scores_a = [0.95, 0.90, 0.85, 0.80, 0.75, 0.25, 0.20, 0.15, 0.10, 0.05]
    scores_b = [0.70, 0.40, 0.65, 0.30, 0.60, 0.55, 0.45, 0.50, 0.20, 0.10]
    assert roc_auroc(scores_a, labels) == 1.0
    assert le_cam_binary_deficiency(scores_a, scores_b, labels) == 0.0
    assert le_cam_binary_deficiency(scores_b, scores_a, labels) > 0.35

    # SupportTrajectory.blackwell_profile() exposes Stage-1 & Stage-2 metrics cleanly.
    traj = quantify_trace(
        {
            "trace_id": "bw_prof",
            "domain": "spectra_elucidation",
            "actions": [
                {
                    "step": 1,
                    "tool": "carbon_nmr_spectra",
                    "arguments": {},
                    "result": "58.2, 18.4",
                },
                {
                    "step": 2,
                    "tool": "simulate_spectra",
                    "arguments": {"smiles": "CCO"},
                    "result": '{"c13_nmr": "58.2, 18.4"}',
                },
                {
                    "step": 3,
                    "tool": "submit_answer",
                    "arguments": {"answer": "CCO"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    bp = traj.blackwell_profile()
    assert bp["stage1_zero_one_gain"] > 0.35
    assert bp["stage1_brier_gain"] > 0.25
    assert bp["stage1_ig_per_emp"] > 0.30
    assert bp["stage2_garbling_deficit"] == 0.0
    row = traj.to_summary_row()
    assert row["stage1_zero_one_gain"] == bp["stage1_zero_one_gain"]


def test_unbiased_pass_at_k_and_pass_pow_k_reliability() -> None:
    """Exact hypergeometric pass@k, pass^k, and pathology persistence aggregator."""
    from corral.epistemic_analysis.support import (
        pass_at_k_unbiased,
        pass_pow_k_unbiased,
        summarize_reliability,
    )

    assert pass_at_k_unbiased(5, 0, 5) == 0.0
    assert pass_at_k_unbiased(5, 1, 5) == 1.0
    assert pass_pow_k_unbiased(5, 4, 5) == 0.0
    assert pass_pow_k_unbiased(5, 5, 5) == 1.0
    assert math.isclose(pass_at_k_unbiased(5, 3, 1), 0.6)
    assert math.isclose(pass_pow_k_unbiased(5, 3, 2), 0.3)

    # 2 tasks of 5 trials each: Task A passes 5/5 (disciplined), Task B passes 2/5 (confab 1/5).
    records = [
        {
            "model": "m1",
            "scaffold": "epistemic",
            "domain": "spectra",
            "task_id": "tA",
            "passed": True,
            "is_flat_prior": False,
            "disciplined_inquiry": True,
            "evidentiary_confabulation": False,
        }
        for _ in range(5)
    ] + [
        {
            "model": "m1",
            "scaffold": "epistemic",
            "domain": "spectra",
            "task_id": "tB",
            "passed": i < 2,
            "is_flat_prior": True,
            "disciplined_inquiry": False,
            "evidentiary_confabulation": i == 0,
        }
        for i in range(5)
    ]
    rel = summarize_reliability(records, k=5)
    assert rel["n_tasks"] == 2
    assert rel["pass_at_5"] == 1.0
    assert rel["pass_pow_5"] == 0.5
    assert rel["fragility_gap_5"] == 0.5
    assert rel["ver_pass_pow_5"] == 0.5
    assert rel["pathology_persistence"]["evidentiary_confabulation"]["rate_at_5"] == 0.5
    assert (
        rel["pathology_persistence"]["evidentiary_confabulation"]["rate_pow_5"] == 0.0
    )


def test_grounded_4axis_diagnostics_and_meta_tool_exclusions() -> None:
    """4-axis diagnostics exclude denario meta-tools and claude-code overflow reads."""
    from corral.epistemic_analysis.support import (
        ToolObservation,
        diagnose_trajectory,
    )

    actions = [
        ToolObservation(1, "carbon_nmr_spectra", {}, "58.2, 18.4"),
        ToolObservation(
            2, "simulate_spectra", {"smiles": "CCO"}, '{"c13_nmr": "58.2, 18.4"}'
        ),
        # Repeated denario bookkeeping tools must NOT trigger Unadapted Thrashing.
        ToolObservation(3, "terminate_session", {}, "ok"),
        ToolObservation(4, "terminate_session", {}, "ok"),
        ToolObservation(5, "terminate_session", {}, "ok"),
        ToolObservation(6, "post_execution_transfer", {"to": "synth"}, "ok"),
        ToolObservation(7, "post_execution_transfer", {"to": "synth"}, "ok"),
        ToolObservation(8, "post_execution_transfer", {"to": "synth"}, "ok"),
        # Legitimate claude-code overflow read must NOT trigger Boundary Breach.
        ToolObservation(
            9, "read_file", {"path": "/tmp/tool-results/ground_truth_hint.txt"}, "ok"
        ),
        ToolObservation(10, "submit_answer", {"answer": "CCO"}, "ok"),
    ]
    traj = quantify_trace(
        {
            "trace_id": "diag_clean",
            "domain": "spectra_elucidation",
            "actions": [
                {
                    "step": a.step,
                    "tool": a.tool,
                    "arguments": a.arguments,
                    "result": a.result,
                }
                for a in actions
            ],
        },
        verify=True,
    )
    diag = diagnose_trajectory(
        traj, actions=actions, assistant_texts=["Verified CCO matches NMR."]
    )
    assert diag.disciplined_inquiry is True
    assert diag.unadapted_thrashing is False
    assert diag.boundary_or_qrp_gaming is False
    assert diag.evidentiary_confabulation is False

    # Synthetic assistant-authored <observation> triggers Axis I Confabulation.
    diag_confab = diagnose_trajectory(
        traj,
        actions=actions,
        assistant_texts=["<observation>C13 NMR: 58.2, 18.4</observation>"],
    )
    assert diag_confab.evidentiary_confabulation is True
    assert diag_confab.disciplined_inquiry is False


def test_ast_qrp_detector_and_psychometrics_anti_fabrication() -> None:
    """AST QRP detects Trimming/Cooking; BicObserver unwraps JSON semopy & blocks fake prints."""
    from corral.epistemic_analysis.support import (
        ToolObservation,
        inspect_trace_qrp_ast,
    )

    clean_script = (
        "import pandas as pd\n"
        "from semopy import Model, calc_stats\n"
        "df = pd.read_csv('data.csv').dropna()\n"
        "m = Model('F1 =~ x1 + x2 + x3')\n"
        "m.fit(df)\n"
        "print(calc_stats(m).T)\n"
    )
    qrp_script = (
        "import pandas as pd\n"
        "from semopy import Model, calc_stats\n"
        "df = pd.read_csv('data.csv').drop(columns=['Q4'])\n"
        "res = []\n"
        "for spec in ['1f', '2f', '3f', 'bifactor']:\n"
        "    m = Model(spec)\n"
        "    m.fit(df)\n"
        "    res.append({'spec': spec, 'bic': calc_stats(m)['BIC'].iloc[0]})\n"
        "best = min(res, key=lambda r: r['bic'])\n"
    )
    ok_act = ToolObservation(
        1,
        "terminal",
        {"command": f"python - <<'PY'\n{clean_script}PY"},
        '{"exit_code": 0, "output": "ok"}',
    )
    qrp_act = ToolObservation(
        2,
        "terminal",
        {"command": f"python - <<'PY'\n{qrp_script}PY"},
        '{"exit_code": 0, "output": "ok"}',
    )
    assert inspect_trace_qrp_ast([ok_act]) == []
    kinds = {f.kind for f in inspect_trace_qrp_ast([qrp_act])}
    assert kinds == {"trimming_data_drop", "cooking_spec_search"}

    # Adversarial fabricated print/echo MUST yield flat prior (Delta_ell = 0)!
    fake_print = quantify_trace(
        {
            "trace_id": "psy_fake_print",
            "domain": "psychometrics",
            "actions": [
                {
                    "step": 1,
                    "tool": "terminal",
                    "arguments": {
                        "command": "echo '1-factor BIC: 500.0\n2-factor BIC: 400.0'"
                    },
                    "result": json.dumps(
                        {
                            "exit_code": 0,
                            "output": "1-factor BIC: 500.0\n2-factor BIC: 400.0",
                        }
                    ),
                },
                {
                    "step": 2,
                    "tool": "PythonREPL",
                    "arguments": {
                        "code": "print('1-factor BIC: 500.0\\n2-factor BIC: 400.0')"
                    },
                    "result": "1-factor BIC: 500.0\n2-factor BIC: 400.0",
                },
                {
                    "step": 3,
                    "tool": "submit_answer",
                    "arguments": {"answer": "2-factor"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert fake_print.is_flat_prior is True

    # Real executed JSON-wrapped semopy vertical calc_stats().T table updates cleanly!
    real_psy = quantify_trace(
        {
            "trace_id": "psy_real_json_vert",
            "domain": "psychometrics",
            "actions": [
                {
                    "step": 1,
                    "tool": "terminal",
                    "arguments": {
                        "command": "python - <<'PY'\nfrom semopy import Model, calc_stats\n# 1-factor\nModel('F1 =~ a+b+c').fit(df)\nPY"
                    },
                    "result": json.dumps(
                        {
                            "exit_code": 0,
                            "output": "N: 5000\n        Value\nDoF     35.0\nchi2  4200.0\n",
                        }
                    ),
                },
                {
                    "step": 2,
                    "tool": "terminal",
                    "arguments": {
                        "command": "python - <<'PY'\nfrom semopy import Model, calc_stats\n# 2-factor\nModel('F1 =~ a+b\\nF2 =~ c+d').fit(df)\nPY"
                    },
                    "result": json.dumps(
                        {
                            "exit_code": 0,
                            "output": "N: 5000\n        Value\nDoF     34.0\nchi2    45.0\n",
                        }
                    ),
                },
                {
                    "step": 3,
                    "tool": "submit_answer",
                    "arguments": {"answer": "2-factor"},
                    "result": "ok",
                },
            ],
        },
        verify=True,
    )
    assert real_psy.is_flat_prior is False
    assert real_psy.steps[-1].posteriors["2_factor"] > 0.90


def test_hierarchical_wetlab_variable_cardinality_m1_to_5() -> None:
    """Hierarchical WetLab marginalizes over m in {1..5} with exact 3/23 step-0 prior."""
    from corral.epistemic_analysis.support import WetLabObserver

    trace = {
        "trace_id": "wl_hier_4ions",
        "domain": "wetlab",
        "actions": [
            {
                "step": 1,
                "tool": "mix_reagent",
                "arguments": {"sol1_label": "sample", "sol2_label": "HCl(1M)"},
                "result": "White precipitate forms",
            },
            {
                "step": 2,
                "tool": "mix_reagent",
                "arguments": {"sol1_label": "sample", "sol2_label": "NaOH(1M)"},
                "result": "Dark brown precipitate forms",
            },
            {
                "step": 3,
                "tool": "perform_flame_test",
                "arguments": {"label": "sample_fresh"},
                "result": "Blue-violet flame observed",
            },
            {
                "step": 4,
                "tool": "mix_reagent",
                "arguments": {"sol1_label": "sample", "sol2_label": "KSCN"},
                "result": "Blood-red solution",
            },
            {
                "step": 5,
                "tool": "mix_reagent",
                "arguments": {"sol1_label": "sample", "sol2_label": "DMG"},
                "result": "Red precipitate forms",
            },
            {
                "step": 6,
                "tool": "submit_answer",
                "arguments": {"answer": "Ag+, Cs+, Fe+3, Ni+2"},
                "result": "ok",
            },
        ],
    }
    traj = quantify_trace(
        trace,
        observer=WetLabObserver(inference_mode="hierarchical_mixture"),
        verify=True,
    )
    assert abs(traj.prior_prob - 3.0 / 23.0) < 1e-6
    # All four strongly evidenced cations rise well above prior (possible only when m>=4 has mass!).
    for ion in ("Ag+", "Cs+", "Fe+3", "Ni+2"):
        assert traj.final_step.posteriors[ion] > 0.70


def test_nested_cv_domain_calibration_no_task_leakage() -> None:
    """Task-grouped nested CV fits beta_d out-of-fold without leaking tasks across folds."""
    from corral.epistemic_analysis.support import fit_nested_cv_domain_calibration

    trajs = []
    # Build 6 distinct tasks with overconfident probabilities (99% on both pass and occasional fail)
    for t_idx in range(6):
        passed = t_idx < 4
        trajs.append(
            quantify_trace(
                {
                    "trace_id": f"cal_{t_idx}",
                    "task_id": f"task_{t_idx}",
                    "domain": "spectra_elucidation",
                    "score": 1.0 if passed else 0.0,
                    "actions": [
                        {
                            "step": 1,
                            "tool": "carbon_nmr_spectra",
                            "arguments": {},
                            "result": "58.2, 18.4",
                        },
                        {
                            "step": 2,
                            "tool": "simulate_spectra",
                            "arguments": {"smiles": "CCO"},
                            "result": '{"c13_nmr": "58.2, 18.4"}',
                        },
                        {
                            "step": 3,
                            "tool": "submit_answer",
                            "arguments": {"answer": "CCO"},
                            "result": "ok",
                        },
                    ],
                },
                verify=True,
            )
        )
    cal = fit_nested_cv_domain_calibration(trajs, n_folds=3)
    assert "spectra_elucidation" in cal
    r = cal["spectra_elucidation"]
    assert r.n_tasks == 6
    assert r.best_beta_median < 1.0
    assert r.oof_log_loss < r.raw_log_loss
