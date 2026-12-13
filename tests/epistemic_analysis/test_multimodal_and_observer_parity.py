"""Unit tests for multi-modal spectroscopy (NMR+IR+HRMS+HSQC), resistor prompt scoring, and scaffold parity."""

from __future__ import annotations

import pytest

from corral.epistemic_analysis.bookkeeping import classify_tool_action
from corral.epistemic_analysis.support import (
    compare_hsqc_to_simulated_1d,
    compare_ir_spectra,
    compare_ms_spectrum,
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


def test_spectra_observer_scores_hrms_ir_and_hsqc_end_to_end() -> None:
    # Wrong-formula submission after HRMS acquisition (even WITHOUT simulate_spectra!) must be falsified.
    trace_ms_fail = {
        "environment": "spectra_elucidation",
        "actions": [
            {
                "tool": "mass_spectrometry_spectra",
                "arguments": {},
                "result": "m/z 211.0764 (intensity 100), 212.0796 (intensity 12.46), 213.0737 (intensity 32.91)",
            },
            {
                "tool": "submit_answer",
                "arguments": {"answer": "CCCCCC"},
                "result": "ok",
            },
        ],
    }
    traj_fail = quantify_trace(trace_ms_fail, verify=True)
    assert traj_fail.ig_final_bits > 0.1
    assert traj_fail.p_submitted_final is not None
    assert traj_fail.p_submitted_final < 0.05

    # Full multi-modal trace (IR + HRMS + HSQC without 1D NMR) still scores via HSQC fallback + IR!
    trace_multimodal = {
        "environment": "spectra_elucidation",
        "actions": [
            {
                "tool": "mass_spectrometry_spectra",
                "arguments": {},
                "result": "m/z 211.0764 (intensity 100), 212.0796 (intensity 12.46), 213.0737 (intensity 32.91)",
            },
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
                "arguments": {"smiles": "CC(Cl)c1ccccc1C(=O)N(C)C"},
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
                "arguments": {"answer": "CC(Cl)c1ccccc1C(=O)N(C)C"},
                "result": "ok",
            },
        ],
    }
    traj_ok = quantify_trace(trace_multimodal, verify=True)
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
