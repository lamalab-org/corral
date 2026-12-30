"""Neutral observer for multi-modal NMR / IR / HRMS / HSQC structure elucidation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from corral.epistemic_analysis.bookkeeping import classify_tool_action
from corral.epistemic_analysis.support.math_core import (
    H1Multiplet,
    canonical_smiles,
    compare_hsqc_to_simulated_1d,
    compare_ir_spectra,
    compare_ms_spectrum,
    compare_nmr_spectra,
    nmr_peak_mae,
    parse_c13_peaks,
    parse_h1_multiplets,
    parse_hsqc_peaks,
    parse_ir_peaks,
    parse_ms_spectrum,
    smiles_equivalence_key,
    spectra_log_bf,
)
from corral.epistemic_analysis.support.model import (
    Candidate,
    EvidenceMode,
    EvidenceScale,
    EvidenceUpdate,
    ToolObservation,
)

from ._common import is_answer_key_shortcut, try_parse_mapping

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def _parse_sim_spectra_dict(result: str) -> dict[str, str]:
    if not result:
        return {}
    parsed = try_parse_mapping(result)
    if parsed is not None:
        return parsed
    return {"c13_nmr": result, "h_nmr": result}


def _extract_candidate_smiles(args: Mapping[str, Any]) -> str:
    return str(
        args.get("smiles") or args.get("molecule") or args.get("candidate") or ""
    )


class SpectraObserver:
    """Neutral observer for multi-modal NMR, IR, HRMS, and 2D HSQC elucidation.

    Scores all five spectroscopic modalities without ground-truth leakage:
    - **13C & 1H NMR:** DP4-style additive Student-t likelihood with optimal 1D
      DP matching, unmatched-peak penalties, 1H integration + multiplicity
      checks, and DOF-scaled exact-match evidence (or ``scoring="primer_mae"``).
    - **IR spectroscopy:** Diagnostic (>=1500 cm^-1) and fingerprint (<1500 cm^-1)
      Student-t wavenumber alignment between ``ir_spectra`` and simulated IR.
    - **HRMS (mass spectrometry):** Exact IUPAC monoisotopic mass across
      standard ionization adducts plus M+2 heavy-isotope (Cl/Br/S/O) envelope
      checks against candidate SMILES. Strictly falsificatory against the
      ``Untested isomers`` escape hatch (``match_reward=0.0``: matching formula
      yields ``Delta_ell = 0`` since all constitutional isomers share the same
      formula; wrong mass or halogen count yields ``Delta_ell < 0``).
    - **2D HSQC NMR:** Direct C-H proton-count topology check plus simulated 1D
      cross-peak support (and fallback projected 13C/1H shifts if 1D NMR was
      not acquired).
    - **No temporal look-ahead:** Candidates only become live when first tested
      via ``simulate_spectra``; HRMS and HSQC acquisitions only score already-live
      candidates and are applied to later candidates upon their first simulation.
    """

    name = "spectra_elucidation"
    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "exact_formula"
    open_space = True

    _LOOKUP_TOOLS = frozenset(
        {
            "return_possible_fragments",
            "obtain_isomers_from_molecular_formula",
            "search_by_smiles",
            "get_formula_from_smiles",
            "retrieve_carbon_shifts",
            "retrieve_protons_shifts",
            "retrieve_aromatic_protons_shifts",
            "retrieve_dbe_formula",
            "retrieve_isotope_distribution",
        }
    )

    def __init__(
        self,
        *,
        scoring: Literal["dp4_student_t", "primer_mae"] = "dp4_student_t",
        scale_exact_by_dof: bool = True,
    ) -> None:
        self.scoring = scoring
        self.scale_exact_by_dof = bool(scale_exact_by_dof)

    def build_candidates(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
    ) -> tuple[list[Candidate], dict[str, Any]]:
        smiles_to_id: dict[str, str] = {}
        id_to_smiles: dict[str, str] = {}
        candidates: list[Candidate] = [
            Candidate(
                id="untested_isomers",
                label="Untested isomers (escape hatch)",
                short="Untested isomers",
                is_untested_bucket=True,
            )
        ]

        def _register(raw_smiles: str) -> str:
            canon = canonical_smiles(raw_smiles)
            key = smiles_equivalence_key(raw_smiles)
            if not key:
                return ""
            if key not in smiles_to_id:
                idx = len(smiles_to_id) + 1
                cid = f"mol_{idx}"
                smiles_to_id[key] = cid
                id_to_smiles[cid] = canon or raw_smiles.strip()
                short = canon if len(canon) <= 24 else canon[:21] + "..."
                candidates.append(Candidate(id=cid, label=canon, short=short))
            return smiles_to_id[key]

        for obs in actions:
            if obs.tool == "simulate_spectra":
                smi = _extract_candidate_smiles(obs.arguments)
                if smi:
                    _register(smi)
        if submitted_answer:
            _register(submitted_answer)

        state: dict[str, Any] = {
            "smiles_to_id": smiles_to_id,
            "id_to_smiles": id_to_smiles,
            "live_cids": set(),
            "exp_c13": [],
            "exp_h1": [],
            "exp_h1_multiplets": [],
            "exp_ir": (),
            "exp_ms": None,
            "exp_hsqc": (),
            "ms_scored_cids": set(),
            "hsqc_topo_scored_cids": set(),
        }
        return candidates, state

    def initial_mixture_size(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
        state: Mapping[str, Any],
    ) -> int | None:
        del actions, submitted_answer, state
        return None

    def _score_ms_acquisition(
        self, action: ToolObservation, state: dict[str, Any]
    ) -> EvidenceUpdate:
        exp_ms = parse_ms_spectrum(action.result)
        state["exp_ms"] = exp_ms
        if exp_ms is None:
            return EvidenceUpdate(
                "empirical",
                {},
                "Recorded experimental mass_spectrometry_spectra (unparseable m/z)",
                scale="exact_formula",
                step_label="HRMS",
            )
        deltas: dict[str, float] = {}
        live_cids: set[str] = state["live_cids"]
        for cid in sorted(live_cids):
            if cid in state["ms_scored_cids"]:
                continue
            smi = state["id_to_smiles"].get(cid, "")
            if not smi:
                continue
            comp = compare_ms_spectrum(exp_ms, smi, match_reward=0.0)
            state["ms_scored_cids"].add(cid)
            if abs(comp.log_bf) > 1e-9:
                deltas[cid] = comp.log_bf
        m2_str = f", M+2={exp_ms.m2_ratio:.3f}" if exp_ms.m2_ratio is not None else ""
        return EvidenceUpdate(
            "empirical",
            deltas,
            f"HRMS base m/z={exp_ms.base_mz:.4f}{m2_str} audited across {len(live_cids)} live candidates",
            scale="exact_formula",
            step_label="HRMS",
            metadata={"ms_base_mz": exp_ms.base_mz, "ms_m2_ratio": exp_ms.m2_ratio},
        )

    def _score_hsqc_acquisition(
        self, action: ToolObservation, state: dict[str, Any]
    ) -> EvidenceUpdate:
        peaks = parse_hsqc_peaks(action.result)
        state["exp_hsqc"] = peaks
        deltas: dict[str, float] = {}
        live_cids: set[str] = state["live_cids"]
        for cid in sorted(live_cids):
            if cid in state["hsqc_topo_scored_cids"] or not peaks:
                continue
            smi = state["id_to_smiles"].get(cid, "")
            if not smi:
                continue
            comp = compare_hsqc_to_simulated_1d(peaks, (), (), candidate_smiles=smi)
            state["hsqc_topo_scored_cids"].add(cid)
            if comp.log_bf < 0.0:
                deltas[cid] = comp.log_bf
        return EvidenceUpdate(
            "empirical",
            deltas,
            f"Recorded 2D HSQC ({len(peaks)} C-H cross-peaks; topology checked on {len(live_cids)} live candidates)",
            scale="exact_formula",
            step_label="HSQC",
            metadata={"n_hsqc_peaks": len(peaks)},
        )

    def _score_aux_modalities_in_sim(
        self,
        cid: str,
        sim: Mapping[str, str],
        sim_c13: Sequence[float],
        sim_h1_mults: Sequence[H1Multiplet],
        state: dict[str, Any],
    ) -> tuple[float, list[str], dict[str, Any]]:
        """Score IR, 2D HSQC cross-peak support, and any unscored HRMS on simulation."""
        extra_delta = 0.0
        notes: list[str] = []
        meta: dict[str, Any] = {}
        smi = state["id_to_smiles"].get(cid, "")

        sim_ir = parse_ir_peaks(sim.get("ir", ""))
        if state["exp_ir"] and sim_ir:
            ir_comp = compare_ir_spectra(state["exp_ir"], sim_ir)
            extra_delta += ir_comp.log_bf
            notes.append(f"IR={ir_comp.log_bf:+.2f}")
            meta["ir_log_bf"] = ir_comp.log_bf
            meta["ir_diag_mae_cm1"] = ir_comp.diag_mae_cm1
            meta["ir_diag_unmatched"] = ir_comp.diag_unmatched

        if state["exp_hsqc"]:
            # Avoid double-penalizing C-H count if topology already ran on this cid.
            smi_arg = None if cid in state["hsqc_topo_scored_cids"] else smi
            hsqc_comp = compare_hsqc_to_simulated_1d(
                state["exp_hsqc"], sim_c13, sim_h1_mults, candidate_smiles=smi_arg
            )
            if smi_arg:
                state["hsqc_topo_scored_cids"].add(cid)
            extra_delta += hsqc_comp.log_bf
            if abs(hsqc_comp.log_bf) > 1e-9:
                notes.append(f"HSQC={hsqc_comp.log_bf:+.2f}")
            meta["hsqc_log_bf"] = hsqc_comp.log_bf
            meta["hsqc_mean_c_err_ppm"] = hsqc_comp.mean_c_err_ppm

        if state["exp_ms"] is not None and cid not in state["ms_scored_cids"] and smi:
            ms_comp = compare_ms_spectrum(state["exp_ms"], smi, match_reward=0.0)
            state["ms_scored_cids"].add(cid)
            extra_delta += ms_comp.log_bf
            if abs(ms_comp.log_bf) > 1e-9:
                notes.append(f"MS={ms_comp.log_bf:+.2f}")
            meta["ms_log_bf"] = ms_comp.log_bf
            meta["ms_error_da"] = ms_comp.mass_error_da

        return extra_delta, notes, meta

    def _score_simulation(
        self, action: ToolObservation, state: dict[str, Any]
    ) -> EvidenceUpdate:
        smi_key = smiles_equivalence_key(_extract_candidate_smiles(action.arguments))
        cid = state["smiles_to_id"].get(smi_key)
        if not cid:
            return EvidenceUpdate(
                "empirical", {}, "Simulated unnamed molecule", scale="exact_formula"
            )
        state["live_cids"].add(cid)
        sim = _parse_sim_spectra_dict(action.result)
        sim_c13 = parse_c13_peaks(sim.get("c13_nmr", ""))
        sim_h1_mults = parse_h1_multiplets(sim.get("h_nmr", ""))
        exp_c13 = state["exp_c13"]
        exp_h1 = state["exp_h1"]
        exp_h1_mults = state["exp_h1_multiplets"]

        aux_delta, aux_notes, aux_meta = self._score_aux_modalities_in_sim(
            cid, sim, sim_c13, sim_h1_mults, state
        )

        if self.scoring == "primer_mae":
            mae_c = nmr_peak_mae(exp_c13, sim_c13)
            mae_h = nmr_peak_mae(exp_h1, [m.shift for m in sim_h1_mults])
            nmr_delta = spectra_log_bf(mae_c, mae_h)
            total_delta = nmr_delta + aux_delta
            aux_txt = f", {', '.join(aux_notes)}" if aux_notes else ""
            return EvidenceUpdate(
                "empirical",
                {cid: total_delta} if abs(total_delta) > 1e-9 else {},
                f"Simulated {cid}: 13C MAE={mae_c}, 1H MAE={mae_h}{aux_txt} -> Delta_ell={total_delta:+.2f} [primer_mae]",
                scale="exact_formula",
                step_label=f"Sim {cid}",
                metadata={
                    "mae_c13": mae_c,
                    "mae_h1": mae_h,
                    "scoring": "primer_mae",
                    **aux_meta,
                },
            )

        comp = compare_nmr_spectra(
            exp_c13,
            sim_c13,
            exp_h1_mults,
            sim_h1_mults,
            scale_exact_by_dof=self.scale_exact_by_dof,
        )
        total_delta = comp.log_bf + aux_delta
        aux_txt = f", {', '.join(aux_notes)}" if aux_notes else ""
        return EvidenceUpdate(
            "empirical",
            {cid: total_delta} if abs(total_delta) > 1e-9 else {},
            (
                f"Simulated {cid}: 13C max={comp.max_c13} (MAE={comp.mae_c13}, unm={comp.unmatched_c13}), "
                f"1H max={comp.max_h1} (int_L1={comp.h1_integration_l1}, mult_err={comp.h1_multiplicity_mismatches})"
                f"{aux_txt} -> Delta_ell={total_delta:+.2f} [DP4+multi-modal]"
            ),
            scale="exact_formula",
            step_label=f"Sim {cid}",
            metadata={
                "scoring": "dp4_student_t",
                "mae_c13": comp.mae_c13,
                "max_c13": comp.max_c13,
                "unmatched_c13": comp.unmatched_c13,
                "mae_h1": comp.mae_h1,
                "max_h1": comp.max_h1,
                "unmatched_h1": comp.unmatched_h1,
                "h1_integration_l1": comp.h1_integration_l1,
                "h1_multiplicity_mismatches": comp.h1_multiplicity_mismatches,
                "dp4_penalty_nats": comp.dp4_penalty_nats,
                **aux_meta,
            },
        )

    def score_action(
        self,
        action: ToolObservation,
        candidates: Sequence[Candidate],
        state: dict[str, Any],
    ) -> EvidenceUpdate:
        del candidates
        tool = action.tool
        if tool == "submit_answer":
            return EvidenceUpdate(
                "submission", {}, "Final structure commitment", step_label="Submit"
            )
        if action.is_error or is_answer_key_shortcut(action):
            return EvidenceUpdate("error", {}, "Tool error or shortcut (Delta_ell = 0)")
        if tool == "validate_smiles":
            return EvidenceUpdate(
                "structural_check",
                {},
                "SMILES syntax/valence check only (Delta_ell = 0)",
                step_label="validate_smiles",
            )
        if tool in self._LOOKUP_TOOLS:
            return EvidenceUpdate(
                "lookup", {}, f"Reference lookup {tool} (Delta_ell = 0)"
            )
        if tool == "carbon_nmr_spectra":
            state["exp_c13"] = parse_c13_peaks(action.result)
            return EvidenceUpdate(
                "empirical",
                {},
                f"Recorded experimental 13C NMR ({len(state['exp_c13'])} peaks)",
                scale="exact_formula",
                step_label="13C NMR",
            )
        if tool == "proton_nmr_spectra":
            mults = parse_h1_multiplets(action.result)
            state["exp_h1_multiplets"] = mults
            state["exp_h1"] = [m.shift for m in mults]
            return EvidenceUpdate(
                "empirical",
                {},
                f"Recorded experimental 1H NMR ({len(mults)} multiplets)",
                scale="exact_formula",
                step_label="1H NMR",
            )
        if tool == "ir_spectra":
            state["exp_ir"] = parse_ir_peaks(action.result)
            return EvidenceUpdate(
                "empirical",
                {},
                f"Recorded experimental IR ({len(state['exp_ir'])} peaks)",
                scale="exact_formula",
                step_label="IR",
            )
        if tool == "mass_spectrometry_spectra":
            return self._score_ms_acquisition(action, state)
        if tool == "hsqc_nmr_spectra":
            return self._score_hsqc_acquisition(action, state)
        if tool == "simulate_spectra":
            return self._score_simulation(action, state)
        cls = classify_tool_action(
            tool, action.arguments, action.result, is_error=action.is_error
        )
        return EvidenceUpdate(cls.test_kind, {}, cls.reason)

    def resolve_answer(
        self,
        answer: str | None,
        candidates: Sequence[Candidate],
        state: Mapping[str, Any],
    ) -> tuple[
        tuple[str, ...], Literal["exact_candidate", "untested_bucket", "unresolved"]
    ]:
        if not answer or not answer.strip():
            return (), "unresolved"
        key = smiles_equivalence_key(answer)
        cid = state.get("smiles_to_id", {}).get(key)
        if cid:
            return (cid,), "exact_candidate"
        for c in candidates:
            if c.is_untested_bucket:
                return (c.id,), "untested_bucket"
        return (), "unresolved"
