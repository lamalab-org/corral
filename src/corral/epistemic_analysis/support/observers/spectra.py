"""Neutral observer for NMR / MS / IR molecular structure elucidation (open space)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from corral.epistemic_analysis.bookkeeping import classify_tool_action
from corral.epistemic_analysis.support.math_core import (
    canonical_smiles,
    compare_nmr_spectra,
    nmr_peak_mae,
    parse_c13_peaks,
    parse_h1_multiplets,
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


class SpectraObserver:
    """Neutral observer for NMR / MS / IR molecular structure elucidation.

    Defaults to ``scoring="dp4_student_t"`` (DP4-style additive Student-t
    per-peak likelihood with optimal 1D DP matching, unmatched-peak penalties,
    1H integration + canonical multiplicity checks, and DOF-scaled exact-match
    evidence). Set ``scoring="primer_mae"`` for exact reproduction of primer Eq. (13).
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
                short = canon if len(canon) <= 24 else canon[:21] + "..."
                candidates.append(Candidate(id=cid, label=canon, short=short))
            return smiles_to_id[key]

        for obs in actions:
            if obs.tool == "simulate_spectra":
                smi = str(
                    obs.arguments.get("smiles")
                    or obs.arguments.get("molecule")
                    or obs.arguments.get("candidate")
                    or ""
                )
                if smi:
                    _register(smi)
        if submitted_answer:
            _register(submitted_answer)

        state: dict[str, Any] = {
            "smiles_to_id": smiles_to_id,
            "exp_c13": [],
            "exp_h1": [],
            "exp_h1_multiplets": [],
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

    def _score_simulation(
        self, action: ToolObservation, state: Mapping[str, Any]
    ) -> EvidenceUpdate:
        smi_key = smiles_equivalence_key(
            str(
                action.arguments.get("smiles")
                or action.arguments.get("molecule")
                or action.arguments.get("candidate")
                or ""
            )
        )
        cid = state["smiles_to_id"].get(smi_key)
        if not cid:
            return EvidenceUpdate(
                "empirical", {}, "Simulated unnamed molecule", scale="exact_formula"
            )
        sim = _parse_sim_spectra_dict(action.result)
        sim_c13 = parse_c13_peaks(sim.get("c13_nmr", ""))
        sim_h1_mults = parse_h1_multiplets(sim.get("h_nmr", ""))
        if self.scoring == "primer_mae":
            mae_c = nmr_peak_mae(state["exp_c13"], sim_c13)
            mae_h = nmr_peak_mae(state["exp_h1"], [m.shift for m in sim_h1_mults])
            delta = spectra_log_bf(mae_c, mae_h)
            return EvidenceUpdate(
                "empirical",
                {cid: delta} if delta != 0.0 else {},
                f"Simulated {cid}: 13C MAE={mae_c}, 1H MAE={mae_h} -> Delta_ell={delta:+.2f} [primer_mae]",
                scale="exact_formula",
                step_label=f"Sim {cid}",
                metadata={"mae_c13": mae_c, "mae_h1": mae_h, "scoring": "primer_mae"},
            )

        comp = compare_nmr_spectra(
            state["exp_c13"],
            sim_c13,
            state["exp_h1_multiplets"],
            sim_h1_mults,
            scale_exact_by_dof=self.scale_exact_by_dof,
        )
        delta = comp.log_bf
        return EvidenceUpdate(
            "empirical",
            {cid: delta} if delta != 0.0 else {},
            (
                f"Simulated {cid}: 13C max={comp.max_c13} (MAE={comp.mae_c13}, unm={comp.unmatched_c13}), "
                f"1H max={comp.max_h1} (int_L1={comp.h1_integration_l1}, mult_err={comp.h1_multiplicity_mismatches}) "
                f"-> Delta_ell={delta:+.2f} [DP4 Student-t]"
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
        if tool in {"mass_spectrometry_spectra", "ir_spectra", "hsqc_nmr_spectra"}:
            return EvidenceUpdate(
                "empirical",
                {},
                f"Recorded experimental {tool}",
                scale="exact_formula",
                step_label=tool.replace("_spectra", ""),
            )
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
