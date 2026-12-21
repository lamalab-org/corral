"""Declarative domain auto-detection and observer registry (all 10 Corral environments)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .afm import AfmObserver
from .bic import BicObserver
from .corral_md import CorralMdObserver
from .generic import GenericDomainObserver
from .inference_opt import InferenceOptObserver
from .resistor import ResistorObserver
from .retrosynthesis import RetrosynthesisObserver
from .samplemath import SampleMathObserver
from .spectra import SpectraObserver
from .wetlab import WetLabObserver

if TYPE_CHECKING:
    from collections.abc import Sequence

    from corral.epistemic_analysis.support.model import ToolObservation

SUPPORTED_DOMAINS: tuple[str, ...] = (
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
    "generic",
)

_HINT_SUBSTRING_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("wetlab", ("wetlab", "qualysis", "cation")),
    ("spectra_elucidation", ("spectra", "nmr")),
    ("stargazer", ("stargazer", "planet", "exoplanet")),
    ("psychometrics", ("psychometr", "bifactor", "psy_")),
    ("resistor_network", ("resistor", "circuit")),
    ("retrosynthesis", ("retro",)),
    ("inference_opt", ("inference_opt", "inference-opt", "policy_opt")),
    ("corral_md", ("corral_md", "corral-md", "molecular_dynamics")),
    ("afm", ("afm", "nanosurf")),
    ("samplemath", ("samplemath",)),
)

_TOOL_SIGNATURE_RULES: tuple[tuple[str, frozenset[str]], ...] = (
    (
        "wetlab",
        frozenset(
            {
                "possible_cations",
                "perform_flame_test",
                "checkout_color",
                "filter_solution",
                "get_available_reagents",
            }
        ),
    ),
    (
        "spectra_elucidation",
        frozenset(
            {
                "carbon_nmr_spectra",
                "proton_nmr_spectra",
                "simulate_spectra",
                "mass_spectrometry_spectra",
                "validate_smiles",
            }
        ),
    ),
    (
        "resistor_network",
        frozenset(
            {
                "validate_circuit_topology",
                "simulate_circuit_resistance",
                "measure_resistance",
            }
        ),
    ),
    (
        "retrosynthesis",
        frozenset(
            {
                "apply_template",
                "verify_step",
                "verify_route",
                "search_template_catalog_by_criteria",
                "check_smiles_reaction_template_matching",
                "is_buyable",
            }
        ),
    ),
    (
        "inference_opt",
        frozenset(
            {
                "evaluate_candidate",
                "submit_policy",
                "dry_run_policy",
                "get_baseline",
                "reveal_examples",
                "query_student",
                "inspect_failures",
            }
        ),
    ),
    (
        "afm",
        frozenset(
            {
                "image_analyzer",
                "scan_grain_area",
                "visualize_grain_boxes",
                "image_optimizer",
                "document_retrieval",
            }
        ),
    ),
    (
        "corral_md",
        frozenset(
            {
                "run_lammps",
                "run_verified_md",
                "convert_structure_to_lammps_data",
                "get_potential_metadata",
                "get_structure_from_mp_text",
                "get_nth_run_log",
            }
        ),
    ),
    (
        "samplemath",
        frozenset({"calculator", "percentage_calculator", "unit_converter"}),
    ),
    ("psychometrics", frozenset({"validate_model_syntax"})),
)


def _domain_from_hint(hint: str) -> str | None:
    h = hint.lower()
    for domain, needles in _HINT_SUBSTRING_RULES:
        if any(tok in h for tok in needles):
            return domain
    if re.search(r"(?:^|[_/-])md(?:$|[_/-])", h):
        return "corral_md"
    return None


def detect_domain(
    actions: Sequence[ToolObservation],
    *,
    hint: str | None = None,
) -> str:
    """Detect the Corral benchmark domain from explicit metadata hint or tool names."""
    if hint:
        matched_hint = _domain_from_hint(hint)
        if matched_hint is not None:
            return matched_hint

    tools = {a.tool.lower() for a in actions}
    for domain, tool_set in _TOOL_SIGNATURE_RULES:
        if tools & tool_set:
            return domain

    joined = " ".join(a.tool + " " + a.result[:200] for a in actions).lower()
    if "validate_fit" in tools or ("planet" in joined and "bic" in joined):
        return "stargazer"
    if "bifactor" in joined or ("factor" in joined and "bic" in joined):
        return "psychometrics"
    return "generic"


def get_domain_observer(
    domain: str,
    *,
    falsification_weight: float | None = None,
) -> Any:
    """Instantiate the appropriate ``DomainObserver`` for any Corral environment."""
    key = domain.lower().strip().replace("-", "_")
    if key == "wetlab":
        return (
            WetLabObserver(falsification_weight=falsification_weight)
            if falsification_weight is not None
            else WetLabObserver()
        )
    factories = {
        "spectra": SpectraObserver,
        "spectra_elucidation": SpectraObserver,
        "stargazer": lambda: BicObserver(sub_domain="stargazer"),
        "psychometrics": lambda: BicObserver(sub_domain="psychometrics"),
        "resistor": ResistorObserver,
        "resistor_network": ResistorObserver,
        "retrosynthesis": RetrosynthesisObserver,
        "corral_md": CorralMdObserver,
        "md": CorralMdObserver,
        "afm": AfmObserver,
        "inference_opt": InferenceOptObserver,
        "samplemath": SampleMathObserver,
    }
    factory = factories.get(key)
    return (
        factory()
        if factory is not None
        else GenericDomainObserver(domain_name=key or "generic")
    )
