"""Backwards-compatible re-export facade for Corral's modular domain observers.

All observer implementations live in cohesive per-domain modules under
``corral.epistemic_analysis.support.observers`` and share the pure-stdlib
mathematical core in ``corral.epistemic_analysis.support.math_core``.
"""

from __future__ import annotations

from .math_core import (
    H1Multiplet,
    NmrComparison,
    bic_log_bf,
    canonical_smiles,
    compare_nmr_spectra,
    dp4_nmr_log_bf,
    gaussian_rel_log_bf,
    nmr_peak_mae,
    parse_c13_peaks,
    parse_h1_multiplets,
    parse_h1_peaks,
    smiles_equivalence_key,
    smiles_wl_key,
    spectra_log_bf,
)
from .observers import (
    DEFAULT_WETLAB_CATIONS,
    SUPPORTED_DOMAINS,
    BicObserver,
    GenericDomainObserver,
    ResistorObserver,
    SpectraObserver,
    WetLabObserver,
    detect_domain,
    get_domain_observer,
    solve_equivalent_resistance,
)
from .observers._common import is_negative_observation

# Backwards-compatible private aliases kept for existing callers/tests.
_smiles_wl_key = smiles_wl_key
_canonical_smiles = canonical_smiles
_smiles_equivalence_key = smiles_equivalence_key
_is_negative_observation = is_negative_observation

__all__ = [
    "DEFAULT_WETLAB_CATIONS",
    "SUPPORTED_DOMAINS",
    "BicObserver",
    "GenericDomainObserver",
    "H1Multiplet",
    "NmrComparison",
    "ResistorObserver",
    "SpectraObserver",
    "WetLabObserver",
    "bic_log_bf",
    "compare_nmr_spectra",
    "detect_domain",
    "dp4_nmr_log_bf",
    "gaussian_rel_log_bf",
    "get_domain_observer",
    "nmr_peak_mae",
    "parse_c13_peaks",
    "parse_h1_multiplets",
    "parse_h1_peaks",
    "solve_equivalent_resistance",
    "spectra_log_bf",
]
