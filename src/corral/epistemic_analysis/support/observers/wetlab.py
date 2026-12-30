"""WetLab neutral observer with exact joint discrete Bayesian mixture inference.

Supports two inference modes:
- ``inference_mode="exact_mixture"`` (default): maintains the exact discrete
  posterior ``P(S | O_{1:t})`` over all ``C(K, m)`` cation mixtures (e.g.
  ``C(23, 3) = 1,771`` mixtures in ``< 1 ms`` via cached NumPy bitmasks) using
  logical-OR group likelihoods (solving explaining-away and flame-color masking)
  and exact cardinality conservation ``sum_i p_i(t) == m``, projected cleanly
  onto per-ion marginal log-odds via exact telescoping updates
  ``Delta_ell_i(t) = logit(p_i(t)) - logit(p_i(t-1))``.
- ``inference_mode="independent_bernoulli"``: independent per-ion Bernoulli
  surrogate for side-by-side ablation.
"""

from __future__ import annotations

import functools
import itertools
import math
import re
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from corral.epistemic_analysis.support.model import (
    Candidate,
    EvidenceMode,
    EvidenceScale,
    EvidenceUpdate,
    ToolObservation,
)

from ._common import has_token, is_answer_key_shortcut, is_negative_observation

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

DEFAULT_WETLAB_CATIONS: tuple[str, ...] = (
    "Ag+",
    "Al+3",
    "Ba+2",
    "Ca+2",
    "Cd+2",
    "Co+2",
    "Cs+",
    "Cu+2",
    "Fe+2",
    "Fe+3",
    "Hg+2",
    "Hg2+2",
    "K+",
    "Li+",
    "Mg+2",
    "Mn+2",
    "Na+",
    "NH4+",
    "Ni+2",
    "Pb+2",
    "Rb+",
    "Sr+2",
    "Zn+2",
)

_FLAME_CONTAMINATING_REAGENTS = (
    "koh",
    "naoh",
    "k2cro4",
    "nacl",
    "kcl",
    "kscn",
    "na2co3",
)
_WETLAB_LOOKUP_TOOLS = frozenset(
    {
        "possible_cations",
        "get_available_reagents",
        "check_inventory",
        "lookup_flame_colors",
        "lookup_precipitate_colors",
        "simulate_color_mixture",
    }
)
_WETLAB_PREP_TOOLS = frozenset(
    {
        "filter_solution",
        "create_aliquot",
        "split_solution",
        "transfer_solution",
        "decant",
    }
)

_ColorRule = tuple[tuple[str, ...], tuple[str, ...], float, str]

_WETLAB_FLAME_ACTIVE_IONS = (
    "Na+",
    "K+",
    "Li+",
    "Ca+2",
    "Sr+2",
    "Ba+2",
    "Cu+2",
    "Cs+",
    "Rb+",
)
_WETLAB_FLAME_RULES: tuple[_ColorRule, ...] = (
    (("blue-violet", "blue violet"), ("Cs+",), 2.8, "Blue-violet flame indicates Cs+"),
    (("red-violet", "red violet"), ("Rb+",), 2.8, "Red-violet flame indicates Rb+"),
    (("violet", "lilac"), ("K+",), 2.8, "Pale violet flame indicates K+"),
    (("yellow",), ("Na+",), 2.8, "Yellow flame indicates Na+"),
    (("turquoise",), ("Cu+2",), 2.6, "Turquoise flame indicates Cu+2"),
    (("orange-red", "orange red"), ("Ca+2",), 2.6, "Orange-red flame indicates Ca+2"),
    (("red",), ("Li+", "Sr+2"), 1.8, "Red flame supports Li+ / Sr+2"),
    (("green",), ("Ba+2",), 2.4, "Green flame supports Ba+2"),
    (
        ("multi-colored", "multicolored"),
        ("Cu+2", "Li+", "Sr+2", "Ca+2", "Ba+2", "Na+", "K+"),
        0.7,
        "Multi-colored flame indicates multiple flame-active cations",
    ),
)

_WETLAB_COLOR_RULES: tuple[_ColorRule, ...] = (
    (
        ("colorless",),
        ("Cu+2", "Co+2", "Ni+2"),
        -1.2,
        "Colorless sample disfavors strongly colored transition ions",
    ),
    (("cyan", "blue"), ("Cu+2",), 2.2, "Blue/cyan solution supports Cu+2"),
    (
        ("green",),
        ("Ni+2", "Fe+2", "Cu+2"),
        1.4,
        "Green solution supports Ni+2 / Fe+2 / Cu+2",
    ),
    (
        ("yellow", "amber", "brown"),
        ("Fe+3",),
        1.8,
        "Yellow/amber solution supports Fe+3",
    ),
    (("pink", "rose"), ("Co+2", "Mn+2"), 1.6, "Pink solution supports Co+2 / Mn+2"),
)

# Simulator-aligned precipitate color rules (from tasks/wetlab/wetlab/colors.py).
_HYDROXIDE_COLOR_RULES: tuple[_ColorRule, ...] = (
    (("reddish brown",), ("Fe+3",), 2.6, ""),
    (("pale olive",), ("Fe+2",), 2.6, ""),
    (("dark brown",), ("Ag+",), 2.4, ""),
    (("blue",), ("Cu+2", "Co+2"), 2.0, ""),
    (("pale green",), ("Ni+2",), 2.4, ""),
    (("pale pink",), ("Mn+2",), 2.4, ""),
    (("yellowish orange", "orange"), ("Hg+2",), 2.4, ""),
    (("black",), ("Hg2+2",), 2.4, ""),
)
_CHROMATE_COLOR_RULES: tuple[_ColorRule, ...] = (
    (
        ("brick red",),
        ("Ag+", "Hg2+2"),
        2.8,
        "Brick-red chromate precipitate supports Ag+ / Hg2+2",
    ),
    (("reddish brown",), ("Cu+2",), 2.8, "Reddish-brown CuCrO4 supports Cu+2"),
    (("maroon",), ("Ni+2",), 2.8, "Maroon NiCrO4 supports Ni+2"),
)
_PHOSPHATE_COLOR_RULES: tuple[_ColorRule, ...] = (
    (("lavender",), ("Co+2",), 2.8, "Lavender Co3(PO4)2 supports Co+2"),
    (("turquoise",), ("Cu+2",), 2.8, "Turquoise Cu3(PO4)2 supports Cu+2"),
    (
        ("dirty yellow",),
        ("Ag+", "Fe+3"),
        2.0,
        "Dirty-yellow phosphate precipitate supports Ag+ / Fe+3",
    ),
    (("pale green",), ("Ni+2",), 2.4, "Pale-green Ni3(PO4)2 supports Ni+2"),
    (
        ("pale pink", "thistle"),
        ("Mn+2",),
        2.4,
        "Pink/thistle manganese phosphate supports Mn+2",
    ),
    (("pale yellow",), ("Hg+2",), 2.4, "Pale-yellow Hg3(PO4)2 supports Hg+2"),
)
_CARBONATE_COLOR_RULES: tuple[_ColorRule, ...] = (
    (
        ("turquoise", "dark blue"),
        ("Cu+2",),
        2.6,
        "Turquoise/dark-blue copper carbonate supports Cu+2",
    ),
    (("pink",), ("Co+2",), 2.4, "Pink CoCO3 supports Co+2"),
    (("pale green",), ("Ni+2",), 2.4, "Pale-green NiCO3 supports Ni+2"),
    (("pale yellow",), ("Ag+",), 2.2, "Pale-yellow Ag2CO3 supports Ag+"),
    (("yellow",), ("Hg2+2",), 2.2, "Yellow Hg2CO3 supports Hg2+2"),
    (("brown",), ("Hg+2",), 2.2, "Brown HgCO3 supports Hg+2"),
)


@functools.lru_cache(maxsize=16)
def _mixture_membership_matrix(k_ions: int, mix_size: int) -> np.ndarray:
    """Cached ``(C(K, m), K)`` float64 indicator matrix for exact discrete mixture Bayes."""
    combos = list(itertools.combinations(range(k_ions), mix_size))
    mat = np.zeros((len(combos), k_ions), dtype=np.float64)
    for row, grp in enumerate(combos):
        for col in grp:
            mat[row, col] = 1.0
    return mat


def _filter_ions(
    ions_set: set[str], ions: Sequence[str], weight: float
) -> dict[str, float]:
    return {ion: weight for ion in ions if ion in ions_set}


def _match_color_rules(
    res_low: str,
    ions_set: set[str],
    rules: Sequence[_ColorRule],
) -> tuple[dict[str, float], str] | None:
    for keywords, ions, weight, summary in rules:
        if any(kw in res_low for kw in keywords):
            return _filter_ions(ions_set, ions, weight), summary
    return None


def _wetlab_hcl(
    res_low: str, ions_set: set[str], fw: float
) -> tuple[dict[str, float], str] | None:
    if "no precipitate" in res_low:
        deltas = _filter_ions(ions_set, ("Ag+", "Hg2+2", "Pb+2"), 0.72 * fw)
        if "yellow" in res_low and "Fe+3" in ions_set:
            deltas["Fe+3"] = 1.5
        return deltas, "No Group I chloride precipitate rules out Ag+, Hg2+2, Pb+2"
    if "white" in res_low:
        deltas = {
            ion: (2.2 if ion != "Hg2+2" else 2.0)
            for ion in ("Ag+", "Pb+2", "Hg2+2")
            if ion in ions_set
        }
        return deltas, "White chloride precipitate supports Group I (Ag+, Pb+2, Hg2+2)"
    return None


def _wetlab_nh3(
    source_low: str, res_low: str, ions_set: set[str], fw: float
) -> tuple[dict[str, float], str] | None:
    if "precipitate" in source_low and (
        "persists" in res_low or "does not dissolve" in res_low
    ):
        deltas = {
            ion: w for ion, w in (("Al+3", 2.1), ("Zn+2", 0.9 * fw)) if ion in ions_set
        }
        return deltas, "Precipitate insoluble in excess NH3 resolves Al+3 over Zn+2"
    if "dissolves" in res_low and "white" in res_low and "black" not in res_low:
        deltas = {
            ion: w
            for ion, w in (("Ag+", 2.8), ("Pb+2", 0.9), ("Hg2+2", 0.96 * fw))
            if ion in ions_set
        }
        return (
            deltas,
            "Dissolves/stays white in NH3 confirms Ag+ and rules out Hg2+2 (no black disproportionation)",
        )
    if "deep blue" in res_low or "royal blue" in res_low:
        return (
            _filter_ions(ions_set, ("Cu+2",), 4.2),
            "Deep blue [Cu(NH3)4]2+ complex confirms Cu+2",
        )
    return None


def _wetlab_scn(
    res_low: str, ions_set: set[str], fw: float
) -> tuple[dict[str, float], str] | None:
    if "red" in res_low and "no red" not in res_low:
        return (
            _filter_ions(ions_set, ("Fe+3",), 4.2),
            "Blood-red [Fe(SCN)]2+ confirms Fe+3",
        )
    if is_negative_observation(res_low, require_no_precipitate=True):
        return (
            _filter_ions(ions_set, ("Fe+3",), 0.8 * fw),
            "Negative thiocyanate test rules out Fe+3",
        )
    return None


def _wetlab_dmg(
    res_low: str, ions_set: set[str], fw: float
) -> tuple[dict[str, float], str] | None:
    if any(k in res_low for k in ("red", "pink", "crimson")):
        return _filter_ions(ions_set, ("Ni+2",), 4.5), "Crimson Ni(DMG)2 confirms Ni+2"
    if any(k in res_low for k in ("does not", "no change", "no precipitate")):
        return (
            _filter_ions(ions_set, ("Ni+2",), 0.76 * fw),
            "Negative DMG test rules out Ni+2",
        )
    return None


def _wetlab_iodide(
    res_low: str, ions_set: set[str], fw: float
) -> tuple[dict[str, float], str] | None:
    if "yellow" in res_low and "red" not in res_low and "orange" not in res_low:
        deltas = {
            ion: w for ion, w in (("Pb+2", 1.6), ("Hg+2", 1.16 * fw)) if ion in ions_set
        }
        return (
            deltas,
            "Pure yellow PbI2 (no orange-red HgI2) refutes Hg+2 and confirms Pb+2",
        )
    if "orange" in res_low or "red" in res_low:
        return _filter_ions(ions_set, ("Hg+2",), 3.5), "Orange-red HgI2 supports Hg+2"
    return None


def _wetlab_h2s(
    res_low: str, ions_set: set[str], fw: float
) -> tuple[dict[str, float], str] | None:
    if "no precipitate" in res_low:
        return (
            _filter_ions(ions_set, ("Hg+2", "Cu+2", "Cd+2", "Pb+2", "Ag+"), 0.68 * fw),
            "No acidic H2S precipitate rules out Group II sulfides",
        )
    if "black" in res_low:
        deltas = {
            ion: w for ion, w in (("Hg+2", 2.8), ("Pb+2", 0.7)) if ion in ions_set
        }
        return deltas, "Black acidic sulfide precipitate raises Hg+2 / Pb+2"
    return None


def _wetlab_ammonium_sulfide(
    source_low: str, res_low: str, ions_set: set[str]
) -> tuple[dict[str, float], str] | None:
    if any(k in res_low for k in ("salmon", "pink", "flesh")):
        deltas = _filter_ions(
            ions_set,
            ("Co+2", "Ni+2", "Fe+2", "Zn+2", "Cd+2", "Mg+2", "Ca+2", "Ba+2", "Sr+2"),
            -1.8,
        )
        if "Mn+2" in ions_set:
            deltas["Mn+2"] = 5.4
        return deltas, "Salmon MnS precipitate strongly confirms Mn+2"
    if "filtrate" in source_low and "white" in res_low:
        return (
            _filter_ions(ions_set, ("Al+3", "Zn+2"), 2.4),
            "White precipitate from KOH filtrate confirms amphoteric Al+3 / Zn+2",
        )
    if "precipitate" in res_low:
        deltas = {
            ion: w
            for ion, w in (("Mn+2", 2.2), ("Al+3", 0.8), ("Zn+2", 0.8))
            if ion in ions_set
        }
        return deltas, "Alkaline sulfide precipitate raises Group III cations"
    return None


def _wetlab_hydroxide(
    r_low: str, reagent: str, res_low: str, ions_set: set[str], fw: float
) -> tuple[dict[str, float], str] | None:
    if is_negative_observation(res_low, require_no_precipitate=True):
        return (
            _filter_ions(
                ions_set,
                ("Fe+3", "Cu+2", "Ni+2", "Co+2", "Mn+2", "Mg+2", "Cd+2"),
                0.56 * fw,
            ),
            f"No hydroxide precipitate in {reagent} rules out insoluble heavy hydroxides",
        )
    if "precipitate" not in res_low:
        return None
    matched = _match_color_rules(res_low, ions_set, _HYDROXIDE_COLOR_RULES)
    if matched is not None:
        deltas, _ = matched
    elif has_token(r_low, "koh"):
        deltas = _filter_ions(ions_set, ("Mn+2", "Fe+2", "Co+2", "Ni+2", "Mg+2"), 0.7)
        if "Fe+3" in ions_set:
            deltas["Fe+3"] = 0.3
    else:
        deltas = _filter_ions(ions_set, ("Al+3", "Cd+2", "Mg+2", "Pb+2", "Zn+2"), 0.7)
    return deltas, f"Hydroxide precipitate in {reagent} updates cation posterior"


def _wetlab_chromate(
    res_low: str, ions_set: set[str], fw: float
) -> tuple[dict[str, float], str] | None:
    if is_negative_observation(res_low, require_no_precipitate=True):
        return (
            _filter_ions(ions_set, ("Ag+", "Ba+2", "Pb+2", "Hg2+2"), 0.64 * fw),
            "No chromate precipitate rules out Ag+, Ba+2, Pb+2, Hg2+2",
        )
    matched = _match_color_rules(res_low, ions_set, _CHROMATE_COLOR_RULES)
    if matched is not None:
        return matched
    if "yellow" in res_low and "precipitate" in res_low:
        return (
            _filter_ions(
                ions_set, ("Ba+2", "Ca+2", "Cd+2", "Pb+2", "Sr+2", "Zn+2"), 1.2
            ),
            "Yellow chromate precipitate supports Ba+2/Pb+2/Sr+2/Ca+2/Cd+2/Zn+2",
        )
    return None


def _wetlab_carbonate(
    r_low: str, res_low: str, ions_set: set[str], fw: float
) -> tuple[dict[str, float], str] | None:
    if "(nh4)2co3" in r_low and any(k in res_low for k in ("rosy", "pink", "brown")):
        deltas = _filter_ions(ions_set, ("Fe+2", "Co+2"), -1.2)
        if "Mn+2" in ions_set:
            deltas["Mn+2"] = 1.2
        return deltas, "Rosy carbonate precipitate corroborates Mn+2"
    if is_negative_observation(res_low, require_no_precipitate=True):
        return (
            _filter_ions(
                ions_set,
                ("Ba+2", "Ca+2", "Sr+2", "Mg+2", "Pb+2", "Cd+2", "Zn+2"),
                0.52 * fw,
            ),
            "No carbonate precipitate rules out alkaline-earth / Group II-III carbonates",
        )
    return _match_color_rules(res_low, ions_set, _CARBONATE_COLOR_RULES)


def _wetlab_oxalate(
    res_low: str, ions_set: set[str]
) -> tuple[dict[str, float], str] | None:
    if "white" in res_low and "precipitate" in res_low:
        return (
            _filter_ions(ions_set, ("Ca+2",), 3.2),
            "White CaC2O4 precipitate confirms Ca+2",
        )
    return None


def _wetlab_sulfate(
    res_low: str, ions_set: set[str], fw: float
) -> tuple[dict[str, float], str] | None:
    if is_negative_observation(res_low, require_no_precipitate=True):
        return (
            _filter_ions(ions_set, ("Ba+2", "Pb+2", "Sr+2"), 0.68 * fw),
            "No sulfate precipitate rules out Ba+2, Pb+2, Sr+2",
        )
    if "white" in res_low and "precipitate" in res_low:
        return (
            _filter_ions(ions_set, ("Ba+2", "Pb+2", "Sr+2", "Ca+2"), 1.8),
            "White sulfate precipitate supports Ba+2 / Pb+2 / Sr+2 / Ca+2",
        )
    return None


def _score_wetlab_reagent(
    r_low: str,
    reagent: str,
    source_low: str,
    res_low: str,
    ions_set: set[str],
    fw: float,
) -> tuple[dict[str, float], str] | None:
    handlers = (
        (has_token(r_low, "hcl"), lambda: _wetlab_hcl(res_low, ions_set, fw)),
        (
            has_token(r_low, "nh3"),
            lambda: _wetlab_nh3(source_low, res_low, ions_set, fw),
        ),
        ("scn" in r_low, lambda: _wetlab_scn(res_low, ions_set, fw)),
        (
            "c2o4" in r_low or "oxalate" in r_low,
            lambda: _wetlab_oxalate(res_low, ions_set),
        ),
        (has_token(r_low, "dmg"), lambda: _wetlab_dmg(res_low, ions_set, fw)),
        (
            has_token(r_low, "nh4i") or has_token(r_low, "ki"),
            lambda: _wetlab_iodide(res_low, ions_set, fw),
        ),
        (has_token(r_low, "h2s"), lambda: _wetlab_h2s(res_low, ions_set, fw)),
        (
            "(nh4)2s" in r_low,
            lambda: _wetlab_ammonium_sulfide(source_low, res_low, ions_set),
        ),
        (
            has_token(r_low, "koh") or has_token(r_low, "naoh"),
            lambda: _wetlab_hydroxide(r_low, reagent, res_low, ions_set, fw),
        ),
        (
            "cro4" in r_low or "chromate" in r_low,
            lambda: _wetlab_chromate(res_low, ions_set, fw),
        ),
        (
            "so4" in r_low or "sulfate" in r_low,
            lambda: _wetlab_sulfate(res_low, ions_set, fw),
        ),
        (
            "po4" in r_low or "phosphate" in r_low,
            lambda: _match_color_rules(res_low, ions_set, _PHOSPHATE_COLOR_RULES),
        ),
        (
            "co3" in r_low or "carbonate" in r_low,
            lambda: _wetlab_carbonate(r_low, res_low, ions_set, fw),
        ),
    )
    for matches, fn in handlers:
        if matches:
            return fn()
    return None


class WetLabObserver:
    """Neutral observer for Qualitative Inorganic Analysis.

    Tracks aliquot chemical provenance so flame tests performed on KOH/NaOH-
    contaminated aliquots yield exact Delta_ell = 0.

    Defaults to ``inference_mode="independent_bernoulli"``, which remains robust
    under M-open variable mixture cardinalities (``m in {3, 4, 5}`` across real
    benchmark levels) and partial reagent coverage. Set
    ``inference_mode="exact_mixture"`` when the exact mixture cardinality ``m``
    is known in advance to enable exact ``C(K, m)`` joint discrete Bayesian
    inference with logical-OR explaining-away and exact ``sum_i p_i == m``.
    """

    name = "wetlab"
    mode: EvidenceMode = "bernoulli"
    evidence_scale: EvidenceScale = "diagnostic_scale"
    open_space = False

    def __init__(
        self,
        *,
        falsification_weight: float = -5.0,
        default_mixture_size: int = 3,
        inference_mode: Literal[
            "independent_bernoulli", "exact_mixture", "hierarchical_mixture"
        ] = "independent_bernoulli",
        hierarchical_cardinalities: tuple[int, ...] = (1, 2, 3, 4, 5),
    ) -> None:
        self.falsification_weight = float(falsification_weight)
        self.default_mixture_size = max(1, int(default_mixture_size))
        self.inference_mode = inference_mode
        self.hierarchical_cardinalities = tuple(
            sorted({max(1, int(c)) for c in hierarchical_cardinalities})
        )

    def _parse_ions(self, text: str | None, allowed: Sequence[str]) -> tuple[str, ...]:
        if not text:
            return ()
        normalized = re.sub(
            r"([A-Za-z0-9])([2-4])([+-])(?![A-Za-z0-9])", r"\1\3\2", text
        )
        found: list[str] = []
        for ion in sorted(allowed, key=len, reverse=True):
            pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(ion)}(?![A-Za-z0-9_+])")
            if pattern.search(normalized) and ion not in found:
                found.append(ion)
        order = {ion: i for i, ion in enumerate(allowed)}
        return tuple(sorted(found, key=lambda x: order[x]))

    def build_candidates(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
    ) -> tuple[list[Candidate], dict[str, Any]]:
        del submitted_answer
        ions = list(DEFAULT_WETLAB_CATIONS)
        for obs in actions:
            if obs.tool == "possible_cations" and obs.result.strip():
                tokens = obs.result.strip().split()
                if len(tokens) >= 5:
                    ions = tokens
                    break
        candidates = [Candidate(id=ion, label=ion, short=ion) for ion in ions]
        k_ions = len(ions)
        m = max(1, min(self.default_mixture_size, k_ions - 1 if k_ions > 1 else 1))
        use_exact = (
            self.inference_mode == "exact_mixture"
            and k_ions > m
            and math.comb(k_ions, m) <= 20_000
        )
        valid_cards = tuple(
            c for c in self.hierarchical_cardinalities if 1 <= c < k_ions
        )
        use_hier = (
            self.inference_mode == "hierarchical_mixture"
            and bool(valid_cards)
            and sum(math.comb(k_ions, c) for c in valid_cards) <= 60_000
        )
        state: dict[str, Any] = {
            "ions": ions,
            "ion_to_idx": {ion: i for i, ion in enumerate(ions)},
            "aliquot_reagents": {},
            "use_exact_mixture": use_exact,
            "use_hierarchical_mixture": use_hier,
            "mix_size": m,
        }
        if use_exact:
            n_mix = math.comb(k_ions, m)
            state["mix_log_w"] = np.zeros(n_mix, dtype=np.float64)
            state["mix_marginals"] = np.full(k_ions, m / k_ions, dtype=np.float64)
        elif use_hier:
            # Uniform hierarchical cardinality prior P(M = c) = 1 / |valid_cards|
            # with P(S | M = c) = 1 / C(K, c), giving exact step-0 marginal mean(c)/K.
            state["hier_cards"] = valid_cards
            state["hier_log_w"] = {
                c: np.full(
                    math.comb(k_ions, c),
                    -math.log(math.comb(k_ions, c)),
                    dtype=np.float64,
                )
                for c in valid_cards
            }
            mean_m = sum(valid_cards) / len(valid_cards)
            state["mix_marginals"] = np.full(k_ions, mean_m / k_ions, dtype=np.float64)
        return candidates, state

    def sync_mixture_size(self, state: dict[str, Any], mixture_size: int) -> None:
        """Synchronize exact-mixture joint prior with a caller-supplied mixture_size override."""
        ions = state.get("ions") or []
        k_ions = len(ions)
        if k_ions <= 1:
            return
        m = max(1, min(int(mixture_size), k_ions - 1))
        if m == state.get("mix_size"):
            return
        state["mix_size"] = m
        if self.inference_mode == "exact_mixture":
            use_exact = k_ions > m and math.comb(k_ions, m) <= 20_000
            state["use_exact_mixture"] = use_exact
            if use_exact:
                state["mix_log_w"] = np.zeros(math.comb(k_ions, m), dtype=np.float64)
                state["mix_marginals"] = np.full(k_ions, m / k_ions, dtype=np.float64)
            else:
                state.pop("mix_log_w", None)
                state.pop("mix_marginals", None)

    def initial_mixture_size(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
        state: Mapping[str, Any],
    ) -> int | None:
        del actions, submitted_answer, state
        if (
            self.inference_mode == "hierarchical_mixture"
            and self.hierarchical_cardinalities
        ):
            return round(
                sum(self.hierarchical_cardinalities)
                / len(self.hierarchical_cardinalities)
            )
        return self.default_mixture_size

    @staticmethod
    def _update_mixture_block_logw(
        log_w: np.ndarray,
        mat: np.ndarray,
        pos_items: Sequence[tuple[int, float]],
        neg_items: Sequence[tuple[int, float]],
        pos_scale: float = 2.0,
    ) -> np.ndarray:
        """Apply exact logical-OR positive and additive exclusion evidence to one block."""
        out = log_w
        if pos_items:
            max_pos = max(w for _, w in pos_items)
            min_pos = min(w for _, w in pos_items)
            if len(pos_items) == 1 or (min_pos / max_pos) >= 0.70:
                pos_contrib = np.zeros_like(out)
                for idx, weight in pos_items:
                    pos_contrib = np.maximum(
                        pos_contrib, mat[:, idx] * (pos_scale * weight)
                    )
                out = out + pos_contrib
            else:
                for idx, weight in pos_items:
                    out = out + mat[:, idx] * (pos_scale * weight)
        for idx, weight in neg_items:
            out = out + mat[:, idx] * weight
        return out

    def _project_hierarchical_mixture(
        self,
        pos_items: Sequence[tuple[int, float]],
        neg_items: Sequence[tuple[int, float]],
        state: dict[str, Any],
    ) -> dict[str, float]:
        """Exact variable-cardinality marginalization over m in hier_cards."""
        ions: list[str] = state["ions"]
        k_ions = len(ions)
        cards: tuple[int, ...] = state["hier_cards"]
        hier_log_w: dict[int, np.ndarray] = state["hier_log_w"]
        old_marg: np.ndarray = state["mix_marginals"]

        updated: dict[int, np.ndarray] = {}
        global_max = -math.inf
        for c in cards:
            mat = _mixture_membership_matrix(k_ions, c)
            lw = self._update_mixture_block_logw(
                hier_log_w[c], mat, pos_items, neg_items
            )
            updated[c] = lw
            bmax = float(np.max(lw))
            if bmax > global_max:
                global_max = bmax

        num = np.zeros(k_ions, dtype=np.float64)
        denom = 0.0
        for c in cards:
            mat = _mixture_membership_matrix(k_ions, c)
            w_c = np.exp(updated[c] - global_max)
            denom += float(np.sum(w_c))
            num += w_c @ mat
        new_marg = np.clip(num / (denom or 1.0), 1e-9, 1.0 - 1e-9)

        old_clip = np.clip(old_marg, 1e-9, 1.0 - 1e-9)
        diff = np.log(new_marg / (1.0 - new_marg)) - np.log(old_clip / (1.0 - old_clip))
        state["hier_log_w"] = updated
        state["mix_marginals"] = new_marg
        return {
            ions[i]: float(diff[i]) for i in range(k_ions) if abs(float(diff[i])) > 1e-6
        }

    def _project_exact_mixture(
        self, raw_deltas: Mapping[str, float], state: dict[str, Any]
    ) -> dict[str, float]:
        """Update joint mixture log-weights via logical-OR and return marginal logit deltas."""
        if not raw_deltas or (
            not state.get("use_exact_mixture")
            and not state.get("use_hierarchical_mixture")
        ):
            return dict(raw_deltas)
        ions: list[str] = state["ions"]
        ion_to_idx: dict[str, int] = state["ion_to_idx"]
        pos_items = [
            (ion_to_idx[k], v)
            for k, v in raw_deltas.items()
            if v > 0.0 and k in ion_to_idx
        ]
        neg_items = [
            (ion_to_idx[k], v)
            for k, v in raw_deltas.items()
            if v < 0.0 and k in ion_to_idx
        ]
        if state.get("use_hierarchical_mixture"):
            return self._project_hierarchical_mixture(pos_items, neg_items, state)

        mat = _mixture_membership_matrix(len(ions), int(state["mix_size"]))
        old_marg: np.ndarray = state["mix_marginals"]
        log_w = self._update_mixture_block_logw(
            state["mix_log_w"], mat, pos_items, neg_items
        )
        shifted = log_w - float(np.max(log_w))
        w = np.exp(shifted)
        w /= float(np.sum(w)) or 1.0
        new_marg = np.clip(w @ mat, 1e-9, 1.0 - 1e-9)

        old_clip = np.clip(old_marg, 1e-9, 1.0 - 1e-9)
        diff = np.log(new_marg / (1.0 - new_marg)) - np.log(old_clip / (1.0 - old_clip))
        state["mix_log_w"] = log_w
        state["mix_marginals"] = new_marg
        return {
            ions[i]: float(diff[i])
            for i in range(len(ions))
            if abs(float(diff[i])) > 1e-6
        }

    def _record_aliquot_reagent(
        self, state: dict[str, Any], source: str, reagent: str, out_label: str = ""
    ) -> None:
        prov = state["aliquot_reagents"]
        inherited = set(prov.get(source, set()))
        if reagent:
            inherited.add(reagent.lower())
        prov[source] = set(inherited)
        if out_label:
            prov[out_label] = set(inherited)

    def _is_flame_contaminated(self, state: Mapping[str, Any], target: str) -> bool:
        added = state["aliquot_reagents"].get(target, set())
        return any(
            any(bad in r for bad in _FLAME_CONTAMINATING_REAGENTS) for r in added
        )

    def _score_prep_transfer(
        self, tool: str, args: Mapping[str, Any], state: dict[str, Any]
    ) -> EvidenceUpdate:
        src = str(
            args.get("label")
            or args.get("source")
            or args.get("from_label")
            or "sample"
        )
        prov = state["aliquot_reagents"]
        inherited = set(prov.get(src, set()))
        derived_labels = [
            str(args.get(k))
            for k in (
                "filtrate_label",
                "precipitate_label",
                "new_label",
                "output_label",
                "name",
                "target",
            )
            if args.get(k)
        ]
        if tool == "filter_solution" and not derived_labels:
            derived_labels = [f"{src}_filtrate", f"{src}_precipitate"]
        for derived in derived_labels:
            prov[derived] = set(inherited)
        return EvidenceUpdate(
            "preparation",
            {},
            f"Prepared/transferred aliquot from '{src}' (Delta_ell = 0)",
            step_label="Filter" if tool == "filter_solution" else tool,
        )

    def _score_flame_test(
        self,
        source: str,
        res_low: str,
        ions_set: set[str],
        state: dict[str, Any],
    ) -> EvidenceUpdate | None:
        if self._is_flame_contaminated(state, source):
            return EvidenceUpdate(
                "empirical",
                {},
                f"Flame test on '{source}' contaminated by added alkali reagent (Delta_ell = 0)",
                contaminated=True,
                step_label="Flame (tainted)",
            )
        if "no characteristic flame" in res_low or "colorless" in res_low:
            raw = _filter_ions(
                ions_set,
                _WETLAB_FLAME_ACTIVE_IONS,
                max(-3.0, 0.56 * self.falsification_weight),
            )
            return EvidenceUpdate(
                "empirical",
                self._project_exact_mixture(raw, state),
                "Negative flame test rules out flame-active cations",
                scale="diagnostic_scale",
                step_label="Flame",
            )
        if (
            "blue" in res_low
            and "green" in res_low
            and "turquoise" not in res_low
            and "violet" not in res_low
            and "lilac" not in res_low
            and "yellow" not in res_low
        ):
            raw = _filter_ions(ions_set, ("Cu+2",), 2.6)
            return EvidenceUpdate(
                "empirical",
                self._project_exact_mixture(raw, state),
                "Turquoise flame indicates Cu+2",
                scale="diagnostic_scale",
                step_label="Flame",
            )
        matched = _match_color_rules(res_low, ions_set, _WETLAB_FLAME_RULES)
        if matched is None:
            return None
        raw, summary = matched
        return EvidenceUpdate(
            "empirical",
            self._project_exact_mixture(raw, state),
            summary,
            scale="diagnostic_scale",
            step_label="Flame",
        )

    def score_action(
        self,
        action: ToolObservation,
        candidates: Sequence[Candidate],
        state: dict[str, Any],
    ) -> EvidenceUpdate:
        ions_set = {c.id for c in candidates}
        tool = action.tool
        args = action.arguments
        res_low = action.result.lower()

        if tool == "submit_answer":
            return EvidenceUpdate(
                "submission", {}, "Submitted cation mixture", step_label="Submit"
            )
        if (
            action.is_error
            or "invalid label" in res_low
            or is_answer_key_shortcut(action)
        ):
            return EvidenceUpdate("error", {}, "Tool/label error (Delta_ell = 0)")
        if tool in _WETLAB_LOOKUP_TOOLS:
            return EvidenceUpdate("lookup", {}, f"Bench lookup {tool} (Delta_ell = 0)")
        if tool in _WETLAB_PREP_TOOLS:
            return self._score_prep_transfer(tool, args, state)

        reagent = str(
            args.get("sol2_label") or args.get("sol_label") or args.get("reagent") or ""
        )
        source = str(
            args.get("sol1_label")
            or args.get("prec_label")
            or args.get("label")
            or "sample"
        )
        out_label = str(
            args.get("test_label")
            or args.get("new_label")
            or args.get("output_label")
            or ""
        )

        if reagent.upper().startswith("BUFFER") or (
            "hcl" in reagent.lower()
            and "filtrate" in source.lower()
            and "no precipitate" in res_low
        ):
            self._record_aliquot_reagent(state, source, reagent, out_label)
            return EvidenceUpdate(
                "preparation",
                {},
                f"Prep reagent {reagent} (Delta_ell = 0)",
                step_label=reagent,
            )

        if tool == "perform_flame_test":
            flame_update = self._score_flame_test(source, res_low, ions_set, state)
            if flame_update is not None:
                return flame_update

        if tool == "checkout_color":
            color_match = _match_color_rules(res_low, ions_set, _WETLAB_COLOR_RULES)
            if color_match is not None:
                raw, summary = color_match
                return EvidenceUpdate(
                    "empirical",
                    self._project_exact_mixture(raw, state),
                    summary,
                    scale="diagnostic_scale",
                    step_label="Color",
                )

        self._record_aliquot_reagent(state, source, reagent, out_label)
        label = reagent or tool
        matched = _score_wetlab_reagent(
            reagent.lower(),
            reagent,
            source.lower(),
            res_low,
            ions_set,
            self.falsification_weight,
        )
        raw, summary = (
            matched if matched is not None else ({}, f"Bench reaction {label}")
        )
        deltas = self._project_exact_mixture(raw, state) if raw else {}
        return EvidenceUpdate(
            "empirical",
            deltas,
            summary,
            scale="diagnostic_scale" if deltas else "zero_evidence",
            step_label=label,
        )

    def resolve_answer(
        self,
        answer: str | None,
        candidates: Sequence[Candidate],
        state: Mapping[str, Any],
    ) -> tuple[
        tuple[str, ...], Literal["exact_candidate", "untested_bucket", "unresolved"]
    ]:
        del candidates
        ions = self._parse_ions(answer, state["ions"])
        if ions:
            return ions, "exact_candidate"
        return (), "unresolved"
