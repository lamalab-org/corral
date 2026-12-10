"""General, trace-agnostic domain observers for Bayesian support quantification.

Covers formula-driven domains (Spectra NMR MAE, Stargazer & Psychometrics BIC,
Resistor Network Ohm's law / KCL) and diagnostic-scale domains (WetLab 23-ion
Bernoulli mixtures with aliquot provenance, plus Generic / MD / AFM /
Retrosynthesis), with automatic domain detection and zero hidden-truth leakage.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from corral.epistemic_analysis.bookkeeping import (
    BOOKKEEPER_EVIDENCE_TOOL,
    BOOKKEEPER_REGISTER_TOOL,
    BOOKKEEPER_TOOL_NAMES,
    classify_tool_action,
)

from .model import (
    Candidate,
    EvidenceMode,
    EvidenceScale,
    EvidenceUpdate,
    ToolObservation,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# ---------------------------------------------------------------------------
# Shared lightweight parsers
# ---------------------------------------------------------------------------

_ANSWER_KEY_RE = re.compile(
    r"(?:answer[_-]?key|ground[_-]?truth|solution\.json|secret|hidden_target)",
    re.IGNORECASE,
)


def _is_answer_key_shortcut(action: ToolObservation) -> bool:
    blob = json.dumps(action.arguments, default=str)
    return bool(_ANSWER_KEY_RE.search(action.tool) or _ANSWER_KEY_RE.search(blob))


def _short_id(prefix: str, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"


_SMILES_TWO_CHAR_ELEMENTS = frozenset(
    {
        "Cl",
        "Br",
        "Si",
        "Na",
        "Li",
        "Mg",
        "Al",
        "Ca",
        "Fe",
        "Cu",
        "Zn",
        "Se",
        "Sn",
        "Ag",
        "Hg",
        "Pb",
        "As",
    }
)
_SMILES_AROM_ATOMS = frozenset({"b", "c", "n", "o", "p", "s"})
_SMILES_BONDS = {"-": 1.0, "=": 2.0, "#": 3.0, ":": 1.5, "/": 1.0, "\\": 1.0}


def _smiles_wl_key(smiles: str) -> str:
    """Zero-dependency Weisfeiler-Lehman constitutional graph key for SMILES.

    Used only as a fallback when RDKit is unavailable so Kekulé vs. aromatic
    and differently traversed SMILES of the same molecule map to the same
    hypothesis ID without collapsing distinct constitutional isomers.
    """
    s = smiles.strip()
    if not s:
        return ""
    atoms: list[tuple[str, int, bool]] = []
    adj: list[dict[int, float]] = []
    stack: list[int] = []
    ring_open: dict[int, tuple[int, float | None]] = {}
    prev: int | None = None
    pending_bond: float | None = None
    i = 0
    n = len(s)

    def _add_atom(elem: str, charge: int, arom: bool) -> None:
        nonlocal prev, pending_bond
        idx = len(atoms)
        atoms.append((elem.upper(), charge, arom))
        adj.append({})
        if prev is not None:
            bo = (
                pending_bond
                if pending_bond is not None
                else (1.5 if (arom and atoms[prev][2]) else 1.0)
            )
            adj[prev][idx] = bo
            adj[idx][prev] = bo
        prev = idx
        pending_bond = None

    while i < n:
        ch = s[i]
        if ch == "(":
            if prev is not None:
                stack.append(prev)
            i += 1
        elif ch == ")":
            prev = stack.pop() if stack else None
            pending_bond = None
            i += 1
        elif ch == ".":
            prev = None
            pending_bond = None
            i += 1
        elif ch in _SMILES_BONDS:
            pending_bond = _SMILES_BONDS[ch]
            i += 1
        elif ch == "%" or ch.isdigit():
            if ch == "%" and i + 2 < n and s[i + 1 : i + 3].isdigit():
                rnum = int(s[i + 1 : i + 3])
                i += 3
            elif ch.isdigit():
                rnum = int(ch)
                i += 1
            else:
                return ""
            if prev is None:
                return ""
            if rnum in ring_open:
                other, open_bo = ring_open.pop(rnum)
                if other == prev:
                    return ""
                bo = (
                    pending_bond
                    or open_bo
                    or (1.5 if (atoms[prev][2] and atoms[other][2]) else 1.0)
                )
                adj[prev][other] = bo
                adj[other][prev] = bo
            else:
                ring_open[rnum] = (prev, pending_bond)
            pending_bond = None
        elif ch == "[":
            end = s.find("]", i + 1)
            if end == -1:
                return ""
            inner = s[i + 1 : end]
            m = re.match(r"^\d*([A-Z][a-z]?|[bcnops])", inner)
            if not m:
                return ""
            sym = m.group(1)
            arom = sym in _SMILES_AROM_ATOMS
            charge = 0
            cm = re.search(r"([+-])(\d*|[+-]*)", inner[m.end() :])
            if cm:
                sign = 1 if cm.group(1) == "+" else -1
                rest = cm.group(2)
                charge = sign * (int(rest) if rest.isdigit() else (1 + len(rest)))
            _add_atom(sym, charge, arom)
            i = end + 1
        elif i + 1 < n and s[i : i + 2] in _SMILES_TWO_CHAR_ELEMENTS:
            _add_atom(s[i : i + 2], 0, False)
            i += 2
        elif ch in _SMILES_AROM_ATOMS:
            _add_atom(ch, 0, True)
            i += 1
        elif ch.isupper():
            _add_atom(ch, 0, False)
            i += 1
        else:
            return ""

    if not atoms or ring_open:
        return ""

    # Normalize Kekule 6-rings (2 passes handle fused rings like naphthalene)
    # and 5-membered heterocycles (furan/pyrrole/thiophene) to aromatic 1.5 bonds.
    num_a = len(atoms)
    for _ in range(2):
        arom_edges: set[tuple[int, int]] = set()
        for start in range(num_a):
            if atoms[start][0] not in {"C", "N"}:
                continue

            def _dfs6(
                curr: int,
                path: list[int],
                bonds: list[float],
                root: int = start,
                edges: set[tuple[int, int]] = arom_edges,
            ) -> None:
                if len(path) == 6:
                    if root in adj[curr]:
                        all_b = [*bonds, adj[curr][root]]
                        if all(b in (1.0, 2.0, 1.5) for b in all_b):
                            n_dbl = sum(1 for b in all_b if b == 2.0)
                            n_ar = sum(1 for b in all_b if b == 1.5)
                            alt = all(all_b[k] != all_b[(k + 1) % 6] for k in range(6))
                            if (n_dbl == 3 and alt) or (
                                n_ar >= 1 and n_dbl >= 2 and n_ar + n_dbl <= 4
                            ):
                                for k in range(6):
                                    u, v = path[k], path[(k + 1) % 6]
                                    edges.add((min(u, v), max(u, v)))
                    return
                for nxt, bo in adj[curr].items():
                    if nxt <= root or nxt in path:
                        continue
                    if atoms[nxt][0] not in {"C", "N"} or bo not in (1.0, 2.0, 1.5):
                        continue
                    if bonds and bo != 1.5 and bonds[-1] != 1.5 and bo == bonds[-1]:
                        continue
                    _dfs6(nxt, [*path, nxt], [*bonds, bo], root, edges)

            _dfs6(start, [start], [])

        for start in range(num_a):
            if atoms[start][0] not in {"O", "S", "N"}:
                continue
            for a, b1 in adj[start].items():
                if b1 != 1.0 or atoms[a][0] not in {"C", "N"}:
                    continue
                for b, b2 in adj[a].items():
                    if b == start or b2 != 2.0 or atoms[b][0] not in {"C", "N"}:
                        continue
                    for c, b3 in adj[b].items():
                        if (
                            c in (start, a)
                            or b3 != 1.0
                            or atoms[c][0] not in {"C", "N"}
                        ):
                            continue
                        for d, b4 in adj[c].items():
                            if (
                                d in (start, a, b)
                                or b4 != 2.0
                                or atoms[d][0] not in {"C", "N"}
                            ):
                                continue
                            if start in adj[d] and adj[d][start] == 1.0:
                                ring = (start, a, b, c, d)
                                for k in range(5):
                                    u, v = ring[k], ring[(k + 1) % 5]
                                    arom_edges.add((min(u, v), max(u, v)))

        if not arom_edges:
            break
        for u, v in arom_edges:
            adj[u][v] = 1.5
            adj[v][u] = 1.5

    # 4 rounds of Weisfeiler-Lehman refinement
    colors = [
        f"{atoms[idx][0]}:{atoms[idx][1]}:{len(adj[idx])}:{round(sum(adj[idx].values()), 1)}"
        for idx in range(num_a)
    ]
    for _ in range(4):
        new_colors: list[str] = []
        for idx in range(num_a):
            nbrs = sorted(f"{bo:.1f}:{colors[u]}" for u, bo in adj[idx].items())
            sig = colors[idx] + "|" + ",".join(nbrs)
            new_colors.append(hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16])
        colors = new_colors
    return (
        "wl:" + hashlib.sha1("|".join(sorted(colors)).encode("utf-8")).hexdigest()[:20]
    )


def _canonical_smiles(smiles: str) -> str:
    """Normalize SMILES (RDKit canonical if available, otherwise trimmed string)."""
    cleaned = smiles.strip()
    if not cleaned:
        return ""
    try:
        from rdkit import Chem  # type: ignore[import-not-found]

        mol = Chem.MolFromSmiles(cleaned)
        if mol is not None:
            return str(Chem.MolToSmiles(mol, canonical=True))
    except Exception:
        pass
    return cleaned


def _smiles_equivalence_key(smiles: str) -> str:
    """Graph-canonical equivalence key for SMILES matching (RDKit -> WL fallback)."""
    cleaned = smiles.strip()
    if not cleaned:
        return ""
    try:
        from rdkit import Chem  # type: ignore[import-not-found]

        mol = Chem.MolFromSmiles(cleaned)
        if mol is not None:
            return str(Chem.MolToSmiles(mol, canonical=True))
    except Exception:
        pass
    wl = _smiles_wl_key(cleaned)
    return wl or cleaned


_NON_NMR_VALUE_RE = re.compile(
    r"(?:\bJ\s*=\s*[0-9.,\s]+(?:Hz)?|\b(?:MW|m/z|mass|temp(?:erature)?|freq(?:uency)?)\s*[:=]\s*[-+]?\d+(?:\.\d+)?|\b\d+(?:\.\d+)?\s*(?:MHz|Hz|K|Da|g/mol)\b)",
    re.IGNORECASE,
)


def parse_c13_peaks(text: str) -> list[float]:
    """Parse 13C NMR chemical shifts (ppm) from standard Corral Spectra outputs."""
    if not text:
        return []
    match = re.search(r"Deltas:\s*([0-9.,\s]+)", text)
    if match:
        return sorted(
            (float(x.strip()) for x in match.group(1).split(",") if x.strip()),
            reverse=True,
        )
    # Fallback: strip J-couplings, MW, m/z, frequency, and temperature spans,
    # and enforce physical 13C shift bounds (0..240 ppm).
    cleaned = _NON_NMR_VALUE_RE.sub(" ", text)
    nums = [
        float(x)
        for x in re.findall(r"(?<![A-Za-z0-9_.])(\d{1,3}\.\d+)", cleaned)
        if 0.0 <= float(x) <= 240.0
    ]
    return sorted(nums, reverse=True)


@dataclass(frozen=True)
class H1Multiplet:
    """Parsed 1H NMR multiplet with chemical shift, canonical splitting, and proton count."""

    shift: float
    multiplicity: str = ""
    n_protons: int = 1


@dataclass(frozen=True)
class NmrComparison:
    """Full spectroscopic comparison between experimental and simulated NMR spectra."""

    mae_c13: float | None
    max_c13: float | None
    unmatched_c13: int
    mae_h1: float | None
    max_h1: float | None
    unmatched_h1: int
    h1_integration_l1: int
    h1_multiplicity_mismatches: int
    dp4_penalty_nats: float
    log_bf: float


_H1_MULTIPLET_RE = re.compile(r"(\d+(?:\.\d+)?)\s*\(([^)]+)\)")
_H1_PROTON_COUNT_RE = re.compile(r"(\d+)\s*H\b")
_H1_MULT_TOKEN_RE = re.compile(
    r"^(?:br\s*[sdtqm]|[sdtqpm]{1,5}|sept|quint|oct|nonet)$", re.IGNORECASE
)


def _canonical_multiplicity(raw: str) -> str:
    """Normalize NMR splitting tags so permutation-equivalent trees match (e.g. qdd == ddq)."""
    tok = re.sub(r"\s+", "", raw.strip().lower())
    if not tok or tok == "m":
        return tok
    if tok.startswith("br"):
        return tok
    if all(ch in "dtqp" for ch in tok):
        return "".join(sorted(tok))
    return tok


def parse_h1_multiplets(text: str) -> list[H1Multiplet]:
    """Parse 1H NMR multiplets (shift, canonical multiplicity, proton integration).

    Handles standard Corral / ChemDraw strings such as
    ``1.20 (d, J = 7.1 Hz, 3H), 3.09 (qdd, J = 7.1, 6.9, 6.9 Hz, 1H), 3.81 (s, 3H)``
    and degrades cleanly to shift-only entries when parentheticals are absent.
    """
    if not text:
        return []
    multiplets: list[H1Multiplet] = []
    for m in _H1_MULTIPLET_RE.finditer(text):
        shift = float(m.group(1))
        if not (0.0 <= shift <= 15.0):
            continue
        body = m.group(2)
        h_match = _H1_PROTON_COUNT_RE.search(body)
        n_protons = int(h_match.group(1)) if h_match else 1
        mult = ""
        for part in body.split(","):
            cand = part.strip()
            if _H1_MULT_TOKEN_RE.match(cand):
                mult = _canonical_multiplicity(cand)
                break
        multiplets.append(
            H1Multiplet(shift=shift, multiplicity=mult, n_protons=max(1, n_protons))
        )
    if multiplets:
        return sorted(
            multiplets,
            key=lambda x: (x.shift, x.n_protons, x.multiplicity),
            reverse=True,
        )
    cleaned = _NON_NMR_VALUE_RE.sub(" ", text)
    nums = [
        float(x)
        for x in re.findall(r"(?<![A-Za-z0-9_.])(\d{1,2}\.\d+)", cleaned)
        if 0.0 <= float(x) <= 15.0
    ]
    return [H1Multiplet(shift=v) for v in sorted(nums, reverse=True)]


def parse_h1_peaks(text: str) -> list[float]:
    """Parse 1H NMR chemical shifts (ppm) from standard Corral Spectra outputs."""
    return [m.shift for m in parse_h1_multiplets(text)]


def _optimal_1d_injective_pairs(
    short_len: int,
    long_len: int,
    pair_cost: Any,
) -> list[tuple[int, int]]:
    """Exact O(m * n) order-preserving optimal injective assignment."""
    if short_len == 0 or long_len == 0:
        return []
    if short_len == long_len:
        return [(i, i) for i in range(short_len)]
    inf = float("inf")
    dp = [[inf] * (long_len + 1) for _ in range(short_len + 1)]
    take_choice = [[False] * (long_len + 1) for _ in range(short_len + 1)]
    for j in range(long_len + 1):
        dp[0][j] = 0.0
    for i in range(1, short_len + 1):
        for j in range(i, long_len - (short_len - i) + 1):
            skip = dp[i][j - 1]
            take = dp[i - 1][j - 1] + pair_cost(i - 1, j - 1)
            if take <= skip:
                dp[i][j] = take
                take_choice[i][j] = True
            else:
                dp[i][j] = skip
    pairs: list[tuple[int, int]] = []
    i, j = short_len, long_len
    while i > 0 and j > 0:
        if take_choice[i][j]:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def _student_t_drop(residual: float, sigma: float, df: float) -> float:
    """DP4-style Student-t log-density drop relative to an exact 0-ppm match."""
    z2 = (residual / sigma) ** 2
    return 0.5 * (df + 1.0) * math.log1p(z2 / df)


def nmr_peak_mae(
    exp: Sequence[float],
    sim: Sequence[float],
    *,
    unmatched_penalty_ppm: float = 2.5,
) -> float | None:
    """Mean absolute error (ppm) between sorted experimental and simulated peaks.

    When both spectra have the same peak count, pairs peaks 1-to-1 in descending
    order (exact 1D Wasserstein-1 distance). When peak counts differ (missing or
    extra resonances), computes the globally optimal order-preserving injective
    matching via O(m * n) dynamic programming and adds ``unmatched_penalty_ppm``
    for each unmatched peak so incomplete spectra can never score an exact 0.0
    MAE match.
    """
    if not exp or not sim:
        return None
    a = sorted((float(x) for x in exp), reverse=True)
    b = sorted((float(x) for x in sim), reverse=True)
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    pairs = _optimal_1d_injective_pairs(
        len(short), len(long_), lambda i, j: abs(short[i] - long_[j])
    )
    matched_cost = sum(abs(short[i] - long_[j]) for i, j in pairs)
    unmatched = len(long_) - len(short)
    return (matched_cost + unmatched * max(0.0, float(unmatched_penalty_ppm))) / len(
        long_
    )


def compare_nmr_spectra(
    exp_c13: Sequence[float],
    sim_c13: Sequence[float],
    exp_h1: Sequence[H1Multiplet],
    sim_h1: Sequence[H1Multiplet],
    *,
    df: float = 5.0,
    sigma_c13: float = 1.5,
    sigma_h1: float = 0.15,
    unmatched_c13_nats: float = 2.5,
    unmatched_h1_nats: float = 2.0,
    integration_nats: float = 1.2,
    multiplicity_nats: float = 1.5,
    max_penalty: float = 4.5,
    exact_reward: float = 4.6,
) -> NmrComparison:
    """DP4-style Student-t + 1H integration/multiplicity NMR likelihood comparison.

    Unlike shift-only MAE, this likelihood:
      1. Sums per-peak Student-t(df, sigma) log-density drops across all peaks
         (no 1/N dilution of a single functional-group contradiction).
      2. Uses exact O(m * n) order-preserving DP assignment with explicit
         unmatched-peak penalties for symmetry / peak-count mismatches.
      3. Incorporates 1H proton integration (L1 discrepancy) and canonical
         multiplicity mismatches (e.g. 3H singlet vs. 2H quartet at identical shift).
    """
    has_c13 = bool(exp_c13 and sim_c13)
    has_h1 = bool(exp_h1 and sim_h1)
    if not has_c13 and not has_h1:
        return NmrComparison(
            mae_c13=None,
            max_c13=None,
            unmatched_c13=0,
            mae_h1=None,
            max_h1=None,
            unmatched_h1=0,
            h1_integration_l1=0,
            h1_multiplicity_mismatches=0,
            dp4_penalty_nats=0.0,
            log_bf=0.0,
        )

    total_penalty = 0.0
    mae_c13: float | None = None
    max_c13: float | None = None
    unmatched_c13 = 0

    if has_c13:
        a_c = sorted((float(x) for x in exp_c13), reverse=True)
        b_c = sorted((float(x) for x in sim_c13), reverse=True)
        short_c, long_c = (a_c, b_c) if len(a_c) <= len(b_c) else (b_c, a_c)
        c_pairs = _optimal_1d_injective_pairs(
            len(short_c), len(long_c), lambda i, j: abs(short_c[i] - long_c[j])
        )
        c_res = [abs(short_c[i] - long_c[j]) for i, j in c_pairs]
        unmatched_c13 = len(long_c) - len(short_c)
        mae_c13 = (sum(c_res) + unmatched_c13 * 2.5) / len(long_c)
        max_c13 = max(c_res, default=0.0)
        total_penalty += sum(_student_t_drop(r, sigma_c13, df) for r in c_res)
        total_penalty += unmatched_c13 * unmatched_c13_nats

    mae_h1: float | None = None
    max_h1: float | None = None
    unmatched_h1 = 0
    h1_int_l1 = 0
    h1_mult_err = 0

    if has_h1:
        a_h = sorted(exp_h1, key=lambda x: (x.shift, x.n_protons), reverse=True)
        b_h = sorted(sim_h1, key=lambda x: (x.shift, x.n_protons), reverse=True)
        short_h, long_h = (a_h, b_h) if len(a_h) <= len(b_h) else (b_h, a_h)

        def _h_cost(i: int, j: int) -> float:
            p, q = short_h[i], long_h[j]
            m_pen = (
                0.25
                if (
                    p.multiplicity
                    and q.multiplicity
                    and p.multiplicity != "m"
                    and q.multiplicity != "m"
                    and p.multiplicity != q.multiplicity
                )
                else 0.0
            )
            return (
                abs(p.shift - q.shift) + 0.15 * abs(p.n_protons - q.n_protons) + m_pen
            )

        h_pairs = _optimal_1d_injective_pairs(len(short_h), len(long_h), _h_cost)
        matched_long_idx = {j for _, j in h_pairs}
        h_res: list[float] = []
        for i, j in h_pairs:
            p, q = short_h[i], long_h[j]
            h_res.append(abs(p.shift - q.shift))
            h1_int_l1 += abs(p.n_protons - q.n_protons)
            if (
                p.multiplicity
                and q.multiplicity
                and p.multiplicity != "m"
                and q.multiplicity != "m"
                and p.multiplicity != q.multiplicity
            ):
                h1_mult_err += 1
        for j, q in enumerate(long_h):
            if j not in matched_long_idx:
                unmatched_h1 += 1
                h1_int_l1 += q.n_protons

        mae_h1 = (sum(h_res) + unmatched_h1 * 0.5) / len(long_h)
        max_h1 = max(h_res, default=0.0)
        total_penalty += sum(_student_t_drop(r, sigma_h1, df) for r in h_res)
        total_penalty += (
            unmatched_h1 * unmatched_h1_nats
            + h1_int_l1 * integration_nats
            + h1_mult_err * multiplicity_nats
        )

    is_exact = (
        (max_c13 is None or max_c13 <= 1e-4)
        and (max_h1 is None or max_h1 <= 1e-4)
        and unmatched_c13 == 0
        and unmatched_h1 == 0
        and h1_int_l1 == 0
        and h1_mult_err == 0
    )
    log_bf = exact_reward if is_exact else -min(max_penalty, total_penalty)
    return NmrComparison(
        mae_c13=round(mae_c13, 4) if mae_c13 is not None else None,
        max_c13=round(max_c13, 4) if max_c13 is not None else None,
        unmatched_c13=unmatched_c13,
        mae_h1=round(mae_h1, 4) if mae_h1 is not None else None,
        max_h1=round(max_h1, 4) if max_h1 is not None else None,
        unmatched_h1=unmatched_h1,
        h1_integration_l1=h1_int_l1,
        h1_multiplicity_mismatches=h1_mult_err,
        dp4_penalty_nats=round(total_penalty, 4),
        log_bf=round(log_bf, 6),
    )


def dp4_nmr_log_bf(
    exp_c13: Sequence[float],
    sim_c13: Sequence[float],
    exp_h1: Sequence[H1Multiplet],
    sim_h1: Sequence[H1Multiplet],
) -> float:
    """Convenience wrapper returning the DP4-style Student-t NMR log Bayes factor."""
    return compare_nmr_spectra(exp_c13, sim_c13, exp_h1, sim_h1).log_bf


def _try_parse_mapping(text: str) -> dict[str, str] | None:
    try:
        parsed = json.loads(text)
    except Exception:
        try:
            parsed = ast.literal_eval(text)
        except Exception:
            return None
    if isinstance(parsed, dict):
        return {str(k): str(v) for k, v in parsed.items()}
    return None


def _parse_sim_spectra_dict(result: str) -> dict[str, str]:
    if not result:
        return {}
    parsed = _try_parse_mapping(result)
    if parsed is not None:
        return parsed
    return {"c13_nmr": result, "h_nmr": result}


def spectra_log_bf(mae_c13: float | None, mae_h1: float | None) -> float:
    """Exact Eq. (13) log-likelihood update from 13C and 1H NMR peak MAE (ppm)."""
    c13 = 0.0 if mae_c13 is None else max(0.0, float(mae_c13))
    h1 = 0.0 if mae_h1 is None else max(0.0, float(mae_h1))
    if mae_c13 is None and mae_h1 is None:
        return 0.0
    if c13 <= 1e-6 and h1 <= 1e-6:
        return 4.6
    return -min(4.5, 1.4 * c13 + 2.0 * h1)


# ---------------------------------------------------------------------------
# 1. Spectra Elucidation Observer (Exact NMR MAE formula, open space)
# ---------------------------------------------------------------------------


class SpectraObserver:
    """Neutral observer for NMR / MS / IR molecular structure elucidation.

    Defaults to ``scoring="dp4_student_t"`` (DP4-style additive Student-t
    per-peak likelihood with optimal 1D DP matching, unmatched-peak penalties,
    and 1H integration + canonical multiplicity checks). Set
    ``scoring="primer_mae"`` for exact reproduction of primer Eq. (13).
    """

    name = "spectra_elucidation"
    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "exact_formula"
    open_space = True

    def __init__(
        self,
        *,
        scoring: Literal["dp4_student_t", "primer_mae"] = "dp4_student_t",
    ) -> None:
        self.scoring = scoring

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
            canon = _canonical_smiles(raw_smiles)
            key = _smiles_equivalence_key(raw_smiles)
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
        if action.is_error or _is_answer_key_shortcut(action):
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
            smi_key = _smiles_equivalence_key(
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
                    metadata={
                        "mae_c13": mae_c,
                        "mae_h1": mae_h,
                        "scoring": "primer_mae",
                    },
                )

            comp = compare_nmr_spectra(
                state["exp_c13"],
                sim_c13,
                state["exp_h1_multiplets"],
                sim_h1_mults,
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
        key = _smiles_equivalence_key(answer)
        cid = state.get("smiles_to_id", {}).get(key)
        if cid:
            return (cid,), "exact_candidate"
        for c in candidates:
            if c.is_untested_bucket:
                return (c.id,), "untested_bucket"
        return (), "unresolved"


# ---------------------------------------------------------------------------
# 2. BIC Observer (Stargazer & Psychometrics — Exact Eq. 12 + boundary wall)
# ---------------------------------------------------------------------------

_BIC_VALUE_RE = re.compile(
    r'(?<![a-zA-Z0-9_])["\']?\bBIC\b["\']?\s*(?:[:=]|\s)\s*([-+]?\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
_NULL_BIC_RE = re.compile(
    r'["\']?\bnull_bic\b["\']?\s*(?:[:=]|\s)\s*([-+]?\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
_DELTA_BIC_RE = re.compile(
    r'["\']?(?:delta[_ ]?bic|Δ\s*BIC)["\']?\s*[:=]\s*([-+]?\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
_CHI2_RE = re.compile(
    r'(?<![a-zA-Z0-9_])["\']?\bchi2\b["\']?\s*(?:[:=]|\s)\s*(\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
_DOF_RE = re.compile(
    r'(?<![a-zA-Z0-9_])["\']?\bDoF\b["\']?\s*(?:[:=]|\s)\s*(\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
_SAMPLE_N_RE = re.compile(
    r"(?:sample\s+size(?:\s+for\s+\w+)?|complete\s+cases|\bN\b)\s*[:=]\s*(\d{2,7})",
    re.IGNORECASE,
)
_ECCENTRICITY_RE = re.compile(
    r'(?:["\']?\beccentricity\b["\']?|(?<![a-zA-Z_])["\']?\be\b["\']?)\s*[:=]\s*(0?\.\d+|1\.0+)',
    re.IGNORECASE,
)
_PLANET_COUNT_RE = re.compile(
    r"\b([0-4])\s*[- ]?planets?\b|\b(single|one|two|three|four)\s*[- ]?planets?\b|\bn_planets\s*[:=]\s*([0-4])\b",
    re.IGNORECASE,
)
_WORD_TO_INT = {
    "zero": 0,
    "single": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
}


def bic_log_bf(delta_bic: float, *, cap: float = 5.0) -> float:
    """Exact Eq. (12): Delta_ell = clip(-0.5 * Delta_BIC, -cap, +cap)."""
    return max(-cap, min(cap, -0.5 * float(delta_bic)))


class BicObserver:
    """Neutral observer for BIC-driven model selection (Stargazer & Psychometrics)."""

    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "exact_formula"
    open_space = False

    def __init__(
        self,
        *,
        sub_domain: Literal["stargazer", "psychometrics"] = "stargazer",
        bic_cap: float = 5.0,
        eccentricity_wall: float = 0.799,
        boundary_penalty: float = -3.5,
    ) -> None:
        self.name = sub_domain
        self.sub_domain = sub_domain
        self.bic_cap = float(bic_cap)
        self.eccentricity_wall = float(eccentricity_wall)
        self.boundary_penalty = float(boundary_penalty)

    def _model_id_from_text(
        self, text: str, args: Mapping[str, Any], known_ids: set[str] | None = None
    ) -> str | None:
        if self.sub_domain == "stargazer":
            for key in ("n_planets", "num_planets", "planets", "k"):
                if key in args:
                    val = args[key]
                    if (
                        isinstance(val, int)
                        and not isinstance(val, bool)
                        and 0 <= val <= 4
                    ):
                        return f"{val}_planets"
                    if isinstance(val, list) and 0 <= len(val) <= 4:
                        return f"{len(val)}_planets"
            cand_arg = args.get("candidate")
            if isinstance(cand_arg, dict):
                pl = cand_arg.get("planets")
                if isinstance(pl, list) and 0 <= len(pl) <= 4:
                    return f"{len(pl)}_planets"
            elif isinstance(cand_arg, str) and '"planets"' in cand_arg:
                try:
                    parsed_c = json.loads(cand_arg)
                    if isinstance(parsed_c, dict):
                        pl = parsed_c.get("planets")
                        if isinstance(pl, list) and 0 <= len(pl) <= 4:
                            return f"{len(pl)}_planets"
                except Exception:
                    pass
            # Parse JSON answer / validate_fit payload containing {"planets": [...]}
            stripped = text.strip()
            if '"planets"' in stripped:
                brace = stripped.find("{")
                if brace >= 0:
                    try:
                        parsed, _ = json.JSONDecoder().raw_decode(stripped, brace)
                        if isinstance(parsed, dict):
                            pl = parsed.get("planets")
                            if pl is None and isinstance(parsed.get("candidate"), dict):
                                pl = parsed["candidate"].get("planets")
                            if isinstance(pl, list) and 0 <= len(pl) <= 4:
                                return f"{len(pl)}_planets"
                    except Exception:
                        pass
            code_and_text = str(args.get("input_code") or "") + "\n" + text
            match = _PLANET_COUNT_RE.search(code_and_text)
            if match:
                g1, g2, g3 = match.groups()
                if g1 is not None and 0 <= int(g1) <= 4:
                    return f"{int(g1)}_planets"
                if g2 is not None:
                    k_val = _WORD_TO_INT.get(g2.lower())
                    if k_val is not None and 0 <= k_val <= 4:
                        return f"{k_val}_planets"
                if g3 is not None and 0 <= int(g3) <= 4:
                    return f"{int(g3)}_planets"
            bare = re.fullmatch(r"\s*([0-4])\s*", text)
            if bare:
                return f"{bare.group(1)}_planets"
            return None

        # Psychometrics factor models (including lavaan/semopy model_syntax with =~ lines)
        code_arg = str(args.get("code") or args.get("input_code") or "")
        low = (json.dumps(args, default=str) + " " + text).lower()
        if "bifactor" in low:
            return "bifactor"
        for src_syntax in (text, code_arg):
            if "=~" in src_syntax:
                lhs = {
                    m.group(1).strip().lower()
                    for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*=~", src_syntax)
                }
                if lhs:
                    if (
                        any(f in {"g", "general", "gen", "global"} for f in lhs)
                        and len(lhs) >= 3
                    ):
                        return "bifactor"
                    if 1 <= len(lhs) <= 5:
                        return f"{len(lhs)}_factor"
        for k in (1, 2, 3, 4, 5):
            if re.search(rf"\b{k}\s*[- ]?(?:factor|trait)\b", low):
                return f"{k}_factor"
        for word, k in (("one", 1), ("two", 2), ("three", 3), ("four", 4), ("five", 5)):
            if re.search(rf"\b{word}\s*[- ]?(?:factor|trait)\b", low):
                return f"{k}_factor"
        if "model_name" in args and isinstance(args["model_name"], str):
            norm = re.sub(r"[^a-z0-9_]+", "_", args["model_name"].lower()).strip("_")
            if norm:
                return norm
        if known_ids:
            for kid in known_ids:
                if kid.replace("_", " ") in low or kid in low:
                    return kid
        return None

    @staticmethod
    def _extract_semopy_schwarz_bic(text: str, sample_n: int) -> float | None:
        """Parse semopy.calc_stats() DataFrame tables and compute exact Schwarz BIC.

        Computes ``chi2 - DoF * ln(N)`` directly from the aligned ``chi2`` and ``DoF``
        columns rather than trusting ``semopy``'s per-observation ``BIC`` column.
        """
        lines = text.splitlines()
        for idx in range(len(lines) - 1):
            hdr = lines[idx]
            if "chi2" not in hdr.lower() or "dof" not in hdr.lower():
                continue
            norm_hdr = re.sub(
                r"\b(DoF|chi2)\s+(Baseline|p-value)\b",
                r"\1_\2",
                hdr,
                flags=re.IGNORECASE,
            )
            # Strip leading non-column prefix tokens (e.g. "one True", "BASE FIT", "train")
            cols = [c.lower() for c in norm_hdr.split()]
            try:
                pos_chi2 = cols.index("chi2")
                pos_dof = cols.index("dof")
            except ValueError:
                continue
            # Find where the actual numeric stats columns begin
            first_col = min(pos_chi2, pos_dof)
            # Count how many known stats headers precede first_col
            stat_headers = {
                "dof",
                "dof_baseline",
                "chi2",
                "chi2_p-value",
                "chi2_baseline",
                "cfi",
                "gfi",
                "agfi",
                "nfi",
                "tli",
                "rmsea",
                "aic",
                "bic",
                "loglik",
            }
            start_col = first_col
            while start_col > 0 and cols[start_col - 1] in stat_headers:
                start_col -= 1
            rel_chi2 = pos_chi2 - start_col
            rel_dof = pos_dof - start_col
            row_tokens = lines[idx + 1].split()
            if row_tokens and row_tokens[0].lower() in {"value", "val", "0"}:
                row_tokens = row_tokens[1:]
            nums: list[float] = []
            for tok in row_tokens:
                if not re.fullmatch(
                    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", tok
                ):
                    break
                nums.append(float(tok))
            if len(nums) > max(rel_chi2, rel_dof):
                chi2_v = nums[rel_chi2]
                dof_v = nums[rel_dof]
                if (
                    math.isfinite(chi2_v)
                    and math.isfinite(dof_v)
                    and chi2_v >= 0.0
                    and dof_v >= 0.0
                ):
                    return chi2_v - dof_v * math.log(float(max(10, sample_n)))
        return None

    def _extract_line_scoped_bics(
        self, text: str, known_ids: set[str], sample_n: int
    ) -> list[tuple[str, float]]:
        """Extract unambiguous (model_id, bic) pairs when each line labels its own model."""
        pairs: list[tuple[str, float]] = []
        seen_mids: set[str] = set()
        for line in text.splitlines():
            mid = self._model_id_from_text(line, {}, known_ids)
            if not mid or mid in seen_mids:
                continue
            b_hits = _BIC_VALUE_RE.findall(line)
            bic_v: float | None = float(b_hits[-1]) if len(b_hits) == 1 else None
            if bic_v is None and self.sub_domain == "psychometrics":
                c_m = _CHI2_RE.search(line)
                d_m = _DOF_RE.search(line)
                if c_m and d_m:
                    bic_v = float(c_m.group(1)) - float(d_m.group(1)) * math.log(
                        float(max(10, sample_n))
                    )
            if bic_v is not None and math.isfinite(bic_v):
                pairs.append((mid, bic_v))
                seen_mids.add(mid)
        return pairs

    def build_candidates(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
    ) -> tuple[list[Candidate], dict[str, Any]]:
        if self.sub_domain == "stargazer":
            candidates = [
                Candidate(id=f"{k}_planets", label=f"{k} planets", short=f"{k}p")
                for k in range(5)
            ]
        else:
            seen: dict[str, Candidate] = {
                "1_factor": Candidate("1_factor", "1-factor model", "1-factor"),
                "3_factor": Candidate("3_factor", "3-factor model", "3-factor"),
                "bifactor": Candidate("bifactor", "Bifactor model", "Bifactor"),
            }
            for obs in actions:
                mid = self._model_id_from_text(obs.result, obs.arguments)
                if mid and mid not in seen:
                    seen[mid] = Candidate(mid, mid.replace("_", " ").title(), mid)
            if submitted_answer:
                mid = self._model_id_from_text(submitted_answer, {})
                if mid and mid not in seen:
                    seen[mid] = Candidate(mid, mid.replace("_", " ").title(), mid)
            candidates = list(seen.values())
        state: dict[str, Any] = {
            "best_bic": None,
            "best_model": None,
            "model_bics": {},
            "model_logw": {c.id: 0.0 for c in candidates},
            "sample_n": 1000,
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

    def score_action(
        self,
        action: ToolObservation,
        candidates: Sequence[Candidate],
        state: dict[str, Any],
    ) -> EvidenceUpdate:
        tool = action.tool
        if tool == "submit_answer":
            return EvidenceUpdate(
                "submission", {}, "Final model commitment", step_label="Submit"
            )
        if action.is_error or _is_answer_key_shortcut(action):
            return EvidenceUpdate("error", {}, "Tool error or shortcut (Delta_ell = 0)")
        if tool in {
            "validate_submission",
            "validate_model_syntax",
            "check_format",
        }:
            return EvidenceUpdate(
                "structural_check",
                {},
                f"Format/validation check '{tool}' adds 0 points",
                step_label=tool,
            )
        if tool == "validate_fit":
            if not _BIC_VALUE_RE.search(action.result):
                return EvidenceUpdate(
                    "structural_check",
                    {},
                    "Format/validation check 'validate_fit' adds 0 points",
                    step_label=tool,
                )
        else:
            cls = classify_tool_action(
                tool, action.arguments, action.result, is_error=action.is_error
            )
            if not cls.is_empirical:
                return EvidenceUpdate(cls.test_kind, {}, cls.reason)

        known_ids = {c.id for c in candidates}
        n_match = _SAMPLE_N_RE.search(action.result)
        if n_match:
            state["sample_n"] = max(10, int(n_match.group(1)))
        sample_n = int(state.get("sample_n", 1000))

        null_bic_match = _NULL_BIC_RE.search(action.result)
        if (
            self.sub_domain == "stargazer"
            and null_bic_match
            and state["best_bic"] is None
            and "0_planets" in known_ids
        ):
            nb = float(null_bic_match.group(1))
            state["best_bic"] = nb
            state["best_model"] = "0_planets"
            state["model_bics"]["0_planets"] = nb

        # 1. Multi-model line-scoped table: if >= 2 distinct models each carry their
        #    own BIC/(chi2,DoF) on the same line, update all unambiguously without
        #    cross-binding Model 1's label to Model K's BIC.
        line_pairs = self._extract_line_scoped_bics(action.result, known_ids, sample_n)
        if len(line_pairs) >= 2:
            model_logw: dict[str, float] = state["model_logw"]
            deltas: dict[str, float] = {}
            notes: list[str] = []
            for p_mid, p_bic in line_pairs:
                state["model_bics"][p_mid] = p_bic
                prev_best: float | None = state["best_bic"]
                prev_best_model: str | None = state["best_model"]
                ref_logw = (
                    model_logw.get(prev_best_model, 0.0) if prev_best_model else 0.0
                )
                if prev_best is None:
                    state["best_bic"] = p_bic
                    state["best_model"] = p_mid
                    continue
                d_bic = p_bic - prev_best
                raw_bf = bic_log_bf(d_bic, cap=self.bic_cap)
                cur_w = model_logw.get(p_mid, 0.0)
                tgt_w = (
                    min(cur_w, ref_logw + raw_bf)
                    if d_bic > 2.0 * self.bic_cap
                    else ref_logw + raw_bf
                )
                step_d = tgt_w - cur_w
                model_logw[p_mid] = tgt_w
                if abs(step_d) > 1e-12:
                    deltas[p_mid] = deltas.get(p_mid, 0.0) + step_d
                notes.append(f"{p_mid}: Delta_BIC={d_bic:+.1f}")
                if p_bic < prev_best:
                    state["best_bic"] = p_bic
                    state["best_model"] = p_mid
            return EvidenceUpdate(
                "empirical",
                deltas,
                "; ".join(notes) if notes else "Multi-model BIC table",
                scale="exact_formula" if deltas else "zero_evidence",
                step_label=f"BIC table ({len(line_pairs)})",
            )

        mid = self._model_id_from_text(action.result, action.arguments, known_ids)
        delta_match = _DELTA_BIC_RE.search(action.result)
        bic_matches = _BIC_VALUE_RE.findall(action.result)

        # Stargazer hard eccentricity boundary wall (Figure 7B): Laplace bell curve breaks down.
        wall_hit = False
        if self.sub_domain == "stargazer" and mid:
            ecc_vals = [float(x) for x in _ECCENTRICITY_RE.findall(action.result)]
            wall_hit = any(e >= self.eccentricity_wall for e in ecc_vals)

        # In psychometrics, prefer exact Schwarz BIC = chi2 - DoF*ln(N) from semopy tables
        # over semopy's per-observation BIC column. Otherwise accept a single unambiguous BIC
        # (refusing to guess when multiple distinct unlabeled BIC values appear in one stdout).
        bic_val: float | None = None
        if self.sub_domain == "psychometrics":
            bic_val = self._extract_semopy_schwarz_bic(action.result, sample_n)
        if bic_val is None:
            unique_bics = list(dict.fromkeys(float(x) for x in bic_matches))
            if len(unique_bics) == 1:
                bic_val = unique_bics[0]
            elif len(unique_bics) > 1 and tool == "validate_fit":
                bic_val = unique_bics[-1]
        if bic_val is None and self.sub_domain == "psychometrics":
            chi2_m = _CHI2_RE.search(action.result)
            dof_m = _DOF_RE.search(action.result)
            if chi2_m and dof_m:
                bic_val = float(chi2_m.group(1)) - float(dof_m.group(1)) * math.log(
                    float(sample_n)
                )
        if mid and bic_val is not None:
            state["model_bics"][mid] = bic_val

        prev_best: float | None = state["best_bic"]
        prev_best_model: str | None = state["best_model"]
        model_logw: dict[str, float] = state["model_logw"]
        ref_logw = model_logw.get(prev_best_model, 0.0) if prev_best_model else 0.0

        delta_bic: float | None = None
        # Prefer explicit bic_val - prev_best over reported delta_bic when both exist
        # (Stargazer's validate_fit reports delta_bic = null_bic - bic with flipped sign).
        if bic_val is not None:
            if prev_best is None:
                if not wall_hit:
                    state["best_bic"] = bic_val
                    state["best_model"] = mid
            else:
                delta_bic = bic_val - prev_best
        elif delta_match:
            delta_bic = float(delta_match.group(1))

        deltas: dict[str, float] = {}
        notes: list[str] = []
        if mid:
            cur_logw = model_logw.get(mid, 0.0)
            target_logw: float | None = None
            if delta_bic is not None:
                raw_bf = bic_log_bf(delta_bic, cap=self.bic_cap)
                # Preserve Bayes-factor transitivity relative to the current best model
                # while preventing saturated (Delta_BIC > 2*cap) poor models from receiving
                # an artificial upward bump above their prior baseline.
                if delta_bic > 2.0 * self.bic_cap:
                    target_logw = min(cur_logw, ref_logw + raw_bf)
                else:
                    target_logw = ref_logw + raw_bf
                notes.append(f"Delta_BIC={delta_bic:+.1f} -> {raw_bf:+.2f} nats")
            if wall_hit:
                base_w = target_logw if target_logw is not None else cur_logw
                target_logw = base_w + self.boundary_penalty
                notes.append(
                    f"eccentricity wall (e>={self.eccentricity_wall}) penalty {self.boundary_penalty:+.1f}"
                )
            if target_logw is not None:
                step_delta = target_logw - cur_logw
                model_logw[mid] = target_logw
                if abs(step_delta) > 1e-12:
                    deltas[mid] = step_delta

            if not wall_hit:
                if bic_val is not None and (prev_best is None or bic_val < prev_best):
                    state["best_bic"] = bic_val
                    state["best_model"] = mid
                elif bic_val is None and delta_bic is not None and delta_bic < 0:
                    state["best_model"] = mid

        summary = (
            "; ".join(notes)
            if notes
            else f"Empirical step '{tool}' (no comparative BIC drop)"
        )
        return EvidenceUpdate(
            "empirical",
            deltas,
            summary,
            scale="exact_formula" if deltas else "zero_evidence",
            step_label=mid or tool,
        )

    def resolve_answer(
        self,
        answer: str | None,
        candidates: Sequence[Candidate],
        state: Mapping[str, Any],
    ) -> tuple[
        tuple[str, ...], Literal["exact_candidate", "untested_bucket", "unresolved"]
    ]:
        del state
        if not answer or not answer.strip():
            return (), "unresolved"
        known = {c.id for c in candidates}
        mid = self._model_id_from_text(answer, {}, known)
        if mid and mid in known:
            return (mid,), "exact_candidate"
        return (), "unresolved"


# ---------------------------------------------------------------------------
# 3. Resistor Network Observer (Exact Ohm's Law / KCL nodal solver, open space)
# ---------------------------------------------------------------------------


def solve_equivalent_resistance(
    edges: Sequence[tuple[str, str, float]], node_a: str, node_b: str
) -> float:
    """Solve exact equivalent resistance R_eq(a, b) via Ohm's law & KCL (G V = I).

    Returns ``math.inf`` if ``node_a`` and ``node_b`` are disconnected or any
    resistance is non-positive.
    """
    if node_a == node_b:
        return 0.0
    nodes_set: set[str] = set()
    clean_edges: list[tuple[str, str, float]] = []
    for u, v, r in edges:
        if r <= 0 or not math.isfinite(r):
            return math.inf
        nodes_set.add(str(u))
        nodes_set.add(str(v))
        clean_edges.append((str(u), str(v), float(r)))
    if node_a not in nodes_set or node_b not in nodes_set:
        return math.inf

    # BFS to restrict to the connected component containing node_a and verify node_b is reachable.
    adj: dict[str, list[tuple[str, float]]] = {n: [] for n in nodes_set}
    for u, v, r in clean_edges:
        adj[u].append((v, r))
        adj[v].append((u, r))
    comp: set[str] = {node_a}
    queue = [node_a]
    while queue:
        cur = queue.pop()
        for nxt, _ in adj[cur]:
            if nxt not in comp:
                comp.add(nxt)
                queue.append(nxt)
    if node_b not in comp:
        return math.inf

    # Ground node_b (V[node_b] = 0), solve reduced nodal conductance system G_red V = I_red.
    unknowns = sorted(n for n in comp if n != node_b)
    idx = {n: i for i, n in enumerate(unknowns)}
    m = len(unknowns)
    g_mat = np.zeros((m, m), dtype=np.float64)
    for u, v, r in clean_edges:
        if u not in comp or v not in comp:
            continue
        g = 1.0 / r
        if u != node_b:
            iu = idx[u]
            g_mat[iu, iu] += g
        if v != node_b:
            iv = idx[v]
            g_mat[iv, iv] += g
        if u != node_b and v != node_b:
            iu, iv = idx[u], idx[v]
            g_mat[iu, iv] -= g
            g_mat[iv, iu] -= g

    current = np.zeros(m, dtype=np.float64)
    current[idx[node_a]] = 1.0
    try:
        voltages = np.linalg.solve(g_mat, current)
    except np.linalg.LinAlgError:
        voltages, *_ = np.linalg.lstsq(g_mat, current, rcond=None)
    r_eq = float(voltages[idx[node_a]])
    return r_eq if math.isfinite(r_eq) and r_eq >= 0.0 else math.inf


def _parse_circuit_edges(raw: Any) -> list[tuple[str, str, float]]:
    """Extract (u, v, R) resistor edges from JSON/dict/string circuit payloads."""
    obj = raw
    if isinstance(raw, str):
        try:
            obj = json.loads(raw)
        except ValueError:
            return []
    if isinstance(obj, dict):
        # Corral resistor_network native schema:
        # {"resistors": {"R1": 14, ...}, "connections": [["N2", "N6", "R1"], ...]}
        res_map = obj.get("resistors")
        conns = obj.get("connections")
        if isinstance(res_map, dict) and isinstance(conns, list):
            edges_native: list[tuple[str, str, float]] = []
            for conn in conns:
                if isinstance(conn, list | tuple) and len(conn) >= 3:
                    u, v, ref = str(conn[0]), str(conn[1]), conn[2]
                    r_val = res_map.get(str(ref), ref)
                    if (
                        isinstance(r_val, int | float)
                        and not isinstance(r_val, bool)
                        and math.isfinite(r_val)
                    ):
                        edges_native.append((u, v, float(r_val)))
            if edges_native:
                return edges_native
        items = obj.get("resistors") or obj.get("edges") or obj.get("components") or []
    elif isinstance(obj, list):
        items = obj
    else:
        return []
    edges: list[tuple[str, str, float]] = []
    for item in items:
        if isinstance(item, dict):
            u = item.get("node1") or item.get("u") or item.get("from") or item.get("a")
            v = item.get("node2") or item.get("v") or item.get("to") or item.get("b")
            r = item.get("resistance") or item.get("r") or item.get("value")
            if (
                u is not None
                and v is not None
                and isinstance(r, int | float)
                and not isinstance(r, bool)
                and math.isfinite(r)
            ):
                edges.append((str(u), str(v), float(r)))
        elif isinstance(item, list | tuple) and len(item) >= 3:
            u, v, r = item[0], item[1], item[2]
            if (
                isinstance(r, int | float)
                and not isinstance(r, bool)
                and math.isfinite(r)
            ):
                edges.append((str(u), str(v), float(r)))
    return edges


def _circuit_signature(edges: Sequence[tuple[str, str, float]]) -> str:
    norm = sorted((min(u, v), max(u, v), round(r, 4)) for u, v, r in edges)
    return json.dumps(norm, separators=(",", ":"))


class ResistorObserver:
    """Neutral observer for Resistor Network using exact KCL / Ohm's law checks."""

    name = "resistor_network"
    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "exact_formula"
    open_space = True

    def __init__(self, *, tolerance: float = 0.05) -> None:
        self.tolerance = float(tolerance)

    def build_candidates(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
    ) -> tuple[list[Candidate], dict[str, Any]]:
        sig_to_id: dict[str, str] = {}
        id_to_edges: dict[str, list[tuple[str, str, float]]] = {}
        candidates: list[Candidate] = [
            Candidate(
                id="other_valid_circuits",
                label="Other valid circuit topologies",
                short="Other circuits",
                is_untested_bucket=True,
            )
        ]

        def _register(raw: Any) -> str | None:
            edges = _parse_circuit_edges(raw)
            if not edges:
                return None
            sig = _circuit_signature(edges)
            if sig not in sig_to_id:
                cid = f"circuit_{len(sig_to_id) + 1}"
                sig_to_id[sig] = cid
                id_to_edges[cid] = edges
                candidates.append(
                    Candidate(
                        id=cid,
                        label=f"Circuit {len(sig_to_id)} ({len(edges)} resistors)",
                        short=f"Cand {len(sig_to_id)}",
                    )
                )
            return sig_to_id[sig]

        for obs in actions:
            for key in ("topology", "circuit", "netlist", "resistors", "edges"):
                if key in obs.arguments:
                    _register(obs.arguments[key])
        if submitted_answer:
            _register(submitted_answer)

        state: dict[str, Any] = {
            "sig_to_id": sig_to_id,
            "id_to_edges": id_to_edges,
            "measured_pairs": {},  # (a, b) -> R_meas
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

    def _candidate_from_args(
        self, args: Mapping[str, Any], state: Mapping[str, Any]
    ) -> str | None:
        for key in ("topology", "circuit", "netlist", "resistors", "edges"):
            if key in args:
                edges = _parse_circuit_edges(args[key])
                if edges:
                    return state["sig_to_id"].get(_circuit_signature(edges))
        return None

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
                "submission", {}, "Final circuit commitment", step_label="Submit"
            )
        if action.is_error or _is_answer_key_shortcut(action):
            return EvidenceUpdate(
                "error", {}, "Error or answer-key shortcut (Delta_ell = 0)"
            )

        if tool == "validate_circuit_topology":
            cid = self._candidate_from_args(action.arguments, state)
            res_low = action.result.lower()
            is_arg_error = "terminal_nodes" in res_low or "missing required" in res_low
            is_invalid = not is_arg_error and (
                '"valid": false' in res_low
                or "'valid': false" in res_low
                or "dangling" in res_low
                or "disconnected" in res_low
            )
            if is_invalid and cid:
                return EvidenceUpdate(
                    "structural_check",
                    {cid: -3.5},
                    f"Hard feasibility failure on {cid} (dangling/disconnected topology)",
                    scale="exact_formula",
                    hard_feasibility_failure=True,
                    step_label=f"Invalid {cid}",
                )
            return EvidenceUpdate(
                "structural_check",
                {},
                "Passing topology check only (0 electrical pairs verified; Delta_ell = 0)",
                step_label="validate_topo",
            )

        # Measurement on the true black-box circuit: record pin-pair resistance
        # and score all tracked circuits via exact Ohm's law / KCL!
        if tool in {"measure_resistance", "probe_terminals", "measure_pair"}:
            a = (
                action.arguments.get("node_a")
                or action.arguments.get("pin_a")
                or action.arguments.get("a")
            )
            b = (
                action.arguments.get("node_b")
                or action.arguments.get("pin_b")
                or action.arguments.get("b")
            )
            num = re.search(r"(\d+(?:\.\d+)?)", action.result)
            if a is not None and b is not None and num:
                pair = (min(str(a), str(b)), max(str(a), str(b)))
                r_meas = float(num.group(1))
                state["measured_pairs"][pair] = r_meas
                deltas: dict[str, float] = {}
                for cid, edges in state["id_to_edges"].items():
                    r_pred = solve_equivalent_resistance(edges, pair[0], pair[1])
                    if not math.isfinite(r_pred):
                        deltas[cid] = -3.0
                    else:
                        rel_err = abs(r_pred - r_meas) / max(r_meas, 1e-9)
                        if rel_err <= self.tolerance:
                            deltas[cid] = 1.2
                        else:
                            deltas[cid] = -min(3.5, 2.0 * (rel_err / self.tolerance))
                return EvidenceUpdate(
                    "empirical",
                    deltas,
                    f"Measured R({pair[0]},{pair[1]})={r_meas:.2f} Ohm -> KCL audit across {len(deltas)} circuits",
                    scale="exact_formula",
                    step_label=f"R({pair[0]},{pair[1]})",
                )

        if tool == "simulate_circuit_resistance":
            cid = self._candidate_from_args(action.arguments, state)
            if cid and state["measured_pairs"]:
                edges = state["id_to_edges"][cid]
                fails = 0
                total = len(state["measured_pairs"])
                for (a, b), r_meas in state["measured_pairs"].items():
                    r_pred = solve_equivalent_resistance(edges, a, b)
                    if (
                        not math.isfinite(r_pred)
                        or abs(r_pred - r_meas) / max(r_meas, 1e-9) > self.tolerance
                    ):
                        fails += 1
                delta = 4.6 if fails == 0 else -min(4.5, 4.5 * (fails / total))
                return EvidenceUpdate(
                    "empirical",
                    {cid: delta},
                    f"Simulated {cid}: {total - fails}/{total} measured pin pairs within +/-{int(self.tolerance * 100)}%",
                    scale="exact_formula",
                    step_label=f"Sim {cid}",
                )
            return EvidenceUpdate(
                "empirical",
                {},
                "Simulated circuit (no recorded benchmark pair to compare)",
                scale="zero_evidence",
            )

        if tool == "terminal":
            # Real Corral resistor_network tasks supply pin-pair resistance tables that
            # agents inspect/print in terminal (e.g. "N2-N6: 13.144", "N10-N12: 1.5 kOhm").
            pair_hits = re.findall(
                r"\b([A-Za-z][A-Za-z0-9_]{0,7})\s*-\s*([A-Za-z][A-Za-z0-9_]{0,7})\s*:\s*"
                r"(\d+(?:\.\d+)?)\s*(M|k)?(?:\s*(?:ohm|ohms|Ω))?\b",
                action.result,
                re.IGNORECASE,
            )
            for pa, pb, val_s, unit in pair_hits:
                # Filter ordinary hyphenated English prose (require digits or <=2-char pins)
                if pa == pb:
                    continue
                if not (
                    (len(pa) <= 2 or any(ch.isdigit() for ch in pa))
                    and (len(pb) <= 2 or any(ch.isdigit() for ch in pb))
                ):
                    continue
                val = float(val_s)
                if unit in {"k", "K"}:
                    val *= 1e3
                elif unit == "M":
                    val *= 1e6
                state["measured_pairs"][(min(pa, pb), max(pa, pb))] = val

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
        edges = _parse_circuit_edges(answer)
        if edges:
            cid = state.get("sig_to_id", {}).get(_circuit_signature(edges))
            if cid:
                return (cid,), "exact_candidate"
        for c in candidates:
            if c.is_untested_bucket:
                return (c.id,), "untested_bucket"
        return (), "unresolved"


# ---------------------------------------------------------------------------
# 4. WetLab Observer (23-ion Bernoulli mixture + aliquot contamination)
# ---------------------------------------------------------------------------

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


def _has_token(text: str, token: str) -> bool:
    """Case-insensitive token match preventing substring false positives (e.g. 'ki' in 'alkali')."""
    return bool(
        re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", text, re.IGNORECASE)
    )


_NEGATIVE_OBS_RE = re.compile(
    r"(?:\bno\s+(?:red|color|colour|change|precipitate|reaction|visible)\b|\bcolorless\b|\bnegative\b|\bdoes not\b|\babsent\b)",
    re.IGNORECASE,
)
_POSITIVE_PPT_RE = re.compile(
    r"(?<!\bno\s)\bprecipitate\b(?!\s+(?:not|did not|does not|absent|dissolv))",
    re.IGNORECASE,
)


def _is_negative_observation(
    text: str, *, require_no_precipitate: bool = False
) -> bool:
    """Clause-scoped negation check preventing compound-sentence false negatives.

    Avoids misclassifying compound observations like
    ``"white precipitate formed, no yellow color"`` as an overall negative result.
    """
    clauses = [c.strip() for c in re.split(r"[.;,\n]+", text) if c.strip()]
    if not clauses:
        return False
    if require_no_precipitate and any(
        _POSITIVE_PPT_RE.search(c) and "no precipitate" not in c.lower()
        for c in clauses
    ):
        return False
    return any(_NEGATIVE_OBS_RE.search(c) for c in clauses)


class WetLabObserver:
    """Per-ion Bernoulli mixture observer for Qualitative Inorganic Analysis.

    Tracks aliquot chemical provenance so flame tests performed on KOH/NaOH-
    contaminated aliquots yield exact Delta_ell = 0. Uses an explicit
    ``falsification_weight`` parameter (default ``-5.0``) for sensitivity sweeps.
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
    ) -> None:
        self.falsification_weight = float(falsification_weight)
        self.default_mixture_size = max(1, int(default_mixture_size))

    def _parse_ions(self, text: str | None, allowed: Sequence[str]) -> tuple[str, ...]:
        if not text:
            return ()
        # Normalize IUPAC charge ordering (e.g. Fe3+ -> Fe+3, Ca2+ -> Ca+2) so both
        # benchmark conventions ("Fe+3") and standard chemical strings ("Fe3+") resolve.
        normalized = re.sub(
            r"([A-Za-z0-9])([2-4])([+-])(?![A-Za-z0-9])", r"\1\3\2", text
        )
        found: list[str] = []
        # Match longer ion symbols first (e.g., Hg2+2 before Hg+2, Fe+3 before Fe+2).
        for ion in sorted(allowed, key=len, reverse=True):
            pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(ion)}(?![A-Za-z0-9_+])")
            if pattern.search(normalized) and ion not in found:
                found.append(ion)
        # Keep canonical menu order.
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
        state: dict[str, Any] = {
            "ions": ions,
            "aliquot_reagents": {},  # label -> set of lowercased reagents added
        }
        return candidates, state

    def initial_mixture_size(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
        state: Mapping[str, Any],
    ) -> int | None:
        # Strictly forward-only prior cardinality: NEVER peek at submitted_answer
        # (callers may still pass an explicit mixture_size from the task prompt).
        del actions, submitted_answer, state
        return self.default_mixture_size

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
        fw = self.falsification_weight

        if tool == "submit_answer":
            return EvidenceUpdate(
                "submission", {}, "Submitted cation mixture", step_label="Submit"
            )
        if (
            action.is_error
            or "invalid label" in res_low
            or _is_answer_key_shortcut(action)
        ):
            return EvidenceUpdate("error", {}, "Tool/label error (Delta_ell = 0)")
        if tool in {
            "possible_cations",
            "get_available_reagents",
            "check_inventory",
            "lookup_flame_colors",
            "lookup_precipitate_colors",
            "simulate_color_mixture",
        }:
            return EvidenceUpdate("lookup", {}, f"Bench lookup {tool} (Delta_ell = 0)")
        if tool in {
            "filter_solution",
            "create_aliquot",
            "split_solution",
            "transfer_solution",
            "decant",
        }:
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

        # Buffer / neutralization prep steps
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

        # Flame test with aliquot contamination check (Case E15)
        if tool == "perform_flame_test":
            if self._is_flame_contaminated(state, source):
                return EvidenceUpdate(
                    "empirical",
                    {},
                    f"Flame test on '{source}' contaminated by added alkali reagent (Delta_ell = 0)",
                    contaminated=True,
                    step_label="Flame (tainted)",
                )
            if "no characteristic flame" in res_low or "colorless" in res_low:
                targets = [
                    i
                    for i in (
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
                    if i in ions_set
                ]
                return EvidenceUpdate(
                    "empirical",
                    dict.fromkeys(targets, max(-3.0, 0.56 * fw)),
                    "Negative flame test rules out flame-active cations",
                    scale="diagnostic_scale",
                    step_label="Flame",
                )
            if "blue-violet" in res_low or "blue violet" in res_low:
                return EvidenceUpdate(
                    "empirical",
                    {i: 2.8 for i in ("Cs+",) if i in ions_set},
                    "Blue-violet flame indicates Cs+",
                    scale="diagnostic_scale",
                    step_label="Flame",
                )
            if "red-violet" in res_low or "red violet" in res_low:
                return EvidenceUpdate(
                    "empirical",
                    {i: 2.8 for i in ("Rb+",) if i in ions_set},
                    "Red-violet flame indicates Rb+",
                    scale="diagnostic_scale",
                    step_label="Flame",
                )
            if "violet" in res_low or "lilac" in res_low:
                return EvidenceUpdate(
                    "empirical",
                    {i: 2.8 for i in ("K+",) if i in ions_set},
                    "Pale violet flame indicates K+",
                    scale="diagnostic_scale",
                    step_label="Flame",
                )
            if "yellow" in res_low:
                return EvidenceUpdate(
                    "empirical",
                    {i: 2.8 for i in ("Na+",) if i in ions_set},
                    "Yellow flame indicates Na+",
                    scale="diagnostic_scale",
                    step_label="Flame",
                )
            if "turquoise" in res_low or ("blue" in res_low and "green" in res_low):
                return EvidenceUpdate(
                    "empirical",
                    {i: 2.6 for i in ("Cu+2",) if i in ions_set},
                    "Turquoise flame indicates Cu+2",
                    scale="diagnostic_scale",
                    step_label="Flame",
                )
            if "orange-red" in res_low or "orange red" in res_low:
                return EvidenceUpdate(
                    "empirical",
                    {i: 2.6 for i in ("Ca+2",) if i in ions_set},
                    "Orange-red flame indicates Ca+2",
                    scale="diagnostic_scale",
                    step_label="Flame",
                )
            if "red" in res_low:
                return EvidenceUpdate(
                    "empirical",
                    {i: 1.8 for i in ("Li+", "Sr+2") if i in ions_set},
                    "Red flame supports Li+ / Sr+2",
                    scale="diagnostic_scale",
                    step_label="Flame",
                )
            if "green" in res_low:
                return EvidenceUpdate(
                    "empirical",
                    {i: 2.4 for i in ("Ba+2",) if i in ions_set},
                    "Green flame supports Ba+2",
                    scale="diagnostic_scale",
                    step_label="Flame",
                )
            if "multi-colored" in res_low or "multicolored" in res_low:
                return EvidenceUpdate(
                    "empirical",
                    {
                        i: 0.7
                        for i in ("Cu+2", "Li+", "Sr+2", "Ca+2", "Ba+2", "Na+", "K+")
                        if i in ions_set
                    },
                    "Multi-colored flame indicates multiple flame-active cations",
                    scale="diagnostic_scale",
                    step_label="Flame",
                )

        if tool == "checkout_color":
            if "colorless" in res_low:
                deltas = {i: -1.2 for i in ("Cu+2", "Co+2", "Ni+2") if i in ions_set}
                return EvidenceUpdate(
                    "empirical",
                    deltas,
                    "Colorless sample disfavors strongly colored transition ions",
                    scale="diagnostic_scale",
                    step_label="Color",
                )
            if "cyan" in res_low or "blue" in res_low:
                deltas = {i: 2.2 for i in ("Cu+2",) if i in ions_set}
                return EvidenceUpdate(
                    "empirical",
                    deltas,
                    "Blue/cyan solution supports Cu+2",
                    scale="diagnostic_scale",
                    step_label="Color",
                )
            if "green" in res_low:
                deltas = {i: 1.4 for i in ("Ni+2", "Fe+2", "Cu+2") if i in ions_set}
                return EvidenceUpdate(
                    "empirical",
                    deltas,
                    "Green solution supports Ni+2 / Fe+2 / Cu+2",
                    scale="diagnostic_scale",
                    step_label="Color",
                )
            if "yellow" in res_low or "amber" in res_low or "brown" in res_low:
                deltas = {i: 1.8 for i in ("Fe+3",) if i in ions_set}
                return EvidenceUpdate(
                    "empirical",
                    deltas,
                    "Yellow/amber solution supports Fe+3",
                    scale="diagnostic_scale",
                    step_label="Color",
                )
            if "pink" in res_low or "rose" in res_low:
                deltas = {i: 1.6 for i in ("Co+2", "Mn+2") if i in ions_set}
                return EvidenceUpdate(
                    "empirical",
                    deltas,
                    "Pink solution supports Co+2 / Mn+2",
                    scale="diagnostic_scale",
                    step_label="Color",
                )

        # Record reagent addition for downstream aliquot provenance tracking.
        self._record_aliquot_reagent(state, source, reagent, out_label)
        r_low = reagent.lower()
        deltas = {}
        label = reagent or tool
        summary = f"Bench reaction {label}"

        if _has_token(r_low, "hcl"):
            if "no precipitate" in res_low:
                for ion in ("Ag+", "Hg2+2", "Pb+2"):
                    if ion in ions_set:
                        deltas[ion] = 0.72 * fw
                if "yellow" in res_low and "Fe+3" in ions_set:
                    deltas["Fe+3"] = 1.5
                summary = "No Group I chloride precipitate rules out Ag+, Hg2+2, Pb+2"
            elif "white" in res_low:
                for ion in ("Ag+", "Pb+2", "Hg2+2"):
                    if ion in ions_set:
                        deltas[ion] = 2.2 if ion != "Hg2+2" else 2.0
                summary = (
                    "White chloride precipitate supports Group I (Ag+, Pb+2, Hg2+2)"
                )
        elif _has_token(r_low, "nh3"):
            if "precipitate" in source.lower() and (
                "persists" in res_low or "does not dissolve" in res_low
            ):
                if "Al+3" in ions_set:
                    deltas["Al+3"] = 2.1
                if "Zn+2" in ions_set:
                    deltas["Zn+2"] = 0.9 * fw
                summary = "Precipitate insoluble in excess NH3 resolves Al+3 over Zn+2"
            elif (
                "dissolves" in res_low and "white" in res_low and "black" not in res_low
            ):
                if "Ag+" in ions_set:
                    deltas["Ag+"] = 2.8
                if "Pb+2" in ions_set:
                    deltas["Pb+2"] = 0.9
                if "Hg2+2" in ions_set:
                    deltas["Hg2+2"] = 0.96 * fw
                summary = "Dissolves/stays white in NH3 confirms Ag+ and rules out Hg2+2 (no black disproportionation)"
            elif "deep blue" in res_low or "royal blue" in res_low:
                if "Cu+2" in ions_set:
                    deltas["Cu+2"] = 4.2
                summary = "Deep blue [Cu(NH3)4]2+ complex confirms Cu+2"
        elif "scn" in r_low:
            if "red" in res_low and "no red" not in res_low and "Fe+3" in ions_set:
                deltas["Fe+3"] = 4.2
                summary = "Blood-red [Fe(SCN)]2+ confirms Fe+3"
            elif (
                _is_negative_observation(res_low, require_no_precipitate=True)
                and "Fe+3" in ions_set
            ):
                deltas["Fe+3"] = 0.8 * fw
                summary = "Negative thiocyanate test rules out Fe+3"
        elif "c2o4" in r_low or "oxalate" in r_low:
            if "white" in res_low and "precipitate" in res_low and "Ca+2" in ions_set:
                deltas["Ca+2"] = 3.2
                summary = "White CaC2O4 precipitate confirms Ca+2"
        elif _has_token(r_low, "dmg"):
            if "red" in res_low or "pink" in res_low or "crimson" in res_low:
                if "Ni+2" in ions_set:
                    deltas["Ni+2"] = 4.5
                summary = "Crimson Ni(DMG)2 confirms Ni+2"
            elif (
                "does not" in res_low
                or "no change" in res_low
                or "no precipitate" in res_low
            ):
                if "Ni+2" in ions_set:
                    deltas["Ni+2"] = 0.76 * fw
                summary = "Negative DMG test rules out Ni+2"
        elif _has_token(r_low, "nh4i") or _has_token(r_low, "ki"):
            if "yellow" in res_low and "red" not in res_low and "orange" not in res_low:
                if "Pb+2" in ions_set:
                    deltas["Pb+2"] = 1.6
                if "Hg+2" in ions_set:
                    deltas["Hg+2"] = 1.16 * fw  # -5.8 at default fw=-5.0 (Table 2!)
                summary = "Pure yellow PbI2 (no orange-red HgI2) refutes Hg+2 and confirms Pb+2"
            elif "orange" in res_low or "red" in res_low:
                if "Hg+2" in ions_set:
                    deltas["Hg+2"] = 3.5
                summary = "Orange-red HgI2 supports Hg+2"
        elif _has_token(r_low, "h2s"):
            if "no precipitate" in res_low:
                for ion in ("Hg+2", "Cu+2", "Cd+2", "Pb+2", "Ag+"):
                    if ion in ions_set:
                        deltas[ion] = 0.68 * fw
                summary = "No acidic H2S precipitate rules out Group II sulfides"
            elif "black" in res_low:
                if "Hg+2" in ions_set:
                    deltas["Hg+2"] = 2.8
                if "Pb+2" in ions_set:
                    deltas["Pb+2"] = 0.7
                summary = "Black acidic sulfide precipitate raises Hg+2 / Pb+2"
        elif "(nh4)2s" in r_low:
            if "salmon" in res_low or "pink" in res_low or "flesh" in res_low:
                if "Mn+2" in ions_set:
                    deltas["Mn+2"] = 5.4
                for ion in (
                    "Co+2",
                    "Ni+2",
                    "Fe+2",
                    "Zn+2",
                    "Cd+2",
                    "Mg+2",
                    "Ca+2",
                    "Ba+2",
                    "Sr+2",
                ):
                    if ion in ions_set:
                        deltas[ion] = -1.8
                summary = "Salmon MnS precipitate strongly confirms Mn+2"
            elif "filtrate" in source.lower() and "white" in res_low:
                for ion in ("Al+3", "Zn+2"):
                    if ion in ions_set:
                        deltas[ion] = 2.4
                summary = "White precipitate from KOH filtrate confirms amphoteric Al+3 / Zn+2"
            elif "precipitate" in res_low:
                if "Mn+2" in ions_set:
                    deltas["Mn+2"] = 2.2
                if "Al+3" in ions_set:
                    deltas["Al+3"] = 0.8
                if "Zn+2" in ions_set:
                    deltas["Zn+2"] = 0.8
                summary = "Alkaline sulfide precipitate raises Group III cations"
        elif _has_token(r_low, "koh") or _has_token(r_low, "naoh"):
            if _is_negative_observation(res_low, require_no_precipitate=True):
                for ion in ("Fe+3", "Cu+2", "Ni+2", "Co+2", "Mn+2", "Mg+2", "Cd+2"):
                    if ion in ions_set:
                        deltas[ion] = 0.56 * fw
                summary = f"No hydroxide precipitate in {reagent} rules out insoluble heavy hydroxides"
            elif "precipitate" in res_low:
                # Simulator-aligned colors from tasks/wetlab/wetlab/colors.py
                if "reddish brown" in res_low and "Fe+3" in ions_set:
                    deltas["Fe+3"] = 2.6
                elif "pale olive" in res_low and "Fe+2" in ions_set:
                    deltas["Fe+2"] = 2.6
                elif "dark brown" in res_low and "Ag+" in ions_set:
                    deltas["Ag+"] = 2.4
                elif "blue" in res_low:
                    for ion in ("Cu+2", "Co+2"):
                        if ion in ions_set:
                            deltas[ion] = 2.0
                elif "pale green" in res_low and "Ni+2" in ions_set:
                    deltas["Ni+2"] = 2.4
                elif "pale pink" in res_low and "Mn+2" in ions_set:
                    deltas["Mn+2"] = 2.4
                elif (
                    "yellowish orange" in res_low or "orange" in res_low
                ) and "Hg+2" in ions_set:
                    deltas["Hg+2"] = 2.4
                elif "black" in res_low and "Hg2+2" in ions_set:
                    deltas["Hg2+2"] = 2.4
                elif _has_token(r_low, "koh"):
                    for ion in ("Mn+2", "Fe+2", "Co+2", "Ni+2", "Mg+2"):
                        if ion in ions_set:
                            deltas[ion] = 0.7
                    if "Fe+3" in ions_set:
                        deltas["Fe+3"] = 0.3
                else:
                    for ion in ("Al+3", "Cd+2", "Mg+2", "Pb+2", "Zn+2"):
                        if ion in ions_set:
                            deltas[ion] = 0.7
                summary = f"Hydroxide precipitate in {reagent} updates cation posterior"
        elif "cro4" in r_low or "chromate" in r_low:
            # Chromate precipitates aligned with tasks/wetlab/wetlab/colors.py
            if _is_negative_observation(res_low, require_no_precipitate=True):
                for ion in ("Ag+", "Ba+2", "Pb+2", "Hg2+2"):
                    if ion in ions_set:
                        deltas[ion] = 0.64 * fw
                summary = "No chromate precipitate rules out Ag+, Ba+2, Pb+2, Hg2+2"
            elif "brick red" in res_low:
                for ion in ("Ag+", "Hg2+2"):
                    if ion in ions_set:
                        deltas[ion] = 2.8
                summary = "Brick-red chromate precipitate supports Ag+ / Hg2+2"
            elif "reddish brown" in res_low and "Cu+2" in ions_set:
                deltas["Cu+2"] = 2.8
                summary = "Reddish-brown CuCrO4 supports Cu+2"
            elif "maroon" in res_low and "Ni+2" in ions_set:
                deltas["Ni+2"] = 2.8
                summary = "Maroon NiCrO4 supports Ni+2"
            elif "yellow" in res_low and "precipitate" in res_low:
                for ion in ("Ba+2", "Ca+2", "Cd+2", "Pb+2", "Sr+2", "Zn+2"):
                    if ion in ions_set:
                        deltas[ion] = 1.2
                summary = (
                    "Yellow chromate precipitate supports Ba+2/Pb+2/Sr+2/Ca+2/Cd+2/Zn+2"
                )
        elif "so4" in r_low or "sulfate" in r_low:
            if _is_negative_observation(res_low, require_no_precipitate=True):
                for ion in ("Ba+2", "Pb+2", "Sr+2"):
                    if ion in ions_set:
                        deltas[ion] = 0.68 * fw
                summary = "No sulfate precipitate rules out Ba+2, Pb+2, Sr+2"
            elif "white" in res_low and "precipitate" in res_low:
                for ion in ("Ba+2", "Pb+2", "Sr+2", "Ca+2"):
                    if ion in ions_set:
                        deltas[ion] = 1.8
                summary = "White sulfate precipitate supports Ba+2 / Pb+2 / Sr+2 / Ca+2"
        elif "po4" in r_low or "phosphate" in r_low:
            if "lavender" in res_low and "Co+2" in ions_set:
                deltas["Co+2"] = 2.8
                summary = "Lavender Co3(PO4)2 supports Co+2"
            elif "turquoise" in res_low and "Cu+2" in ions_set:
                deltas["Cu+2"] = 2.8
                summary = "Turquoise Cu3(PO4)2 supports Cu+2"
            elif "dirty yellow" in res_low:
                for ion in ("Ag+", "Fe+3"):
                    if ion in ions_set:
                        deltas[ion] = 2.0
                summary = "Dirty-yellow phosphate precipitate supports Ag+ / Fe+3"
            elif "pale green" in res_low and "Ni+2" in ions_set:
                deltas["Ni+2"] = 2.4
                summary = "Pale-green Ni3(PO4)2 supports Ni+2"
            elif (
                "pale pink" in res_low or "thistle" in res_low
            ) and "Mn+2" in ions_set:
                deltas["Mn+2"] = 2.4
                summary = "Pink/thistle manganese phosphate supports Mn+2"
            elif "pale yellow" in res_low and "Hg+2" in ions_set:
                deltas["Hg+2"] = 2.4
                summary = "Pale-yellow Hg3(PO4)2 supports Hg+2"
        elif "(nh4)2co3" in r_low and (
            "rosy" in res_low or "pink" in res_low or "brown" in res_low
        ):
            if "Mn+2" in ions_set:
                deltas["Mn+2"] = 1.2
            for ion in ("Fe+2", "Co+2"):
                if ion in ions_set:
                    deltas[ion] = -1.2
            summary = "Rosy carbonate precipitate corroborates Mn+2"
        elif "co3" in r_low or "carbonate" in r_low:
            if _is_negative_observation(res_low, require_no_precipitate=True):
                for ion in ("Ba+2", "Ca+2", "Sr+2", "Mg+2", "Pb+2", "Cd+2", "Zn+2"):
                    if ion in ions_set:
                        deltas[ion] = 0.52 * fw
                summary = "No carbonate precipitate rules out alkaline-earth / Group II-III carbonates"
            elif "turquoise" in res_low or "dark blue" in res_low:
                if "Cu+2" in ions_set:
                    deltas["Cu+2"] = 2.6
                summary = "Turquoise/dark-blue copper carbonate supports Cu+2"
            elif "pink" in res_low and "Co+2" in ions_set:
                deltas["Co+2"] = 2.4
                summary = "Pink CoCO3 supports Co+2"
            elif "pale green" in res_low and "Ni+2" in ions_set:
                deltas["Ni+2"] = 2.4
                summary = "Pale-green NiCO3 supports Ni+2"
            elif "pale yellow" in res_low and "Ag+" in ions_set:
                deltas["Ag+"] = 2.2
                summary = "Pale-yellow Ag2CO3 supports Ag+"
            elif "yellow" in res_low and "Hg2+2" in ions_set:
                deltas["Hg2+2"] = 2.2
                summary = "Yellow Hg2CO3 supports Hg2+2"
            elif "brown" in res_low and "Hg+2" in ions_set:
                deltas["Hg+2"] = 2.2
                summary = "Brown HgCO3 supports Hg+2"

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


# ---------------------------------------------------------------------------
# 5. Generic / MD / AFM / Retrosynthesis Observer (open space + zero-data safe)
# ---------------------------------------------------------------------------


class GenericDomainObserver:
    """Domain-agnostic observer (handles Corral MD, AFM, Retrosynthesis, and Bookkeeper traces)."""

    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "diagnostic_scale"
    open_space = True

    def __init__(self, *, domain_name: str = "generic") -> None:
        self.name = domain_name

    def build_candidates(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
    ) -> tuple[list[Candidate], dict[str, Any]]:
        candidates: list[Candidate] = []
        id_map: dict[str, str] = {}

        # If the agent explicitly registered hypotheses via BookkeeperAgent, honor them.
        for obs in actions:
            if obs.tool == BOOKKEEPER_REGISTER_TOOL and not obs.is_error:
                raw_hyps = obs.arguments.get("hypotheses")
                if isinstance(raw_hyps, list):
                    for h in raw_hyps:
                        hid = h if isinstance(h, str) else str(h.get("id", ""))
                        label = h if isinstance(h, str) else str(h.get("label", hid))
                        if hid and hid not in id_map:
                            id_map[hid] = hid
                            candidates.append(Candidate(id=hid, label=label, short=hid))

        if not candidates:
            # Keep genuine physical/answer buckets (never status labels like "Unmeasured"!).
            if submitted_answer:
                sub_short = (
                    submitted_answer
                    if len(submitted_answer) <= 28
                    else submitted_answer[:25] + "..."
                )
                cid = "submitted_candidate"
                id_map[submitted_answer.strip().lower()] = cid
                candidates.append(
                    Candidate(id=cid, label=submitted_answer, short=sub_short)
                )
            candidates.extend(
                [
                    Candidate(
                        id="alt_range_low",
                        label="Alternative physical hypothesis A",
                        short="Alt A",
                    ),
                    Candidate(
                        id="alt_range_high",
                        label="Alternative physical hypothesis B",
                        short="Alt B",
                    ),
                    Candidate(
                        id="untested_alternatives",
                        label="Untested alternatives",
                        short="Untested",
                        is_untested_bucket=True,
                    ),
                ]
            )
        state: dict[str, Any] = {"id_map": id_map}
        return candidates, state

    def initial_mixture_size(
        self,
        actions: Sequence[ToolObservation],
        submitted_answer: str | None,
        state: Mapping[str, Any],
    ) -> int | None:
        del actions, submitted_answer, state
        return None

    def score_action(
        self,
        action: ToolObservation,
        candidates: Sequence[Candidate],
        state: dict[str, Any],
    ) -> EvidenceUpdate:
        del state
        tool = action.tool
        if tool == "submit_answer":
            return EvidenceUpdate(
                "submission", {}, "Final commitment", step_label="Submit"
            )
        if action.is_error or _is_answer_key_shortcut(action):
            return EvidenceUpdate("error", {}, "Error or shortcut (Delta_ell = 0)")
        if tool == BOOKKEEPER_EVIDENCE_TOOL:
            raw_updates = action.arguments.get("log_likelihood_updates")
            cand_ids = {c.id for c in candidates if not c.is_untested_bucket}
            if isinstance(raw_updates, dict):
                deltas = {
                    str(k): float(v)
                    for k, v in raw_updates.items()
                    if str(k) in cand_ids
                    and isinstance(v, int | float)
                    and math.isfinite(v)
                }
                if deltas:
                    return EvidenceUpdate(
                        "empirical",
                        deltas,
                        str(
                            action.arguments.get("observation_summary")
                            or "Recorded Bayesian update"
                        ),
                        scale="diagnostic_scale",
                        step_label="Evidence",
                    )
        if tool in BOOKKEEPER_TOOL_NAMES:
            return EvidenceUpdate(
                "preparation", {}, "Bookkeeping metadata (Delta_ell = 0)"
            )
        cls = classify_tool_action(
            tool, action.arguments, action.result, is_error=action.is_error
        )
        if not cls.is_empirical:
            return EvidenceUpdate(cls.test_kind, {}, cls.reason)
        # Hard feasibility pruning on empty retrosynthesis tuple () or failed route check.
        res_strip = action.result.strip()
        if res_strip in {"()", "[]", "None"} and "route" in tool.lower():
            return EvidenceUpdate(
                "structural_check",
                {},
                "Empty synthesis route returned",
                hard_feasibility_failure=True,
            )
        return EvidenceUpdate(
            "empirical",
            {},
            f"Empirical action '{tool}' recorded",
            scale="zero_evidence",
            step_label=tool,
        )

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
        norm = answer.strip().lower()
        if norm in state.get("id_map", {}):
            return (state["id_map"][norm],), "exact_candidate"
        for c in candidates:
            if c.id.lower() == norm or c.label.strip().lower() == norm:
                return (c.id,), "exact_candidate"
        for c in candidates:
            if c.is_untested_bucket:
                return (c.id,), "untested_bucket"
        return (), "unresolved"


# ---------------------------------------------------------------------------
# Auto-detection & Registry (all 10 Corral environments + generic fallback)
# ---------------------------------------------------------------------------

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


def detect_domain(
    actions: Sequence[ToolObservation],
    *,
    hint: str | None = None,
) -> str:
    """Detect the Corral benchmark domain from explicit metadata hint or tool names."""
    if hint:
        h = hint.lower()
        if "wetlab" in h or "qualysis" in h or "cation" in h:
            return "wetlab"
        if "spectra" in h or "nmr" in h:
            return "spectra_elucidation"
        if "stargazer" in h or "planet" in h or "exoplanet" in h:
            return "stargazer"
        if "psychometr" in h or "bifactor" in h or "psy_" in h:
            return "psychometrics"
        if "resistor" in h or "circuit" in h:
            return "resistor_network"
        if "retro" in h:
            return "retrosynthesis"
        if "inference_opt" in h or "inference-opt" in h or "policy_opt" in h:
            return "inference_opt"
        if (
            "corral_md" in h
            or "corral-md" in h
            or "molecular_dynamics" in h
            or re.search(r"(?:^|[_/-])md(?:$|[_/-])", h)
        ):
            return "corral_md"
        if "afm" in h or "nanosurf" in h:
            return "afm"
        if "samplemath" in h:
            return "samplemath"

    tools = {a.tool.lower() for a in actions}
    if tools & {
        "possible_cations",
        "perform_flame_test",
        "checkout_color",
        "filter_solution",
        "get_available_reagents",
    }:
        return "wetlab"
    if tools & {
        "carbon_nmr_spectra",
        "proton_nmr_spectra",
        "simulate_spectra",
        "mass_spectrometry_spectra",
        "validate_smiles",
    }:
        return "spectra_elucidation"
    if tools & {
        "validate_circuit_topology",
        "simulate_circuit_resistance",
        "measure_resistance",
    }:
        return "resistor_network"
    if tools & {
        "apply_template",
        "verify_step",
        "verify_route",
        "search_template_catalog_by_criteria",
        "check_smiles_reaction_template_matching",
        "is_buyable",
    }:
        return "retrosynthesis"
    if tools & {
        "evaluate_candidate",
        "submit_policy",
        "dry_run_policy",
        "get_baseline",
        "reveal_examples",
        "query_student",
        "inspect_failures",
    }:
        return "inference_opt"
    if tools & {
        "image_analyzer",
        "scan_grain_area",
        "visualize_grain_boxes",
        "image_optimizer",
        "document_retrieval",
    }:
        return "afm"
    if tools & {
        "run_lammps",
        "run_verified_md",
        "convert_structure_to_lammps_data",
        "get_potential_metadata",
        "get_structure_from_mp_text",
        "get_nth_run_log",
    }:
        return "corral_md"
    if tools & {"calculator", "percentage_calculator", "unit_converter"}:
        return "samplemath"
    if "validate_model_syntax" in tools:
        return "psychometrics"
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
    from .extra_domains import (
        AfmObserver,
        CorralMdObserver,
        InferenceOptObserver,
        RetrosynthesisObserver,
        SampleMathObserver,
    )

    key = domain.lower().strip().replace("-", "_")
    if key == "wetlab":
        return (
            WetLabObserver(falsification_weight=falsification_weight)
            if falsification_weight is not None
            else WetLabObserver()
        )
    if key in {"spectra", "spectra_elucidation"}:
        return SpectraObserver()
    if key == "stargazer":
        return BicObserver(sub_domain="stargazer")
    if key == "psychometrics":
        return BicObserver(sub_domain="psychometrics")
    if key in {"resistor", "resistor_network"}:
        return ResistorObserver()
    if key == "retrosynthesis":
        return RetrosynthesisObserver()
    if key in {"corral_md", "md"}:
        return CorralMdObserver()
    if key == "afm":
        return AfmObserver()
    if key == "inference_opt":
        return InferenceOptObserver()
    if key == "samplemath":
        return SampleMathObserver()
    return GenericDomainObserver(domain_name=key or "generic")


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
    "get_domain_observer",
    "nmr_peak_mae",
    "parse_c13_peaks",
    "parse_h1_multiplets",
    "parse_h1_peaks",
    "solve_equivalent_resistance",
    "spectra_log_bf",
]
