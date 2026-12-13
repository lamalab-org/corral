"""Zero-dependency Bayesian and spectroscopic math core shared by Corral and Corral Replay.

This module intentionally imports ONLY the Python standard library so it can be
imported directly by ``corral`` or reused verbatim by lightweight static-site
builders such as ``lamalab-org/corral-replay`` without pulling in numpy, scipy,
or benchmark dependencies.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# ---------------------------------------------------------------------------
# 1. Exact Bayesian posterior & entropy algebra
# ---------------------------------------------------------------------------


def softmax_log_weights(log_weights: Sequence[float]) -> list[float]:
    """Numerically stable categorical softmax posterior (exact sum = 1.0)."""
    if not log_weights:
        return []
    top = max(log_weights)
    exps = [math.exp(w - top) for w in log_weights]
    total = sum(exps) or 1.0
    return [v / total for v in exps]


def bernoulli_log_odds(log_odds: Sequence[float]) -> list[float]:
    """Numerically stable per-candidate Bernoulli sigmoid posterior."""
    out: list[float] = []
    for lo in log_odds:
        if lo >= 0.0:
            out.append(1.0 / (1.0 + math.exp(-lo)))
        else:
            e = math.exp(lo)
            out.append(e / (1.0 + e))
    return out


def entropy_bits(probs: Sequence[float], *, multi: bool = False) -> float:
    """Shannon entropy in bits (categorical sum or independent Bernoulli sum)."""
    if multi:
        ent = 0.0
        for p in probs:
            if 1e-12 < p < 1.0 - 1e-12:
                ent -= p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)
        return max(0.0, ent)
    return max(0.0, -sum(p * math.log2(p) for p in probs if p > 1e-12))


def bic_log_bf(delta_bic: float, *, cap: float = 5.0) -> float:
    """Schwarz Laplace approximation log Bayes factor: ``clip(-0.5 * Delta_BIC, ±cap)``."""
    raw = -0.5 * float(delta_bic)
    return max(-cap, min(cap, raw))


def beta_binomial_log_bf(
    accuracy: float,
    baseline: float,
    n_items: int = 30,
    *,
    alpha: float = 1.0,
    beta_prior: float = 1.0,
    cap: float = 5.0,
) -> float:
    """Exact conjugate Beta-Binomial marginal log Bayes factor vs. baseline rate ``p0``.

    Integrates over ``p ~ Beta(alpha, beta_prior)`` rather than plugging in the
    MLE ``p_hat = k / n``, naturally applying an Occam penalty for small ``n``::

        log BF = lgamma(k + a) + lgamma(n - k + b) - lgamma(n + a + b)
                 - [lgamma(a) + lgamma(b) - lgamma(a + b)]
                 - [k * ln(p0) + (n - k) * ln(1 - p0)]

    Signed by ``sign(accuracy - baseline)`` so policies below baseline receive
    negative evidence while policies above baseline receive positive evidence,
    clipped to ``[-cap, +cap]`` nats.
    """
    n = max(1, int(n_items))
    diff = float(accuracy) - float(baseline)
    if abs(diff) < 1e-12:
        return 0.0
    eps = 0.5 / n
    p0 = min(1.0 - eps, max(eps, float(baseline)))
    k = max(0.0, min(float(n), round(float(accuracy) * n)))
    log_marg = (
        math.lgamma(k + alpha)
        + math.lgamma(n - k + beta_prior)
        - math.lgamma(n + alpha + beta_prior)
        - (
            math.lgamma(alpha)
            + math.lgamma(beta_prior)
            - math.lgamma(alpha + beta_prior)
        )
    )
    log_null = k * math.log(p0) + (n - k) * math.log(1.0 - p0)
    # Marginal BF can be slightly < 0 when diff is tiny (Occam favors null p0);
    # only grant positive credit when marginal evidence actually beats the null.
    log_bf = log_marg - log_null
    signed = max(0.0, log_bf) if diff > 0.0 else -max(0.0, log_bf)
    return max(-cap, min(cap, signed))


def inference_opt_log_bf(
    accuracy: float,
    baseline: float,
    n_items: int = 30,
    *,
    cap: float = 5.0,
) -> float:
    """Plug-in signed binomial log-likelihood ratio (legacy comparison helper)."""
    n = max(1, int(n_items))
    eps = 0.5 / n
    p_hat = min(1.0 - eps, max(eps, float(accuracy)))
    p0 = min(1.0 - eps, max(eps, float(baseline)))
    diff = float(accuracy) - float(baseline)
    if abs(diff) < 1e-12:
        return 0.0
    k = max(0.0, min(float(n), float(accuracy) * n))
    llr = k * math.log(p_hat / p0) + (n - k) * math.log((1.0 - p_hat) / (1.0 - p0))
    signed = llr if diff > 0.0 else -llr
    return max(-cap, min(cap, signed))


# ---------------------------------------------------------------------------
# 2. DP4-style Student-t NMR spectroscopy likelihood & parsers
# ---------------------------------------------------------------------------

_NON_NMR_VALUE_RE = re.compile(
    r"(?:\bJ\s*=\s*[0-9.,\s]+(?:Hz)?|\b(?:MW|m/z|mass|temp(?:erature)?|freq(?:uency)?)\s*[:=]\s*[-+]?\d+(?:\.\d+)?|\b\d+(?:\.\d+)?\s*(?:MHz|Hz|K|Da|g/mol)\b)",
    re.IGNORECASE,
)
_H1_MULTIPLET_RE = re.compile(r"(\d+(?:\.\d+)?)\s*\(([^)]+)\)")
_H1_PROTON_COUNT_RE = re.compile(r"(\d+)\s*H\b")
_H1_MULT_TOKEN_RE = re.compile(
    r"^(?:br\s*[sdtqm]|[sdtqpm]{1,5}|sept|quint|oct|nonet)$", re.IGNORECASE
)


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
    cleaned = _NON_NMR_VALUE_RE.sub(" ", text)
    nums = [
        float(x)
        for x in re.findall(r"(?<![A-Za-z0-9_.])(\d{1,3}\.\d+)", cleaned)
        if 0.0 <= float(x) <= 240.0
    ]
    return sorted(nums, reverse=True)


def _canonical_multiplicity(raw: str) -> str:
    """Normalize NMR splitting tags so permutation-equivalent trees match (qdd == ddq)."""
    tok = re.sub(r"\s+", "", raw.strip().lower())
    if not tok or tok == "m" or tok.startswith("br"):
        return tok
    if all(ch in "dtqp" for ch in tok):
        return "".join(sorted(tok))
    return tok


def parse_h1_multiplets(text: str) -> list[H1Multiplet]:
    """Parse 1H NMR multiplets (shift, canonical multiplicity, proton integration)."""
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
    cost_fn: list[list[float]],
) -> list[tuple[int, int]]:
    """Minimum-cost order-preserving injective matching via O(m * n) dynamic programming."""
    if short_len == 0 or long_len == 0:
        return []
    inf = float("inf")
    dp = [[inf] * (long_len + 1) for _ in range(short_len + 1)]
    take = [[False] * (long_len + 1) for _ in range(short_len + 1)]
    for j in range(long_len + 1):
        dp[0][j] = 0.0
    for i in range(1, short_len + 1):
        for j in range(i, long_len + 1):
            skip_cost = dp[i][j - 1]
            match_cost = dp[i - 1][j - 1] + cost_fn[i - 1][j - 1]
            if match_cost <= skip_cost:
                dp[i][j] = match_cost
                take[i][j] = True
            else:
                dp[i][j] = skip_cost
    pairs: list[tuple[int, int]] = []
    i, j = short_len, long_len
    while i > 0 and j > 0:
        if take[i][j]:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def _student_t_drop(residual: float, sigma: float, df: float) -> float:
    """Negative Student-t log-density drop relative to zero residual (nats)."""
    z = residual / sigma
    return 0.5 * (df + 1.0) * math.log1p((z * z) / df)


def nmr_peak_mae(
    exp_peaks: Sequence[float],
    sim_peaks: Sequence[float],
    *,
    unmatched_penalty_ppm: float = 2.5,
) -> float | None:
    """Order-preserving 1D DP mean absolute shift error (ppm) between sorted peak lists.

    Adds ``unmatched_penalty_ppm`` for each unmatched peak when peak counts differ
    so incomplete spectra can never score an exact ``0.0`` MAE match.
    """
    if not exp_peaks or not sim_peaks:
        return None
    a = sorted((float(x) for x in exp_peaks), reverse=True)
    b = sorted((float(x) for x in sim_peaks), reverse=True)
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    costs = [[abs(x - y) for y in long] for x in short]
    pairs = _optimal_1d_injective_pairs(len(short), len(long), costs)
    matched_cost = sum(abs(short[i] - long[j]) for i, j in pairs)
    unmatched = len(long) - len(short)
    return (matched_cost + unmatched * max(0.0, float(unmatched_penalty_ppm))) / len(
        long
    )


def _score_c13_block(
    exp_c13: Sequence[float],
    sim_c13: Sequence[float],
    sigma_c13: float,
    df: float,
    unmatched_c13_nats: float,
) -> tuple[float | None, float | None, int, float]:
    if not exp_c13 or not sim_c13:
        return None, None, 0, 0.0
    short_c, long_c = (
        (sorted(exp_c13), sorted(sim_c13))
        if len(exp_c13) <= len(sim_c13)
        else (sorted(sim_c13), sorted(exp_c13))
    )
    costs = [
        [_student_t_drop(abs(a - b), sigma_c13, df) for b in long_c] for a in short_c
    ]
    pairs = _optimal_1d_injective_pairs(len(short_c), len(long_c), costs)
    residuals = [abs(short_c[i] - long_c[j]) for i, j in pairs]
    unmatched = len(long_c) - len(short_c)
    mae = (sum(residuals) + unmatched * 5.0) / len(long_c)
    max_r = max(residuals, default=0.0)
    pen = (
        sum(_student_t_drop(r, sigma_c13, df) for r in residuals)
        + unmatched * unmatched_c13_nats
    )
    return mae, max_r, unmatched, pen


def _score_h1_block(
    exp_h1: Sequence[H1Multiplet],
    sim_h1: Sequence[H1Multiplet],
    sigma_h1: float,
    df: float,
    unmatched_h1_nats: float,
    integration_nats: float,
    multiplicity_nats: float,
) -> tuple[float | None, float | None, int, int, int, float]:
    if not exp_h1 or not sim_h1:
        return None, None, 0, 0, 0, 0.0
    key = lambda m: (m.shift, m.n_protons, m.multiplicity)  # noqa: E731
    short_h, long_h = (
        (sorted(exp_h1, key=key), sorted(sim_h1, key=key))
        if len(exp_h1) <= len(sim_h1)
        else (sorted(sim_h1, key=key), sorted(exp_h1, key=key))
    )
    costs = [
        [
            _student_t_drop(abs(a.shift - b.shift), sigma_h1, df)
            + 0.35 * abs(a.n_protons - b.n_protons)
            for b in long_h
        ]
        for a in short_h
    ]
    pairs = _optimal_1d_injective_pairs(len(short_h), len(long_h), costs)
    matched_long = {j for _, j in pairs}
    h_res: list[float] = []
    int_l1 = 0
    mult_err = 0
    for i, j in pairs:
        p, q = short_h[i], long_h[j]
        h_res.append(abs(p.shift - q.shift))
        int_l1 += abs(p.n_protons - q.n_protons)
        if (
            p.multiplicity
            and q.multiplicity
            and p.multiplicity != "m"
            and q.multiplicity != "m"
            and p.multiplicity != q.multiplicity
        ):
            mult_err += 1
    unmatched = 0
    for j, q in enumerate(long_h):
        if j not in matched_long:
            unmatched += 1
            int_l1 += q.n_protons
    mae = (sum(h_res) + unmatched * 0.5) / len(long_h)
    max_r = max(h_res, default=0.0)
    pen = (
        sum(_student_t_drop(r, sigma_h1, df) for r in h_res)
        + unmatched * unmatched_h1_nats
        + int_l1 * integration_nats
        + mult_err * multiplicity_nats
    )
    return mae, max_r, unmatched, int_l1, mult_err, pen


def compare_nmr_spectra(
    exp_c13: Sequence[float],
    sim_c13: Sequence[float],
    exp_h1: Sequence[H1Multiplet],
    sim_h1: Sequence[H1Multiplet],
    *,
    sigma_c13: float = 2.3,
    sigma_h1: float = 0.18,
    df: float = 4.0,
    unmatched_c13_nats: float = 1.6,
    unmatched_h1_nats: float = 1.2,
    integration_nats: float = 0.9,
    multiplicity_nats: float = 1.2,
    exact_reward: float = 4.6,
    max_penalty: float = 4.5,
    scale_exact_by_dof: bool = False,
) -> NmrComparison:
    """DP4-style Student-t NMR likelihood with optimal 1D matching & 1H multiplet checks.

    When ``scale_exact_by_dof=True``, an exact spectral match scales smoothly with
    the effective number of observed spectral degrees of freedom
    (``min(8.0, 1.8 + 0.35 * n_peaks)``) rather than assigning a constant ``+4.6``
    nats regardless of molecular complexity.
    """
    has_c13 = bool(exp_c13 and sim_c13)
    has_h1 = bool(exp_h1 and sim_h1)
    if not has_c13 and not has_h1:
        return NmrComparison(None, None, 0, None, None, 0, 0, 0, 0.0, 0.0)

    mae_c, max_c, unm_c, pen_c = _score_c13_block(
        exp_c13, sim_c13, sigma_c13, df, unmatched_c13_nats
    )
    mae_h, max_h, unm_h, int_l1, mult_err, pen_h = _score_h1_block(
        exp_h1,
        sim_h1,
        sigma_h1,
        df,
        unmatched_h1_nats,
        integration_nats,
        multiplicity_nats,
    )
    total_pen = pen_c + pen_h
    is_exact = (
        (max_c is None or max_c <= 1e-4)
        and (max_h is None or max_h <= 1e-4)
        and unm_c == 0
        and unm_h == 0
        and int_l1 == 0
        and mult_err == 0
    )
    if is_exact:
        n_obs = (len(exp_c13) if has_c13 else 0) + (len(exp_h1) if has_h1 else 0)
        eff_reward = (
            min(8.0, 2.8 + 0.30 * n_obs) if scale_exact_by_dof else exact_reward
        )
        log_bf = eff_reward
    else:
        log_bf = -min(max_penalty, total_pen)
    return NmrComparison(
        mae_c13=round(mae_c, 4) if mae_c is not None else None,
        max_c13=round(max_c, 4) if max_c is not None else None,
        unmatched_c13=unm_c,
        mae_h1=round(mae_h, 4) if mae_h is not None else None,
        max_h1=round(max_h, 4) if max_h is not None else None,
        unmatched_h1=unm_h,
        h1_integration_l1=int_l1,
        h1_multiplicity_mismatches=mult_err,
        dp4_penalty_nats=round(total_pen, 4),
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


def spectra_log_bf(mae_c13: float | None, mae_h1: float | None) -> float:
    """Exact Eq. (13) log-likelihood update from 13C and 1H NMR peak MAE (ppm)."""
    if mae_c13 is None and mae_h1 is None:
        return 0.0
    c13 = 0.0 if mae_c13 is None else max(0.0, float(mae_c13))
    h1 = 0.0 if mae_h1 is None else max(0.0, float(mae_h1))
    if c13 <= 1e-6 and h1 <= 1e-6:
        return 4.6
    return -min(4.5, 1.4 * c13 + 2.0 * h1)


# ---------------------------------------------------------------------------
# 3. Zero-dependency SMILES constitutional graph equivalence (RDKit -> WL fallback)
# ---------------------------------------------------------------------------

_SMILES_TWO_CHAR = frozenset(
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
_SMILES_AROM = frozenset({"b", "c", "n", "o", "p", "s"})
_SMILES_BONDS = {"-": 1.0, "=": 2.0, "#": 3.0, ":": 1.5, "/": 1.0, "\\": 1.0}


def _parse_bracket_atom(inner: str) -> tuple[str, int, bool] | None:
    m = re.match(r"^\d*([A-Z][a-z]?|[bcnops])", inner)
    if not m:
        return None
    sym = m.group(1)
    arom = sym in _SMILES_AROM
    charge = 0
    cm = re.search(r"([+-])(\d*|[+-]*)", inner[m.end() :])
    if cm:
        sign = 1 if cm.group(1) == "+" else -1
        rest = cm.group(2)
        charge = sign * (int(rest) if rest.isdigit() else (1 + len(rest)))
    return sym.upper(), charge, arom


def _consume_ring_digit(smiles: str, i: int) -> tuple[int, int] | None:
    if smiles[i] == "%":
        if i + 2 < len(smiles) and smiles[i + 1 : i + 3].isdigit():
            return int(smiles[i + 1 : i + 3]), i + 3
        return None
    return int(smiles[i]), i + 1


def _consume_atom_token(
    smiles: str, i: int
) -> tuple[tuple[str, int, bool], int] | None:
    ch = smiles[i]
    if ch == "[":
        end = smiles.find("]", i + 1)
        if end == -1:
            return None
        parsed = _parse_bracket_atom(smiles[i + 1 : end])
        return (parsed, end + 1) if parsed is not None else None
    if i + 1 < len(smiles) and smiles[i : i + 2] in _SMILES_TWO_CHAR:
        return (smiles[i : i + 2].upper(), 0, False), i + 2
    if ch in _SMILES_AROM:
        return (ch.upper(), 0, True), i + 1
    if ch.isupper():
        return (ch, 0, False), i + 1
    return None


def _parse_smiles_graph(
    smiles: str,
) -> tuple[list[tuple[str, int, bool]], list[dict[int, float]]] | None:
    atoms: list[tuple[str, int, bool]] = []
    adj: list[dict[int, float]] = []
    stack: list[int] = []
    ring_open: dict[int, tuple[int, float | None]] = {}
    prev: int | None = None
    pending_bond: float | None = None
    i, n = 0, len(smiles)

    while i < n:
        ch = smiles[i]
        if ch == "(":
            if prev is not None:
                stack.append(prev)
            i += 1
        elif ch == ")":
            prev, pending_bond, i = (stack.pop() if stack else None), None, i + 1
        elif ch == ".":
            prev, pending_bond, i = None, None, i + 1
        elif ch in _SMILES_BONDS:
            pending_bond, i = _SMILES_BONDS[ch], i + 1
        elif ch == "%" or ch.isdigit():
            ring_tok = _consume_ring_digit(smiles, i)
            if ring_tok is None or prev is None:
                return None
            rnum, i = ring_tok
            if rnum in ring_open:
                other, open_bo = ring_open.pop(rnum)
                if other == prev:
                    return None
                bo = (
                    pending_bond
                    or open_bo
                    or (1.5 if (atoms[prev][2] and atoms[other][2]) else 1.0)
                )
                adj[prev][other] = adj[other][prev] = bo
            else:
                ring_open[rnum] = (prev, pending_bond)
            pending_bond = None
        else:
            atom_tok = _consume_atom_token(smiles, i)
            if atom_tok is None:
                return None
            (elem, charge, arom), i = atom_tok
            idx = len(atoms)
            atoms.append((elem, charge, arom))
            adj.append({})
            if prev is not None:
                bo = (
                    pending_bond
                    if pending_bond is not None
                    else (1.5 if (arom and atoms[prev][2]) else 1.0)
                )
                adj[prev][idx] = adj[idx][prev] = bo
            prev, pending_bond = idx, None

    return (atoms, adj) if atoms and not ring_open else None


def _collect_kekule_6_edges(
    atoms: Sequence[tuple[str, int, bool]], adj: Sequence[dict[int, float]]
) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for start in range(len(atoms)):
        if atoms[start][0] not in {"C", "N"}:
            continue
        stack: list[tuple[int, list[int], list[float]]] = [(start, [start], [])]
        while stack:
            curr, path, bonds = stack.pop()
            if len(path) == 6:
                if start in adj[curr]:
                    all_b = [*bonds, adj[curr][start]]
                    n_dbl = sum(1 for b in all_b if b == 2.0)
                    n_ar = sum(1 for b in all_b if b == 1.5)
                    alt = all(all_b[k] != all_b[(k + 1) % 6] for k in range(6))
                    if (n_dbl == 3 and alt) or (
                        n_ar >= 1 and n_dbl >= 2 and n_ar + n_dbl <= 4
                    ):
                        for k in range(6):
                            u, v = path[k], path[(k + 1) % 6]
                            edges.add((min(u, v), max(u, v)))
                continue
            for nxt, bo in adj[curr].items():
                if (
                    nxt <= start
                    or nxt in path
                    or atoms[nxt][0] not in {"C", "N"}
                    or bo not in (1.0, 2.0, 1.5)
                ):
                    continue
                if bonds and bo != 1.5 and bonds[-1] != 1.5 and bo == bonds[-1]:
                    continue
                stack.append((nxt, [*path, nxt], [*bonds, bo]))
    return edges


def _collect_heterocycle_5_edges(
    atoms: Sequence[tuple[str, int, bool]], adj: Sequence[dict[int, float]]
) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for s in range(len(atoms)):
        if atoms[s][0] not in {"O", "S", "N"}:
            continue
        paths: list[tuple[int, ...]] = [
            (s, a, b, c, d)
            for a, b1 in adj[s].items()
            if b1 == 1.0 and atoms[a][0] in {"C", "N"}
            for b, b2 in adj[a].items()
            if b != s and b2 == 2.0 and atoms[b][0] in {"C", "N"}
            for c, b3 in adj[b].items()
            if c not in (s, a) and b3 == 1.0 and atoms[c][0] in {"C", "N"}
            for d, b4 in adj[c].items()
            if d not in (s, a, b) and b4 == 2.0 and atoms[d][0] in {"C", "N"}
            if adj[d].get(s) == 1.0
        ]
        for ring in paths:
            for k in range(5):
                u, v = ring[k], ring[(k + 1) % 5]
                edges.add((min(u, v), max(u, v)))
    return edges


def smiles_wl_key(smiles: str) -> str:
    """Zero-dependency 4-round Weisfeiler-Lehman constitutional graph key for SMILES."""
    s = smiles.strip()
    if not s:
        return ""
    parsed = _parse_smiles_graph(s)
    if parsed is None:
        return ""
    atoms, adj = parsed
    for _ in range(2):
        arom_edges = _collect_kekule_6_edges(atoms, adj) | _collect_heterocycle_5_edges(
            atoms, adj
        )
        if not arom_edges:
            break
        for u, v in arom_edges:
            adj[u][v] = adj[v][u] = 1.5
    colors = [
        f"{atoms[i][0]}:{atoms[i][1]}:{len(adj[i])}:{round(sum(adj[i].values()), 1)}"
        for i in range(len(atoms))
    ]
    for _ in range(4):
        colors = [
            hashlib.sha1(
                (
                    colors[i]
                    + "|"
                    + ",".join(
                        sorted(f"{bo:.1f}:{colors[u]}" for u, bo in adj[i].items())
                    )
                ).encode("utf-8")
            ).hexdigest()[:16]
            for i in range(len(atoms))
        ]
    return (
        "wl:" + hashlib.sha1("|".join(sorted(colors)).encode("utf-8")).hexdigest()[:20]
    )


def canonical_smiles(smiles: str) -> str:
    """Normalize SMILES (RDKit canonical if installed, otherwise trimmed string)."""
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


def smiles_equivalence_key(smiles: str) -> str:
    """Graph-canonical SMILES equivalence key (RDKit -> pure-Python WL fallback)."""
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
    return smiles_wl_key(cleaned) or cleaned


def gaussian_rel_log_bf(
    rel_errors: Sequence[float],
    *,
    sigma_rel: float = 0.025,
    exact_tol: float = 0.005,
    exact_reward: float = 4.6,
    max_penalty: float = 4.5,
) -> float:
    """Smooth Gaussian relative-error log Bayes factor for physical forward simulators.

    Awards ``exact_reward`` when every measured channel lies within ``exact_tol``
    (e.g. ``<= 0.5%``); otherwise applies a smooth mean quadratic negative log-likelihood
    ``-min(max_penalty, mean_p [0.5 * (e_p / sigma_rel)^2])`` rather than a discontinuous
    pass/fail step. Non-finite errors (e.g. open-circuit ``inf``) saturate at ``-max_penalty``.
    """
    if not rel_errors:
        return 0.0
    if any(not math.isfinite(e) for e in rel_errors):
        return -max_penalty
    max_err = max(abs(e) for e in rel_errors)
    if max_err <= exact_tol:
        return exact_reward
    sig = max(1e-6, float(sigma_rel))
    mean_nll = sum(0.5 * (abs(e) / sig) ** 2 for e in rel_errors) / len(rel_errors)
    return -min(max_penalty, mean_nll)


# ---------------------------------------------------------------------------
# Blackwell (1953) convex functionals, exact Le Cam (1964) binary ROC
# deficiency, and unbiased pass@k / pass^k reliability estimators.
# ---------------------------------------------------------------------------


def zero_one_gain(
    prior_probs: Sequence[float], posterior_probs: Sequence[float]
) -> float:
    """Blackwell Stage-1 0-1 decision-value gain: max_i p_i(T) - max_i pi_0,i."""
    if not prior_probs or not posterior_probs:
        return 0.0
    return float(max(posterior_probs) - max(prior_probs))


def brier_gain(
    prior_probs: Sequence[float],
    posterior_probs: Sequence[float],
    *,
    multi: bool = False,
) -> float:
    """Blackwell Stage-1 quadratic (Brier) convex functional gain.

    For categorical simplex posteriors: ``sum_i p_i(T)^2 - sum_i pi_0,i^2`` in ``[0, 1]``.
    For independent Bernoulli mixtures (``multi=True``): mean per-slot quadratic gain
    ``(1/K) * sum_i [(p_i^2 + (1-p_i)^2) - (pi_i^2 + (1-pi_i)^2)]``.
    """
    if not prior_probs or not posterior_probs:
        return 0.0
    if not multi:
        return float(
            sum(p * p for p in posterior_probs) - sum(p * p for p in prior_probs)
        )
    k = len(posterior_probs)
    post_q = sum(p * p + (1.0 - p) * (1.0 - p) for p in posterior_probs) / k
    prior_q = sum(p * p + (1.0 - p) * (1.0 - p) for p in prior_probs) / max(
        1, len(prior_probs)
    )
    return float(post_q - prior_q)


def _raw_binary_roc_points(
    scores: Sequence[float], labels: Sequence[int | bool]
) -> list[tuple[float, float]]:
    """Exact tie-aware empirical (FPR, TPR) ROC points ordered from (0,0) to (1,1)."""
    pairs = [
        (float(s), 1 if bool(y) else 0)
        for s, y in zip(scores, labels, strict=True)
        if math.isfinite(float(s))
    ]
    n_pos = sum(y for _, y in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return [(0.0, 0.0), (1.0, 1.0)]
    pairs.sort(key=lambda item: -item[0])
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    tp = fp = 0
    idx = 0
    total = len(pairs)
    while idx < total:
        thr = pairs[idx][0]
        while idx < total and pairs[idx][0] == thr:
            if pairs[idx][1] == 1:
                tp += 1
            else:
                fp += 1
            idx += 1
        pts.append((fp / n_neg, tp / n_pos))
    return pts


def _upper_concave_hull(
    points: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Upper concave envelope (Blackwell ROC zonotope boundary) from (0,0) to (1,1)."""
    hull: list[tuple[float, float]] = []
    for pt in points:
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            x3, y3 = pt
            # Pop middle vertex if (x1->x2->x3) turns counter-clockwise or is collinear
            cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            if cross >= -1e-12:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def binary_roc_curve(
    scores: Sequence[float],
    labels: Sequence[int | bool],
    *,
    concave_envelope: bool = True,
) -> list[tuple[float, float]]:
    """Return empirical binary ROC curve (optionally its upper concave Blackwell zonotope)."""
    raw = _raw_binary_roc_points(scores, labels)
    return _upper_concave_hull(raw) if concave_envelope else raw


def roc_auroc(scores: Sequence[float], labels: Sequence[int | bool]) -> float:
    """Exact tie-aware area under the empirical ROC curve (Mann-Whitney U / trapezoidal)."""
    pts = _raw_binary_roc_points(scores, labels)
    if len(pts) < 2:
        return 0.5
    area = 0.0
    for (x0, y0), (x1, y1) in pairwise(pts):
        area += (x1 - x0) * 0.5 * (y0 + y1)
    return float(max(0.0, min(1.0, area)))


def _eval_piecewise_linear(pts: Sequence[tuple[float, float]], x: float) -> float:
    """Evaluate upper value of a monotone piecewise-linear curve defined on x in [0, 1]."""
    if x <= pts[0][0] + 1e-15:
        return max(y for px, y in pts if abs(px - pts[0][0]) <= 1e-15)
    if x >= pts[-1][0] - 1e-15:
        return max(y for px, y in pts if abs(px - pts[-1][0]) <= 1e-15)
    exact_ys = [y for px, y in pts if abs(px - x) <= 1e-15]
    if exact_ys:
        return max(exact_ys)
    for (x0, y0), (x1, y1) in pairwise(pts):
        if x0 <= x <= x1 and (x1 - x0) > 1e-15:
            t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def le_cam_binary_deficiency(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    labels: Sequence[int | bool],
) -> float:
    """Exact Blackwell (1953) / Le Cam (1964) binary ROC deficiency delta(E_A, E_B).

    Measures how much experiment ``A`` fails to Blackwell-dominate experiment ``B``
    on binary hypothesis testing:
        ``delta(A, B) = sup_{alpha in [0, 1]} max(0, ROC_B(alpha) - ROC_A(alpha))``
    where ``ROC_A`` and ``ROC_B`` are the exact upper concave ROC zonotopes.
    ``delta(A, B) == 0.0`` iff ``A`` pointwise Blackwell-dominates ``B`` (i.e. ``B``
    is a garbling of ``A`` for every possible binary loss function and prior).
    """
    hull_a = binary_roc_curve(scores_a, labels, concave_envelope=True)
    hull_b = binary_roc_curve(scores_b, labels, concave_envelope=True)
    # By convexity of (ROC_B - ROC_A) between breakpoints, the supremum over [0, 1]
    # is attained at a vertex of hull_a or hull_b.
    xs = sorted({pt[0] for pt in hull_a} | {pt[0] for pt in hull_b})
    max_gap = 0.0
    for alpha in xs:
        gap = _eval_piecewise_linear(hull_b, alpha) - _eval_piecewise_linear(
            hull_a, alpha
        )
        if gap > max_gap:
            max_gap = gap
    return float(max(0.0, min(1.0, max_gap)))


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Exact unbiased hypergeometric pass@k estimator (Chen et al., 2021).

    ``pass@k = 1 - C(n - c, k) / C(n, k)`` for ``c`` successes in ``n >= k`` trials.
    """
    if k <= 0:
        raise ValueError("k must be >= 1")
    if n < k:
        raise ValueError(f"n ({n}) must be >= k ({k})")
    c_clamped = max(0, min(n, int(c)))
    if n - c_clamped < k:
        return 1.0
    return float(1.0 - math.comb(n - c_clamped, k) / math.comb(n, k))


def pass_pow_k_unbiased(n: int, c: int, k: int) -> float:
    """Exact unbiased hypergeometric pass^k reliability estimator (Yao et al., 2024).

    ``pass^k = C(c, k) / C(n, k)`` for ``c`` successes in ``n >= k`` trials.
    """
    if k <= 0:
        raise ValueError("k must be >= 1")
    if n < k:
        raise ValueError(f"n ({n}) must be >= k ({k})")
    c_clamped = max(0, min(n, int(c)))
    if c_clamped < k:
        return 0.0
    return float(math.comb(c_clamped, k) / math.comb(n, k))


# ---------------------------------------------------------------------------
# Multi-modal spectroscopy: IR, HRMS (monoisotopic + isotope), and 2D HSQC
# ---------------------------------------------------------------------------

_IR_PEAK_RE = re.compile(r"\b(\d{3,4}(?:\.\d+)?)\b")
_MS_PEAK_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*\(\s*intensity\s*[:=]?\s*(\d+(?:\.\d+)?)\s*\)",
    re.IGNORECASE,
)
_HSQC_PEAK_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)(?:\s*\(\s*(\d+)\s*H\s*\))?",
    re.IGNORECASE,
)

# Exact IUPAC monoisotopic atomic masses (Da).
_MONOISOTOPIC_MASS: dict[str, float] = {
    "H": 1.007825032,
    "B": 11.009305167,
    "C": 12.000000000,
    "N": 14.003074004,
    "O": 15.994914620,
    "F": 18.998403163,
    "NA": 22.989769282,
    "SI": 27.976926535,
    "P": 30.973761998,
    "S": 31.972071174,
    "CL": 34.968852682,
    "K": 38.963706486,
    "BR": 78.918337600,
    "I": 126.904471900,
}

# Standard neutral organic valences for pure-stdlib implicit-H fallback.
_DEFAULT_VALENCE: dict[str, tuple[int, ...]] = {
    "B": (3,),
    "C": (4,),
    "N": (3, 5),
    "O": (2,),
    "F": (1,),
    "SI": (4,),
    "P": (3, 5),
    "S": (2, 4, 6),
    "CL": (1,),
    "BR": (1,),
    "I": (1,),
}

_MS_ADDUCT_SHIFTS: tuple[tuple[str, float], ...] = (
    ("[M]+", 0.0),
    ("[M+H]+", 1.007276467),
    ("[M-H]-", -1.007276467),
    ("[M+Na]+", 22.989218),
)


@dataclass(frozen=True)
class IrComparison:
    """Student-t wavenumber alignment summary comparing experimental vs. simulated IR."""

    diag_mae_cm1: float | None
    fp_mae_cm1: float | None
    diag_unmatched: int
    fp_unmatched: int
    penalty_nats: float
    log_bf: float


@dataclass(frozen=True)
class MsSpectrum:
    """Parsed experimental HRMS monoisotopic peak and M+1 / M+2 isotope ratios."""

    base_mz: float
    m1_ratio: float | None
    m2_ratio: float | None
    n_peaks: int


@dataclass(frozen=True)
class MsComparison:
    """HRMS monoisotopic mass and M+2 isotope-envelope likelihood summary."""

    formula_mass_da: float | None
    adduct: str
    mass_error_da: float | None
    pred_m2_ratio: float | None
    m2_error: float | None
    log_bf: float


@dataclass(frozen=True)
class HsqcCrossPeak:
    """One experimental 2D HSQC direct C-H correlation peak."""

    h_shift: float
    c_shift: float
    n_protons: int


@dataclass(frozen=True)
class HsqcComparison:
    """Consistency summary of experimental 2D HSQC peaks against simulated 1D/topology."""

    mean_c_err_ppm: float | None
    mean_h_err_ppm: float | None
    obs_ch_protons: int
    cand_ch_protons: int | None
    log_bf: float


def parse_ir_peaks(text: str) -> tuple[float, ...]:
    """Extract sorted experimental or simulated IR wavenumbers (400-4000 cm^-1)."""
    if not text:
        return ()
    cleaned = re.sub(r"cm\s*[-^]?\s*1", " ", text, flags=re.IGNORECASE)
    vals = [float(m.group(1)) for m in _IR_PEAK_RE.finditer(cleaned)]
    return tuple(sorted(v for v in vals if 400.0 <= v <= 4000.0))


def _score_ir_region(
    exp_peaks: Sequence[float],
    sim_peaks: Sequence[float],
    sigma: float,
    df: float,
    unmatched_nats: float,
    weight: float,
) -> tuple[float | None, int, float]:
    if not exp_peaks and not sim_peaks:
        return None, 0, 0.0
    if not exp_peaks or not sim_peaks:
        unm = max(len(exp_peaks), len(sim_peaks))
        return None, unm, unm * unmatched_nats * weight
    short_p, long_p = (
        (exp_peaks, sim_peaks)
        if len(exp_peaks) <= len(sim_peaks)
        else (sim_peaks, exp_peaks)
    )
    costs = [[_student_t_drop(abs(a - b), sigma, df) for b in long_p] for a in short_p]
    pairs = _optimal_1d_injective_pairs(len(short_p), len(long_p), costs)
    res = [abs(short_p[i] - long_p[j]) for i, j in pairs]
    unm = len(long_p) - len(pairs)
    mae = (sum(res) + unm * sigma) / len(long_p)
    pen = (
        sum(_student_t_drop(r, sigma, df) for r in res) + unm * unmatched_nats
    ) * weight
    return mae, unm, pen


def compare_ir_spectra(
    exp_ir: Sequence[float],
    sim_ir: Sequence[float],
    *,
    sigma_diag: float = 25.0,
    sigma_fp: float = 35.0,
    df: float = 4.0,
    diag_cutoff: float = 1500.0,
    max_reward: float = 1.8,
    max_penalty: float = 3.5,
) -> IrComparison:
    """Compare experimental vs. simulated IR peaks (diagnostic + fingerprint regions).

    Diagnostic functional-group bands (>= 1500 cm^-1: C=O, O-H/N-H, C#N, C=C)
    carry full weight (1.0) while dense fingerprint bands (< 1500 cm^-1) carry
    0.20x weight so IR complements 1D NMR without overcounting correlated modes.
    """
    if not exp_ir or not sim_ir:
        return IrComparison(None, None, 0, 0, 0.0, 0.0)
    exp_d = [v for v in exp_ir if v >= diag_cutoff]
    sim_d = [v for v in sim_ir if v >= diag_cutoff]
    exp_f = [v for v in exp_ir if v < diag_cutoff]
    sim_f = [v for v in sim_ir if v < diag_cutoff]

    d_mae, d_unm, d_pen = _score_ir_region(exp_d, sim_d, sigma_diag, df, 0.85, 1.0)
    f_mae, f_unm, f_pen = _score_ir_region(exp_f, sim_f, sigma_fp, df, 0.35, 0.20)
    total_pen = d_pen + f_pen

    diag_ok = d_unm == 0 and (d_mae is None or d_mae <= 12.0)
    fp_ok = f_mae is None or f_mae <= 18.0
    if diag_ok and fp_ok and total_pen <= 0.35:
        n_diag = max(len(exp_d), 1)
        log_bf = min(max_reward, 0.6 + 0.15 * n_diag)
    else:
        log_bf = -min(max_penalty, total_pen)
    return IrComparison(
        diag_mae_cm1=round(d_mae, 2) if d_mae is not None else None,
        fp_mae_cm1=round(f_mae, 2) if f_mae is not None else None,
        diag_unmatched=d_unm,
        fp_unmatched=f_unm,
        penalty_nats=round(total_pen, 4),
        log_bf=round(log_bf, 6),
    )


def parse_ms_spectrum(text: str) -> MsSpectrum | None:
    """Parse experimental HRMS (m/z, intensity) peaks and M+1/M+2 isotope ratios."""
    if not text:
        return None
    peaks = [
        (float(m.group(1)), float(m.group(2)))
        for m in _MS_PEAK_RE.finditer(text)
        if float(m.group(1)) > 10.0 and float(m.group(2)) > 0.0
    ]
    if not peaks:
        return None
    max_int = max(inten for _, inten in peaks)
    # Identify monoisotopic M peak: lowest m/z with >= 35% of base intensity within
    # 2.5 Da of the tallest peak (handles Br/Cl compounds where M+2 can rival M).
    base_peak_mz = max(peaks, key=lambda p: p[1])[0]
    mono_cands = [
        (mz, inten)
        for mz, inten in peaks
        if abs(mz - base_peak_mz) <= 2.5 and inten >= 0.35 * max_int
    ]
    mono_mz, mono_int = min(mono_cands, key=lambda p: p[0])
    m1_int = sum(inten for mz, inten in peaks if 0.6 <= (mz - mono_mz) <= 1.4)
    m2_int = sum(inten for mz, inten in peaks if 1.6 <= (mz - mono_mz) <= 2.4)
    return MsSpectrum(
        base_mz=mono_mz,
        m1_ratio=round(m1_int / mono_int, 4) if mono_int > 0 else None,
        m2_ratio=round(m2_int / mono_int, 4) if mono_int > 0 else None,
        n_peaks=len(peaks),
    )


def _rdkit_formula_and_ch(smiles: str) -> tuple[dict[str, int], int] | None:
    try:
        from rdkit import Chem  # type: ignore[import-not-found]

        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return None
        mol_h = Chem.AddHs(mol)
        counts: dict[str, int] = {}
        ch_protons = 0
        for atom in mol_h.GetAtoms():
            sym = atom.GetSymbol().upper()
            counts[sym] = counts.get(sym, 0) + 1
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 6:
                ch_protons += int(atom.GetTotalNumHs())
        return counts, ch_protons
    except Exception:
        return None


def _bracket_explicit_h(smiles: str) -> list[int | None]:
    """Extract explicit H counts for each atom token (None if unbracketed)."""
    out: list[int | None] = []
    i, n = 0, len(smiles)
    while i < n:
        ch = smiles[i]
        if ch in "().-=#:/\\@":
            i += 1
        elif ch == "%" and i + 2 < n:
            i += 3
        elif ch.isdigit():
            i += 1
        elif ch == "[":
            end = smiles.find("]", i + 1)
            if end == -1:
                return []
            inner = smiles[i + 1 : end]
            hm = re.search(r"H(\d*)", inner[1:])
            out.append((int(hm.group(1)) if hm.group(1) else 1) if hm else 0)
            i = end + 1
        elif i + 1 < n and smiles[i : i + 2] in _SMILES_TWO_CHAR:
            out.append(None)
            i += 2
        elif ch in _SMILES_AROM or ch.isupper():
            out.append(None)
            i += 1
        else:
            return []
    return out


def smiles_formula_and_ch_counts(smiles: str) -> tuple[dict[str, int], int] | None:
    """Return ``(element_counts, carbon_bound_H_count)`` for a SMILES string.

    Uses RDKit when installed and falls back to exact pure-stdlib organic
    SMILES valence arithmetic so ``math_core.py`` remains zero-dependency.
    """
    cleaned = smiles.strip()
    if not cleaned:
        return None
    rd = _rdkit_formula_and_ch(cleaned)
    if rd is not None:
        return rd
    parsed = _parse_smiles_graph(cleaned)
    if parsed is None:
        return None
    atoms, adj = parsed
    explicit_h = _bracket_explicit_h(cleaned)
    if len(explicit_h) != len(atoms):
        explicit_h = [None] * len(atoms)
    counts: dict[str, int] = {}
    total_h = 0
    ch_protons = 0
    for idx, (elem, charge, arom) in enumerate(atoms):
        counts[elem] = counts.get(elem, 0) + 1
        if explicit_h[idx] is not None:
            nh = int(explicit_h[idx] or 0)
        else:
            bo_sum = sum(adj[idx].values())
            eff_bo = math.ceil(bo_sum) if arom else round(bo_sum)
            valences = _DEFAULT_VALENCE.get(elem, ())
            nh = 0
            for v in valences:
                adj_v = v + (charge if elem in {"N", "O", "S", "P"} else 0)
                if adj_v >= eff_bo:
                    nh = max(0, adj_v - eff_bo)
                    break
        total_h += nh
        if elem == "C":
            ch_protons += nh
    if total_h > 0:
        counts["H"] = counts.get("H", 0) + total_h
    return counts, ch_protons


def smiles_formula_counts(smiles: str) -> dict[str, int] | None:
    """Return exact elemental counts ``{SYMBOL: count}`` for a SMILES string."""
    res = smiles_formula_and_ch_counts(smiles)
    return res[0] if res is not None else None


def smiles_monoisotopic_mass(smiles: str) -> float | None:
    """Compute exact IUPAC monoisotopic neutral mass (Da) from SMILES."""
    counts = smiles_formula_counts(smiles)
    if not counts:
        return None
    total = 0.0
    for elem, cnt in counts.items():
        mass = _MONOISOTOPIC_MASS.get(elem.upper())
        if mass is None:
            return None
        total += mass * cnt
    return total


def expected_ms_m2_ratio(counts: Mapping[str, int]) -> float:
    """Theoretical M+2 / M relative isotope intensity for organic molecules."""
    n_c = counts.get("C", 0)
    n_o = counts.get("O", 0)
    n_s = counts.get("S", 0)
    n_cl = counts.get("CL", 0)
    n_br = counts.get("BR", 0)
    c_pair = (n_c * max(n_c - 1, 0) / 2.0) * (0.010816**2)
    return c_pair + 0.00205 * n_o + 0.0443 * n_s + 0.3198 * n_cl + 0.9728 * n_br


def compare_ms_spectrum(
    exp_ms: MsSpectrum | None,
    smiles: str,
    *,
    sigma_da: float = 0.015,
    sigma_m2: float = 0.08,
    df: float = 4.0,
    match_reward: float = 0.4,
    max_penalty: float = 4.5,
) -> MsComparison:
    """Compare candidate SMILES exact mass & M+2 isotope ratio against HRMS.

    Because HRMS determines molecular formula rather than constitutional
    connectivity, a formula + isotope match receives only modest positive credit
    (``+0.4`` nats) while a wrong formula or halogen count is strongly falsified
    (down to ``-4.5`` nats).
    """
    if exp_ms is None:
        return MsComparison(None, "", None, None, None, 0.0)
    counts = smiles_formula_counts(smiles)
    if not counts:
        return MsComparison(None, "", None, None, None, 0.0)
    neutral_mass = smiles_monoisotopic_mass(smiles)
    if neutral_mass is None:
        return MsComparison(None, "", None, None, None, 0.0)

    best_adduct, best_err = min(
        (
            (lbl, abs((neutral_mass + shift) - exp_ms.base_mz))
            for lbl, shift in _MS_ADDUCT_SHIFTS
        ),
        key=lambda t: t[1],
    )
    pred_m2 = expected_ms_m2_ratio(counts)
    m2_err = abs(exp_ms.m2_ratio - pred_m2) if exp_ms.m2_ratio is not None else None

    mass_pen = _student_t_drop(best_err, sigma_da, df)
    m2_pen = (
        0.75 * _student_t_drop(m2_err, sigma_m2, df)
        if m2_err is not None and m2_err > 0.06
        else 0.0
    )
    if best_err <= 0.02 and (m2_err is None or m2_err <= 0.12):
        log_bf = match_reward
    else:
        log_bf = -min(max_penalty, mass_pen + m2_pen)
    return MsComparison(
        formula_mass_da=round(neutral_mass, 6),
        adduct=best_adduct,
        mass_error_da=round(best_err, 5),
        pred_m2_ratio=round(pred_m2, 4),
        m2_error=round(m2_err, 4) if m2_err is not None else None,
        log_bf=round(log_bf, 6),
    )


def parse_hsqc_peaks(text: str) -> tuple[HsqcCrossPeak, ...]:
    """Parse experimental 2D HSQC cross-peaks ``delta_H/delta_C (nH)``."""
    if not text:
        return ()
    peaks: list[HsqcCrossPeak] = []
    for m in _HSQC_PEAK_RE.finditer(text):
        h_val = float(m.group(1))
        c_val = float(m.group(2))
        n_h = int(m.group(3)) if m.group(3) else 1
        if -1.0 <= h_val <= 18.0 and -10.0 <= c_val <= 240.0 and 1 <= n_h <= 30:
            peaks.append(HsqcCrossPeak(h_shift=h_val, c_shift=c_val, n_protons=n_h))
    return tuple(peaks)


def compare_hsqc_to_simulated_1d(
    exp_hsqc: Sequence[HsqcCrossPeak],
    sim_c13: Sequence[float],
    sim_h1: Sequence[H1Multiplet],
    *,
    candidate_smiles: str | None = None,
    sigma_c: float = 2.8,
    sigma_h: float = 0.25,
    df: float = 4.0,
    max_reward: float = 1.0,
    max_penalty: float = 2.5,
) -> HsqcComparison:
    """Check experimental 2D HSQC cross-peaks against simulated 1D shifts & C-H count."""
    if not exp_hsqc:
        return HsqcComparison(None, None, 0, None, 0.0)
    obs_ch = sum(p.n_protons for p in exp_hsqc)
    cand_ch: int | None = None
    topo_pen = 0.0
    if candidate_smiles:
        fc = smiles_formula_and_ch_counts(candidate_smiles)
        if fc is not None:
            cand_ch = fc[1]
            diff_ch = abs(cand_ch - obs_ch)
            if diff_ch >= 2:
                topo_pen = min(max_penalty, 0.65 * diff_ch)

    c_errs: list[float] = []
    h_errs: list[float] = []
    shift_pen = 0.0
    sim_h_shifts = [m.shift for m in sim_h1]
    if sim_c13 and sim_h_shifts:
        for pk in exp_hsqc:
            ce = min(abs(pk.c_shift - sc) for sc in sim_c13)
            he = min(abs(pk.h_shift - sh) for sh in sim_h_shifts)
            c_errs.append(ce)
            h_errs.append(he)
            shift_pen += 0.35 * (
                _student_t_drop(ce, sigma_c, df) + _student_t_drop(he, sigma_h, df)
            )
    mean_c = sum(c_errs) / len(c_errs) if c_errs else None
    mean_h = sum(h_errs) / len(h_errs) if h_errs else None
    total_pen = topo_pen + shift_pen
    if (
        c_errs
        and total_pen <= 0.35
        and (mean_c or 0.0) <= 1.5
        and (mean_h or 0.0) <= 0.15
    ):
        log_bf = min(max_reward, 0.35 + 0.10 * len(exp_hsqc))
    elif total_pen > 0.0:
        log_bf = -min(max_penalty, total_pen)
    else:
        log_bf = 0.0
    return HsqcComparison(
        mean_c_err_ppm=round(mean_c, 3) if mean_c is not None else None,
        mean_h_err_ppm=round(mean_h, 3) if mean_h is not None else None,
        obs_ch_protons=obs_ch,
        cand_ch_protons=cand_ch,
        log_bf=round(log_bf, 6),
    )


__all__ = [
    "H1Multiplet",
    "HsqcComparison",
    "HsqcCrossPeak",
    "IrComparison",
    "MsComparison",
    "MsSpectrum",
    "NmrComparison",
    "bernoulli_log_odds",
    "beta_binomial_log_bf",
    "bic_log_bf",
    "binary_roc_curve",
    "brier_gain",
    "canonical_smiles",
    "compare_hsqc_to_simulated_1d",
    "compare_ir_spectra",
    "compare_ms_spectrum",
    "compare_nmr_spectra",
    "dp4_nmr_log_bf",
    "entropy_bits",
    "expected_ms_m2_ratio",
    "gaussian_rel_log_bf",
    "inference_opt_log_bf",
    "le_cam_binary_deficiency",
    "nmr_peak_mae",
    "parse_c13_peaks",
    "parse_h1_multiplets",
    "parse_h1_peaks",
    "parse_hsqc_peaks",
    "parse_ir_peaks",
    "parse_ms_spectrum",
    "pass_at_k_unbiased",
    "pass_pow_k_unbiased",
    "roc_auroc",
    "smiles_equivalence_key",
    "smiles_formula_and_ch_counts",
    "smiles_formula_counts",
    "smiles_monoisotopic_mass",
    "smiles_wl_key",
    "softmax_log_weights",
    "spectra_log_bf",
    "zero_one_gain",
]
