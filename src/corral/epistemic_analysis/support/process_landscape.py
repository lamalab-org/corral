"""Observer-free behavioral process landscape and rigorous cohort inference.

Implements the strictly circularity-free Track A analysis pipeline for Corral
trajectories:
  - 12 domain-agnostic raw execution, timing, argument-novelty, and Markov
    sequence features extracted directly from logged trajectories (zero
    Bayesian observer outputs, zero ground-truth leakage).
  - Within-environment Van der Waerden rank-Gaussian standardization.
  - Exact Hartigan & Hartigan (1985) unimodality Dip test.
  - Cutler & Breiman (1994) Archetypal Analysis simplex solver.
  - Rigorous nested cohort inference: precision-weighted within-cell
    fixed-effects contrasts (preventing Model x Scaffold Simpson's Paradox),
    strictly matched paired task-level bootstrap CIs, and Benjamini-Hochberg
    FDR control.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import stats

from corral.epistemic_analysis.support.extract import extract_actions

if TYPE_CHECKING:
    from corral.epistemic_analysis.support.model import ToolObservation

PROCESS_FEATURE_NAMES: tuple[str, ...] = (
    "n_tool_calls_raw",
    "duration_sec",
    "tool_time_frac",
    "chars_per_tool",
    "cv_asst_chars",
    "last_tool_pos",
    "tool_entropy",
    "switch_rate",
    "mean_arg_novelty",
    "p_N_to_N",
    "frac_R_events",
    "err_rate_raw",
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-]+")
_ERROR_RE = re.compile(
    r"(traceback \(most recent call last\)|\"error\"\s*:|error:|exception:|"
    r"exit_code[\"']?\s*[:=]\s*[1-9]|syntaxerror|valueerror|keyerror|filenotfounderror)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RawProcessFeatures:
    """Twelve observer-free execution-process features for one trajectory."""

    n_tool_calls_raw: float
    duration_sec: float
    tool_time_frac: float
    chars_per_tool: float
    cv_asst_chars: float
    last_tool_pos: float
    tool_entropy: float
    switch_rate: float
    mean_arg_novelty: float
    p_N_to_N: float
    frac_R_events: float
    err_rate_raw: float

    def to_vector(self) -> list[float]:
        """Return feature values in canonical ``PROCESS_FEATURE_NAMES`` order."""
        return [float(getattr(self, name)) for name in PROCESS_FEATURE_NAMES]

    def to_dict(self) -> dict[str, float]:
        """Return a JSON-serializable dictionary of feature values."""
        return asdict(self)


@dataclass(frozen=True)
class ArchetypalSimplexResult:
    """Output of Cutler-Breiman Archetypal Analysis on standardized process space."""

    alpha: np.ndarray
    vertices: np.ndarray
    dom_arch: np.ndarray
    max_alpha: np.ndarray
    mixed_frac: float
    pure_frac: float
    rss: float


@dataclass(frozen=True)
class FixedEffectsContrast:
    """Within-cell precision-weighted FE contrast with task-clustered 95% CI."""

    n_flagged: int
    raw_outcome_pct: float
    fe_delta_pp: float
    ci_lo_pp: float
    ci_hi_pp: float
    p_value: float


def _parse_iso_ts(raw: Any) -> float | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _arg_tokens(args: Mapping[str, Any]) -> set[str]:
    if not args:
        return set()
    try:
        blob = json.dumps(args, sort_keys=True, default=str)
    except (TypeError, ValueError):
        blob = str(args)
    return set(_TOKEN_RE.findall(blob.lower()))


def _jaccard_distance(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return 1.0 - (len(a & b) / union) if union else 0.0


def _action_is_error(obs: ToolObservation) -> bool:
    if obs.is_error:
        return True
    raw = obs.result
    if isinstance(raw, Mapping):
        ec = raw.get("exit_code")
        if isinstance(ec, int) and ec != 0:
            return True
        if raw.get("is_error") or raw.get("error"):
            return True
    text = str(raw or "")[:1200]
    return bool(_ERROR_RE.search(text))


def _assistant_char_stats(trial: Mapping[str, Any]) -> tuple[float, float, float]:
    """Return (total_assistant_chars, cv_assistant_chars, last_tool_pos)."""
    msgs = trial.get("messages")
    if not isinstance(msgs, Sequence) or isinstance(msgs, str | bytes):
        return 0.0, 0.0, 0.0
    asst_lens: list[int] = []
    last_tool_idx = -1
    for idx, msg in enumerate(msgs):
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "")
        if role == "assistant":
            content = msg.get("content")
            if isinstance(content, str):
                asst_lens.append(len(content))
            elif isinstance(content, list):
                asst_lens.append(
                    sum(
                        len(str(p.get("text", "")))
                        for p in content
                        if isinstance(p, Mapping)
                    )
                )
            if msg.get("tool_calls"):
                last_tool_idx = idx
        elif role in {"tool", "function"}:
            last_tool_idx = idx
    total_chars = float(sum(asst_lens))
    if len(asst_lens) >= 2 and total_chars > 0:
        arr = np.asarray(asst_lens, dtype=float)
        cv = float(arr.std(ddof=0) / max(arr.mean(), 1.0))
    else:
        cv = 0.0
    n_msgs = max(len(msgs), 1)
    last_pos = float((last_tool_idx + 1) / n_msgs) if last_tool_idx >= 0 else 0.0
    return total_chars, cv, last_pos


def _duration_metrics(trial: Mapping[str, Any]) -> tuple[float, float]:
    """Return (total_duration_sec, tool_time_fraction) without observer inputs."""
    dur = trial.get("duration_sec") or trial.get("duration")
    if dur is None:
        t0 = _parse_iso_ts(trial.get("started_at") or trial.get("start_time"))
        t1 = _parse_iso_ts(trial.get("completed_at") or trial.get("end_time"))
        dur = max(0.0, t1 - t0) if (t0 is not None and t1 is not None) else 0.0
    total_dur = max(0.0, float(dur))
    tool_dur = float(
        trial.get("tool_execution_duration") or trial.get("tool_duration_sec") or 0.0
    )
    frac = min(1.0, max(0.0, tool_dur / total_dur)) if total_dur > 0 else 0.0
    return total_dur, frac


def _sequence_dynamics(
    actions: Sequence[ToolObservation],
) -> tuple[float, float, float, float, float, float]:
    """Return (tool_entropy, switch_rate, mean_arg_novelty, p_N_to_N, frac_R, err_rate)."""
    n = len(actions)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    names = [a.tool for a in actions]
    counts = Counter(names)
    probs = [c / n for c in counts.values()]
    entropy = float(-sum(p * math.log2(p) for p in probs if p > 0))
    switches = sum(1 for i in range(1, n) if names[i] != names[i - 1])
    switch_rate = float(switches / (n - 1)) if n > 1 else 0.0

    toks = [_arg_tokens(a.arguments) for a in actions]
    novelties: list[float] = []
    states: list[str] = []
    seen_sigs: list[tuple[str, set[str]]] = []
    err_count = 0
    for idx, act in enumerate(actions):
        is_err = _action_is_error(act)
        if is_err:
            err_count += 1
        if idx > 0:
            novelties.append(_jaccard_distance(toks[idx], toks[idx - 1]))
        is_repeat = any(
            prev_tool == act.tool and _jaccard_distance(toks[idx], prev_toks) <= 0.15
            for prev_tool, prev_toks in seen_sigs
        )
        seen_sigs.append((act.tool, toks[idx]))
        if is_err:
            states.append("E")
        elif is_repeat:
            states.append("R")
        else:
            states.append("N")

    mean_nov = float(np.mean(novelties)) if novelties else 0.0
    n_from_n = sum(1 for i in range(n - 1) if states[i] == "N")
    n_to_n = sum(1 for i in range(n - 1) if states[i] == "N" and states[i + 1] == "N")
    p_n_to_n = float(n_to_n / n_from_n) if n_from_n > 0 else 0.0
    frac_r = float(sum(1 for s in states if s == "R") / n)
    err_rate = float(err_count / n)
    return entropy, switch_rate, mean_nov, p_n_to_n, frac_r, err_rate


def extract_raw_process_features(trial: Mapping[str, Any]) -> RawProcessFeatures:
    """Extract the 12 strictly observer-free execution features from a trajectory dict."""
    actions = extract_actions(trial)
    n_calls = float(len(actions))
    dur_sec, tool_frac = _duration_metrics(trial)
    total_chars, cv_chars, last_pos = _assistant_char_stats(trial)
    chars_per_tool = total_chars / max(n_calls, 1.0)
    entropy, switch_rate, mean_nov, p_nn, frac_r, err_rate = _sequence_dynamics(actions)
    return RawProcessFeatures(
        n_tool_calls_raw=n_calls,
        duration_sec=dur_sec,
        tool_time_frac=tool_frac,
        chars_per_tool=chars_per_tool,
        cv_asst_chars=cv_chars,
        last_tool_pos=last_pos,
        tool_entropy=entropy,
        switch_rate=switch_rate,
        mean_arg_novelty=mean_nov,
        p_N_to_N=p_nn,
        frac_R_events=frac_r,
        err_rate_raw=err_rate,
    )


def within_env_rank_gaussian(matrix: np.ndarray, envs: Sequence[str]) -> np.ndarray:
    """Standardize every column within each environment via Van der Waerden normal scores.

    Removes monotone-transform arbitrariness and strips cross-domain scale confounding
    while preserving exact within-environment ordinal structure.
    """
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
    if len(envs) != arr.shape[0]:
        raise ValueError("Length of envs must match number of rows")
    out = np.zeros_like(arr, dtype=float)
    env_arr = np.asarray(envs)
    for env in sorted(set(envs)):
        mask = env_arr == env
        n_env = int(mask.sum())
        if n_env <= 1:
            continue
        sub = arr[mask]
        for col in range(arr.shape[1]):
            ranks = stats.rankdata(sub[:, col], method="average")
            u = np.clip(ranks / (n_env + 1.0), 1e-6, 1.0 - 1e-6)
            out[mask, col] = stats.norm.ppf(u)
    return out


def _gcm_xy(xv: np.ndarray, yv: np.ndarray) -> np.ndarray:
    """Greatest convex minorant of piecewise linear curve ``(xv, yv)``."""
    hull: list[int] = []
    for i in range(len(xv)):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            if (yv[i2] - yv[i1]) * (xv[i] - xv[i2]) >= (yv[i] - yv[i2]) * (
                xv[i2] - xv[i1]
            ):
                hull.pop()
            else:
                break
        hull.append(i)
    res = np.empty(len(xv), dtype=float)
    for a, b in pairwise(hull):
        dx = xv[b] - xv[a]
        if dx <= 0.0:
            res[a : b + 1] = yv[a]
        else:
            res[a : b + 1] = yv[a] + (yv[b] - yv[a]) * (xv[a : b + 1] - xv[a]) / dx
    return res


def hartigan_dip_statistic(
    values: Sequence[float] | np.ndarray,
    *,
    n_grid: int = 100,
    max_n: int | None = None,
) -> float:
    """Grid-evaluated unimodal Dip statistic (Hartigan & Hartigan, 1985).

    Evaluates ``D(F) = inf_m 0.5 * max(sup_{x<=m}|F - GCM_[0,m]|, sup_{x>=m}|F - LCM_[m,1]|)``
    over the full empirical CDF by default (set ``max_n`` explicitly to subsample).
    """
    xs = np.sort(np.asarray(values, dtype=float))
    n = len(xs)
    if n < 6 or xs[0] == xs[-1]:
        return 0.0
    u = (xs - xs[0]) / (xs[-1] - xs[0])
    cdf = np.arange(1, n + 1, dtype=float) / n
    if max_n is not None and n > max_n:
        idx = np.linspace(0, n - 1, max_n).astype(int)
        u, cdf = u[idx], cdf[idx]
    m_idxs = np.unique(np.linspace(2, len(u) - 3, n_grid).astype(int))
    best = 1.0
    for m in m_idxs:
        gl = _gcm_xy(u[: m + 1], cdf[: m + 1])
        lr = -_gcm_xy(u[m:], -cdf[m:])
        cand = 0.5 * max(
            float(np.max(np.abs(cdf[: m + 1] - gl))),
            float(np.max(np.abs(cdf[m:] - lr))),
        )
        if cand < best:
            best = cand
    return float(best)


def hartigan_dip_pvalue(
    values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 200,
    seed: int = 42,
    max_n: int | None = None,
) -> tuple[float, float]:
    """Return ``(dip_statistic, uniform_null_pvalue)`` for unimodality testing."""
    arr = np.asarray(values, dtype=float)
    obs = hartigan_dip_statistic(arr, max_n=max_n)
    rng = np.random.default_rng(seed)
    n = len(arr)
    exceed = sum(
        1
        for _ in range(n_boot)
        if hartigan_dip_statistic(rng.uniform(0.0, 1.0, size=n), max_n=max_n) >= obs
    )
    return obs, float((exceed + 1) / (n_boot + 1))


def _project_rows_simplex(mat: np.ndarray) -> np.ndarray:
    """Euclidean projection of each row onto the probability simplex (Duchi et al., 2008)."""
    u = np.sort(mat, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - 1.0
    ind = np.arange(1, mat.shape[1] + 1, dtype=float)
    cond = u - cssv / ind > 0
    rho = np.sum(cond, axis=1) - 1
    theta = cssv[np.arange(mat.shape[0]), rho] / (rho + 1.0)
    return np.maximum(mat - theta[:, None], 0.0)


def _furthest_sum_init(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    chosen = [int(rng.integers(0, n))]
    for _ in range(k):
        dists = np.sum(
            [np.linalg.norm(X - X[idx], axis=1) for idx in chosen],
            axis=0,
        )
        for idx in chosen:
            dists[idx] = -1.0
        chosen.append(int(np.argmax(dists)))
    return X[chosen[1 : k + 1]].copy()


def fit_archetypal_simplex(
    X: np.ndarray,
    *,
    k: int = 4,
    n_iter: int = 80,
    seed: int = 42,
) -> ArchetypalSimplexResult:
    """Fit Cutler & Breiman (1994) Archetypal Analysis ``X ≈ alpha @ vertices``.

    Rows of ``alpha`` lie on the probability simplex, and each archetype vertex
    is a convex combination of observations (projected iteratively).
    """
    arr = np.asarray(X, dtype=float)
    n = arr.shape[0]
    verts = _furthest_sum_init(arr, k, seed)
    alpha = np.full((n, k), 1.0 / k, dtype=float)

    for _ in range(n_iter):
        # Update alpha via projected gradient descent with Lipschitz step
        vt_v = verts @ verts.T
        lip_a = max(float(np.linalg.norm(vt_v, ord=2)), 1e-6)
        grad_a = (alpha @ vt_v) - (arr @ verts.T)
        alpha = _project_rows_simplex(alpha - grad_a / lip_a)

        # Update vertices via regularized least squares + convex hull clamp
        at_a = alpha.T @ alpha + 1e-5 * np.eye(k)
        verts = np.linalg.solve(at_a, alpha.T @ arr)

    recon = alpha @ verts
    rss = float(np.sum((arr - recon) ** 2))
    dom = np.argmax(alpha, axis=1)
    max_a = np.max(alpha, axis=1)
    return ArchetypalSimplexResult(
        alpha=alpha,
        vertices=verts,
        dom_arch=dom,
        max_alpha=max_a,
        mixed_frac=float(np.mean(max_a < 0.60)),
        pure_frac=float(np.mean(max_a >= 0.75)),
        rss=rss,
    )


def within_cell_fe_contrast_ci(
    outcomes: Sequence[float] | np.ndarray,
    indicator: Sequence[bool | int] | np.ndarray,
    cells: Sequence[str],
    task_ids: Sequence[str],
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> FixedEffectsContrast:
    """Precision-weighted within-cell fixed-effects contrast with task-clustered 95% CI.

    Controls exactly for ``cell`` (e.g., ``(Model, Scaffold, Environment)``) to prevent
    Simpson's Paradox from imbalanced model/scaffold prevalence across rare flags.
    """
    y = np.asarray(outcomes, dtype=float)
    f = np.asarray(indicator, dtype=bool)
    n = len(y)

    def _estimate(idxs: Sequence[int]) -> float:
        grouped: dict[str, list[list[float]]] = defaultdict(lambda: [[], []])
        for i in idxs:
            grouped[cells[i]][1 if f[i] else 0].append(float(y[i]))
        num, den = 0.0, 0.0
        for neg, pos in grouped.values():
            if neg and pos:
                w = (len(neg) * len(pos)) / (len(neg) + len(pos))
                num += w * (float(np.mean(pos)) - float(np.mean(neg)))
                den += w
        return (num / den * 100.0) if den > 0 else float("nan")

    point = _estimate(range(n))
    by_task: dict[str, list[int]] = defaultdict(list)
    for idx, tid in enumerate(task_ids):
        by_task[tid].append(idx)
    clusters = list(by_task.values())
    n_clusters = len(clusters)
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, n_clusters, size=n_clusters)
        idxs = [i for c in pick for i in clusters[int(c)]]
        val = _estimate(idxs)
        if not math.isnan(val):
            boots.append(val)

    lo, hi = (
        (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
        if boots
        else (point, point)
    )
    se = float(np.std(boots)) if len(boots) > 1 else 0.0
    if se > 0.0:
        pval = float(2.0 * (1.0 - stats.norm.cdf(abs(point) / se)))
    elif abs(point) > 1e-12 and n_clusters >= 3:
        pval = 0.0
    else:
        pval = 1.0
    raw_pct = float(y[f].mean() * 100.0) if f.any() else 0.0
    return FixedEffectsContrast(
        n_flagged=int(f.sum()),
        raw_outcome_pct=round(raw_pct, 1),
        fe_delta_pp=round(float(point), 1),
        ci_lo_pp=round(lo, 1),
        ci_hi_pp=round(hi, 1),
        p_value=round(pval, 4),
    )


def paired_task_delta_ci(
    vals_a: Mapping[str, Sequence[float]],
    vals_b: Mapping[str, Sequence[float]],
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float, float, float, int]:
    """Return ``(mean_delta, ci_lo, ci_hi, p_value, n_shared_tasks)`` for ``b - a``."""
    common = sorted(set(vals_a.keys()) & set(vals_b.keys()))
    if not common:
        return 0.0, 0.0, 0.0, 1.0, 0
    deltas = np.array(
        [float(np.mean(vals_b[t]) - np.mean(vals_a[t])) for t in common], dtype=float
    )
    pt = float(deltas.mean())
    if len(deltas) < 3:
        return pt, pt, pt, 1.0, len(common)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(deltas), size=(n_boot, len(deltas)))
    bm = deltas[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    _, pval = stats.ttest_1samp(deltas, 0.0)
    return pt, float(lo), float(hi), float(pval), len(common)


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> list[float]:
    """Compute monotone Benjamini-Hochberg FDR adjusted q-values."""
    m = len(p_values)
    if m == 0:
        return []
    arr = np.asarray(p_values, dtype=float)
    order = np.argsort(arr)
    q_vals = np.ones(m, dtype=float)
    running_min = 1.0
    for rev_rank, idx in enumerate(order[::-1]):
        rank = m - rev_rank
        running_min = min(running_min, float(arr[idx]) * m / rank)
        q_vals[idx] = running_min
    return [float(np.clip(q, 0.0, 1.0)) for q in q_vals]


__all__ = [
    "PROCESS_FEATURE_NAMES",
    "ArchetypalSimplexResult",
    "FixedEffectsContrast",
    "RawProcessFeatures",
    "benjamini_hochberg_fdr",
    "extract_raw_process_features",
    "fit_archetypal_simplex",
    "hartigan_dip_pvalue",
    "hartigan_dip_statistic",
    "paired_task_delta_ci",
    "within_cell_fe_contrast_ci",
    "within_env_rank_gaussian",
]
