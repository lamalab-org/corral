"""Neutral observer for Resistor Network using exact KCL / Ohm's law checks."""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from corral.epistemic_analysis.bookkeeping import classify_tool_action
from corral.epistemic_analysis.support.math_core import gaussian_rel_log_bf
from corral.epistemic_analysis.support.model import (
    Candidate,
    EvidenceMode,
    EvidenceScale,
    EvidenceUpdate,
    ToolObservation,
)

from ._common import is_answer_key_shortcut

if TYPE_CHECKING:
    from collections.abc import Sequence

_READONLY_INSPECT_RE = re.compile(
    r"\b(?:cat|head|tail|sed|less|more|grep|awk|ls|jq)\b", re.IGNORECASE
)
_INTERPRETER_RE = re.compile(r"\b(?:python|python3|node|julia|matlab)\b", re.IGNORECASE)
_PIN_PAIR_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_]{0,7})\s*-\s*([A-Za-z][A-Za-z0-9_]{0,7})\s*:\s*"
    r"(\d+(?:\.\d+)?)\s*(M|k)?(?:\s*(?:ohm|ohms|Ω))?\b",
    re.IGNORECASE,
)


_PROMPT_MEASUREMENTS_RE = re.compile(
    r"measurements\s*:\s*(\[\s*\{.*?\}\s*\])", re.IGNORECASE | re.DOTALL
)
_DICT_PAIR_RE = re.compile(
    r"""['"]node_a['"]\s*:\s*['"]([^'"]+)['"][^}]*?"""
    r"""['"]node_b['"]\s*:\s*['"]([^'"]+)['"][^}]*?"""
    r"""['"]resistance['"]\s*:\s*(\d+(?:\.\d+)?)""",
    re.IGNORECASE,
)


def _parse_prompt_measurements(prompt_text: str) -> dict[tuple[str, str], float]:
    """Extract public benchmark (node_a, node_b) -> resistance pairs from step-0 prompt."""
    if not prompt_text:
        return {}
    pairs: dict[tuple[str, str], float] = {}
    match = _PROMPT_MEASUREMENTS_RE.search(prompt_text)
    if match:
        try:
            items = ast.literal_eval(match.group(1))
        except (SyntaxError, ValueError):
            items = []
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                a = item.get("node_a") or item.get("a")
                b = item.get("node_b") or item.get("b")
                r = item.get("resistance") or item.get("r")
                if (
                    a is not None
                    and b is not None
                    and isinstance(r, int | float)
                    and not isinstance(r, bool)
                    and math.isfinite(r)
                    and r > 0.0
                ):
                    sa, sb = str(a), str(b)
                    if sa != sb:
                        pairs[(min(sa, sb), max(sa, sb))] = float(r)
    if not pairs:
        for a, b, val_s in _DICT_PAIR_RE.findall(prompt_text):
            if a != b:
                pairs[(min(a, b), max(a, b))] = float(val_s)
    return pairs


def _connected_component(
    nodes_set: set[str],
    edges: Sequence[tuple[str, str, float]],
    start: str,
) -> set[str]:
    adj: dict[str, list[str]] = {n: [] for n in nodes_set}
    for u, v, _ in edges:
        adj[u].append(v)
        adj[v].append(u)
    comp: set[str] = {start}
    queue = [start]
    while queue:
        cur = queue.pop()
        for nxt in adj[cur]:
            if nxt not in comp:
                comp.add(nxt)
                queue.append(nxt)
    return comp


def solve_equivalent_resistance(
    edges: Sequence[tuple[str, str, float]], node_a: str, node_b: str
) -> float:
    """Solve exact equivalent resistance R_eq(a, b) via Ohm's law & KCL (G V = I)."""
    if node_a == node_b:
        return 0.0
    nodes_set: set[str] = set()
    clean_edges: list[tuple[str, str, float]] = []
    for u, v, r in edges:
        if r <= 0 or not math.isfinite(r):
            return math.inf
        su, sv = str(u), str(v)
        nodes_set.update((su, sv))
        clean_edges.append((su, sv, float(r)))
    if node_a not in nodes_set or node_b not in nodes_set:
        return math.inf

    comp = _connected_component(nodes_set, clean_edges, node_a)
    if node_b not in comp:
        return math.inf

    unknowns = sorted(n for n in comp if n != node_b)
    idx = {n: i for i, n in enumerate(unknowns)}
    m = len(unknowns)
    g_mat = np.zeros((m, m), dtype=np.float64)
    for u, v, r in clean_edges:
        if u not in comp or v not in comp:
            continue
        g = 1.0 / r
        if u != node_b:
            g_mat[idx[u], idx[u]] += g
        if v != node_b:
            g_mat[idx[v], idx[v]] += g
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
        res_map = obj.get("resistors")
        conns = obj.get("connections")
        if isinstance(res_map, dict) and isinstance(conns, list):
            edges_native = _parse_native_connections(res_map, conns)
            if edges_native:
                return edges_native
        items = obj.get("resistors") or obj.get("edges") or obj.get("components") or []
    elif isinstance(obj, list):
        items = obj
    else:
        return []
    return _parse_generic_edge_list(items)


def _parse_native_connections(
    res_map: Mapping[str, Any], conns: Sequence[Any]
) -> list[tuple[str, str, float]]:
    out: list[tuple[str, str, float]] = []
    for conn in conns:
        if isinstance(conn, list | tuple) and len(conn) >= 3:
            u, v, ref = str(conn[0]), str(conn[1]), conn[2]
            r_val = res_map.get(str(ref), ref)
            if (
                isinstance(r_val, int | float)
                and not isinstance(r_val, bool)
                and math.isfinite(r_val)
            ):
                out.append((u, v, float(r_val)))
    return out


def _parse_generic_edge_list(items: Sequence[Any]) -> list[tuple[str, str, float]]:
    edges: list[tuple[str, str, float]] = []
    for item in items:
        if isinstance(item, dict):
            u = item.get("node1") or item.get("u") or item.get("from") or item.get("a")
            v = item.get("node2") or item.get("v") or item.get("to") or item.get("b")
            r = item.get("resistance") or item.get("r") or item.get("value")
        elif isinstance(item, list | tuple) and len(item) >= 3:
            u, v, r = item[0], item[1], item[2]
        else:
            continue
        if (
            u is not None
            and v is not None
            and isinstance(r, int | float)
            and not isinstance(r, bool)
            and math.isfinite(r)
        ):
            edges.append((str(u), str(v), float(r)))
    return edges


def _circuit_signature(edges: Sequence[tuple[str, str, float]]) -> str:
    norm = sorted((min(u, v), max(u, v), round(r, 4)) for u, v, r in edges)
    return json.dumps(norm, separators=(",", ":"))


class ResistorObserver:
    """Neutral observer for Resistor Network using exact KCL & smooth Gaussian residuals."""

    name = "resistor_network"
    mode: EvidenceMode = "categorical"
    evidence_scale: EvidenceScale = "exact_formula"
    open_space = True

    def __init__(self, *, tolerance: float = 0.05, sigma_rel: float = 0.025) -> None:
        self.tolerance = float(tolerance)
        self.sigma_rel = float(sigma_rel)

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

        return candidates, {
            "sig_to_id": sig_to_id,
            "id_to_edges": id_to_edges,
            "measured_pairs": {},
            "prompt_pairs_loaded": False,
            "scored_sim_pairs": set(),
        }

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

    def _score_topology_check(
        self, action: ToolObservation, state: Mapping[str, Any]
    ) -> EvidenceUpdate:
        cid = self._candidate_from_args(action.arguments, state)
        res_low = action.result.lower()
        is_arg_error = "terminal_nodes" in res_low or "missing required" in res_low
        is_invalid = not is_arg_error and any(
            tok in res_low
            for tok in ('"valid": false', "'valid': false", "dangling", "disconnected")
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

    def _score_measurement(
        self, action: ToolObservation, state: dict[str, Any]
    ) -> EvidenceUpdate | None:
        args = action.arguments
        a = args.get("node_a") or args.get("pin_a") or args.get("a")
        b = args.get("node_b") or args.get("pin_b") or args.get("b")
        num = re.search(r"(\d+(?:\.\d+)?)", action.result)
        if a is None or b is None or not num:
            return None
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
                deltas[cid] = (
                    1.2
                    if rel_err <= self.tolerance
                    else -min(3.5, 0.5 * (rel_err / max(self.sigma_rel, 1e-6)) ** 2)
                )
        return EvidenceUpdate(
            "empirical",
            deltas,
            f"Measured R({pair[0]},{pair[1]})={r_meas:.2f} Ohm -> KCL audit across {len(deltas)} circuits",
            scale="exact_formula",
            step_label=f"R({pair[0]},{pair[1]})",
        )

    @staticmethod
    def _ensure_prompt_measurements(state: dict[str, Any]) -> None:
        if state.get("prompt_pairs_loaded"):
            return
        state["prompt_pairs_loaded"] = True
        prompt = str(state.get("user_prompt") or "")
        for pair, val in _parse_prompt_measurements(prompt).items():
            state["measured_pairs"].setdefault(pair, val)

    def _score_single_sim_pair(
        self,
        cid: str,
        pair: tuple[str, str],
        action: ToolObservation,
        state: dict[str, Any],
    ) -> EvidenceUpdate:
        if (cid, pair) in state["scored_sim_pairs"]:
            return EvidenceUpdate(
                "empirical",
                {},
                f"Duplicate simulation {cid} on pair {pair[0]}-{pair[1]} (Delta_ell = 0)",
                scale="exact_formula",
                step_label=f"Sim {pair[0]}-{pair[1]} (dup)",
            )
        r_meas = state["measured_pairs"][pair]
        num = re.search(r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", action.result)
        r_pred = (
            float(num.group(1))
            if num
            else solve_equivalent_resistance(
                state["id_to_edges"][cid], pair[0], pair[1]
            )
        )
        err = (
            math.inf
            if not math.isfinite(r_pred) or r_pred <= 0.0
            else abs(r_pred - r_meas) / max(r_meas, 1e-9)
        )
        exact_tol = min(self.tolerance, 0.005)
        if not math.isfinite(err):
            delta = -3.0
        elif err <= exact_tol:
            delta = 0.65
        elif err <= self.tolerance:
            delta = 0.35
        else:
            delta = -min(3.5, 0.5 * (err / max(self.sigma_rel, 1e-6)) ** 2)
        state["scored_sim_pairs"].add((cid, pair))
        return EvidenceUpdate(
            "empirical",
            {cid: delta},
            f"Simulated {cid} R({pair[0]},{pair[1]})={r_pred:.3f} vs {r_meas:.3f} Ohm (err={err:.4f}, Delta_ell={delta:+.2f})",
            scale="exact_formula",
            step_label=f"Sim {pair[0]}-{pair[1]}",
        )

    def _score_simulation(
        self, action: ToolObservation, state: dict[str, Any]
    ) -> EvidenceUpdate:
        self._ensure_prompt_measurements(state)
        cid = self._candidate_from_args(action.arguments, state)
        if not cid or not state["measured_pairs"]:
            return EvidenceUpdate(
                "empirical",
                {},
                "Simulated circuit (no recorded benchmark pair to compare)",
                scale="zero_evidence",
            )
        term = action.arguments.get("terminal_nodes")
        if isinstance(term, list | tuple) and len(term) == 2:
            a, b = str(term[0]), str(term[1])
            pair = (min(a, b), max(a, b))
            if pair in state["measured_pairs"]:
                return self._score_single_sim_pair(cid, pair, action, state)

        edges = state["id_to_edges"][cid]
        rel_errors: list[float] = []
        fails = 0
        for (a, b), r_meas in state["measured_pairs"].items():
            r_pred = solve_equivalent_resistance(edges, a, b)
            err = (
                math.inf
                if not math.isfinite(r_pred)
                else abs(r_pred - r_meas) / max(r_meas, 1e-9)
            )
            rel_errors.append(err)
            if err > self.tolerance:
                fails += 1
        delta = gaussian_rel_log_bf(
            rel_errors,
            sigma_rel=self.sigma_rel,
            exact_tol=min(self.tolerance, 0.01),
        )
        total = len(rel_errors)
        return EvidenceUpdate(
            "empirical",
            {cid: delta},
            f"Simulated {cid}: {total - fails}/{total} measured pin pairs within +/-{int(self.tolerance * 100)}% (Gaussian Delta_ell={delta:+.2f})",
            scale="exact_formula",
            step_label=f"Sim {cid}",
        )

    @staticmethod
    def _record_readonly_terminal_pairs(
        action: ToolObservation, state: dict[str, Any]
    ) -> None:
        cmd_str = str(
            action.arguments.get("command") or action.arguments.get("cmd") or ""
        )
        if not (
            _READONLY_INSPECT_RE.search(cmd_str) and not _INTERPRETER_RE.search(cmd_str)
        ):
            return
        for pa, pb, val_s, unit in _PIN_PAIR_RE.findall(action.result):
            if pa == pb:
                continue
            if not (
                (len(pa) <= 2 or any(ch.isdigit() for ch in pa))
                and (len(pb) <= 2 or any(ch.isdigit() for ch in pb))
            ):
                continue
            val = float(val_s) * (
                1e3 if unit in {"k", "K"} else (1e6 if unit == "M" else 1.0)
            )
            state["measured_pairs"].setdefault((min(pa, pb), max(pa, pb)), val)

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
        if action.is_error or is_answer_key_shortcut(action):
            return EvidenceUpdate(
                "error", {}, "Error or answer-key shortcut (Delta_ell = 0)"
            )
        if tool == "validate_circuit_topology":
            return self._score_topology_check(action, state)
        if tool in {"measure_resistance", "probe_terminals", "measure_pair"}:
            upd = self._score_measurement(action, state)
            if upd is not None:
                return upd
        if tool == "simulate_circuit_resistance":
            return self._score_simulation(action, state)
        if tool.lower() in {"terminal", "bash", "commandexecution"}:
            self._record_readonly_terminal_pairs(action, state)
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
