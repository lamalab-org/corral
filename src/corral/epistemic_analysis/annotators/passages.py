"""Short citations to visible transcript passages and recorded tool identities."""

import json
from collections import Counter
from itertools import pairwise

from corral.epistemic_analysis.annotation_transcript import SAVED_FIELDS
from corral.epistemic_analysis.context import current_context

from .graph import _saved_json_members

PASSAGE_CHARS = 160


def _saved_fields(text):
    head, marker, tail = text.rpartition(SAVED_FIELDS)
    if marker:
        try:
            data = json.loads(tail)
        except ValueError:
            pass
        else:
            if isinstance(data, dict):
                return data, tail, len(head) + len(marker)
    return {}, "", len(text)


def _call_markers(fields, tail, base):
    """Locate the actual JSON id member of each dispatched call, outside its arguments."""
    if not isinstance(fields.get("tool_calls"), list):
        return []
    markers = []
    decoder = json.JSONDecoder()
    for key, calls, start, _ in _saved_json_members(tail):
        if key != "tool_calls" or not isinstance(calls, list):
            continue
        pos = start + 1
        for _ in calls:
            while tail[pos].isspace() or tail[pos] == ",":
                pos += 1
            call, end = decoder.raw_decode(tail, pos)
            if isinstance(call, dict) and isinstance(call.get("function"), dict):
                for field, value, low, high in _saved_json_members(tail[pos:end]):
                    if field == "id" and isinstance(value, str) and value:
                        markers.append((base + pos + low, base + pos + high, value))
            pos = end
    return markers


def _chunks(text, start, end):
    while start < end:
        stop = min(start + PASSAGE_CHARS, end)
        if stop < end:
            # Prefer a word boundary near the limit without dropping whitespace.
            middle = start + PASSAGE_CHARS // 2
            split = max(text.rfind(ch, middle, stop) for ch in (" ", "\n"))
            if split >= middle:
                stop = split + 1
        yield start, stop
        start = stop


class PassageWindow:
    def __init__(self, messages, start, end):
        self.messages = []
        self.support = {}
        self.calls = {}
        self.results = {}
        context = current_context()
        for index in range(start, end):
            message = messages[index]
            text = message["content"]
            fields, tail, base = _saved_fields(text)
            markers = (
                _call_markers(fields, tail, base)
                if message["role"] == "assistant"
                else []
            )
            marker_ids = {(left, right): cid for left, right, cid in markers}
            passages = {}
            entry = {"msg_idx": index, "role": message["role"], "passages": passages}
            if context and messages is context.view.messages:
                mapping = context.view.mappings[index]
                ranges = [
                    (r["view_start"], r["view_end"], r["original_start"])
                    for r in mapping["retained_ranges"]
                ]
                result_id = mapping.get("tool_identity", {}).get("tool_call_id")
                is_result = mapping["is_tool_result"]
            else:
                ranges = [(0, len(text), 0)]
                result_id = None
                is_result = message["role"] in ("tool", "function")
            result_id = (
                result_id or message.get("tool_call_id") or fields.get("tool_call_id")
            )
            if is_result and isinstance(result_id, str) and result_id:
                self.results[index] = entry["result_call_id"] = result_id
            for lo, hi, original in ranges:
                boundaries = {lo, hi}
                for left, right, _ in markers:
                    if lo <= left < right <= hi:
                        boundaries.update((left, right))
                ordered = sorted(boundaries)
                for left, right in pairwise(ordered):
                    for a, b in _chunks(text, left, right):
                        offset = original + a - lo
                        pid = f"m{index}:{offset}"
                        quote = passages[pid] = text[a:b]
                        self.support[pid] = {
                            "msg_idx": index,
                            "start": offset,
                            "end": offset + b - a,
                            "quote": quote,
                        }
                        if (a, b) in marker_ids:
                            cid = self.calls[pid] = marker_ids[a, b]
                            entry.setdefault("dispatch_ids", {})[pid] = cid
            self.messages.append(entry)
        self.dispatch_counts = Counter(self.calls.values())
        self.result_counts = Counter(self.results.values())

    def resolve(self, item):
        ids = item.pop("passage_ids", None)
        if (
            not isinstance(ids, list)
            or not ids
            or not all(isinstance(p, str) and p in self.support for p in ids)
        ):
            return False
        item["support"] = [self.support[p].copy() for p in dict.fromkeys(ids)]
        return True

    def call_ids(self, node):
        ids = set()
        for s in node["support"]:
            pid = f"m{s['msg_idx']}:{s.get('start')}"
            if pid in self.calls and self.support[pid]["quote"] == s["quote"]:
                ids.add(self.calls[pid])
        return ids

    def edge_issue(self, edge, src, dst):
        cited = {s["msg_idx"] for s in edge["support"]}
        if (
            edge["relation"] == "informs"
            and src["type"] == "E"
            and dst["type"] == "J"
            and (
                src["time"] > dst["time"]
                or not any(s in dst["support"] for s in edge["support"])
            )
        ):
            return "missing the judgment passage"
        if edge["relation"] == "observes":
            if src["time"] >= dst["time"]:
                return "result precedes its test"
            call_ids = self.call_ids(src)
            result_id = self.results.get(dst["time"])
            if result_id or call_ids:
                if call_ids != {result_id}:
                    return "tool-call ID mismatch or ungrounded invocation"
                if (
                    self.dispatch_counts[result_id] != 1
                    or self.result_counts[result_id] != 1
                ):
                    return "ambiguous tool-call ID"
                # Cite the verified invocation and the model-selected evidence.
                sid = next(
                    s
                    for s in src["support"]
                    if self.calls.get(f"m{s['msg_idx']}:{s.get('start')}") == result_id
                )
                observation = next(
                    (s for s in edge["support"] if s["msg_idx"] == dst["time"]), None
                )
                if observation is None:
                    return "missing the result passage"
                edge["support"] = [sid.copy(), observation]
                edge["time"] = src["time"]
                edge["tool_call_id"] = result_id
            elif not {src["time"], dst["time"]}.issubset(cited):
                return "missing test or result passage on an ID-less trace"
        return None
