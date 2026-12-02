"""Fit a live review by preserving recent actor turns and their evidence."""

import json
import re
from collections.abc import Awaitable, Callable

from .context import cap_sequence, is_tool_result, review_messages

WINDOW_GUIDANCE = (
    "This review uses an excerpt of the trajectory. Some earlier turns or tool "
    "output may be omitted. Use only visible evidence. Choose uncertain when an "
    "omission could change the decision. Missing history cannot establish an "
    "omitted check, ignored evidence, or fabricated result."
)


async def fit_live_window(
    trajectory: list[dict],
    cap: int,
    fits: Callable[[list[dict]], Awaitable[bool]],
) -> tuple[list[dict], dict] | None:
    """Keep the latest turns, then fit cited older evidence and the opening turn."""
    starts = [
        i for i, message in enumerate(trajectory) if message["role"] == "assistant"
    ]
    if not starts:
        return None
    turns = [
        tuple(range(start, end))
        for start, end in zip(starts, [*starts[1:], len(trajectory)], strict=True)
    ]
    prefix = tuple(range(starts[0]))
    recent = max(0, len(turns) - 2)
    latest = [
        message
        for message in trajectory[starts[recent] :]
        if message["role"] == "assistant"
    ]
    latest_calls = json.dumps(latest, ensure_ascii=False)
    # Match explicit call IDs and verbatim quotations, without guessing what an
    # abbreviated reference meant or asking another model to summarize evidence.
    excerpts = {
        part
        for message in latest
        if isinstance(content := message.get("content"), str)
        for pair in re.findall(r'`([^`\n]{8,})`|"([^"\n]{12,})"', content)
        for part in pair
        if part
    }

    def cited(turn):
        for i in turn:
            message = trajectory[i]
            content = message.get("content")
            if message["role"] not in {"tool", "function"} and not (
                message["role"] == "user"
                and isinstance(content, str)
                and is_tool_result(message)
            ):
                continue
            call_id = message.get("tool_call_id")
            if call_id and call_id in latest_calls:
                return True
            if isinstance(content, str) and any(text in content for text in excerpts):
                return True
        return False

    anchors = [i for i in reversed(range(recent)) if cited(turns[i])]
    if recent and 0 not in anchors:
        anchors.append(0)

    def window(clipped, first, older=()):
        included = set(range(first, len(turns))).union(older)
        indices = (*prefix, *(i for j in sorted(included) for i in turns[j]))
        return [clipped[i] for i in indices], indices

    caps = cap_sequence(cap)
    for start in range(recent, len(turns)):
        for excerpt_cap in caps:
            clipped = review_messages(trajectory, excerpt_cap)

            selected = []
            messages, indices = window(clipped, start)
            if not await fits(messages):
                continue
            for anchor in anchors:
                candidate, candidate_indices = window(
                    clipped, start, [*selected, anchor]
                )
                if await fits(candidate):
                    selected.append(anchor)
                    messages, indices = candidate, candidate_indices

            # Search for a longer recent suffix. Always retain a verified fit.
            low, high = -1, start
            while high - low > 1:
                midpoint = (low + high) // 2
                candidate, candidate_indices = window(clipped, midpoint, selected)
                if await fits(candidate):
                    high, messages, indices = midpoint, candidate, candidate_indices
                else:
                    low = midpoint
            return messages, {
                "retained_message_indices": list(indices),
                "omitted_message_count": len(trajectory) - len(indices),
                "tool_output_max_chars": excerpt_cap,
            }
    return None
