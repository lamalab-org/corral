"""Cover oversized submission traces with overlapping evidence windows."""

from dataclasses import asdict

from corral.epistemic_analysis.schema import content_hash

from .local import _live_questions


def materialize(trace, plan):
    if (
        content_hash(trace) != plan["trace_hash"]
        or trace[-1].get("name") != "submission_proposal"
    ):
        raise ValueError("Window plan does not match the saved proposal")
    if plan["windows"] and "message_start" in plan["windows"][0]:
        windows = []
        covered = 0
        last = len(trace) - 1
        for w in plan["windows"]:
            lo, hi = w["message_start"], w["message_stop"]
            if not 0 <= lo <= covered < hi <= last:
                raise ValueError("Incomplete message coverage")
            indices = [*range(lo, hi), last]
            windows.append(
                (
                    [trace[i] for i in indices],
                    {**w, "retained_message_indices": indices},
                )
            )
            covered = hi
        if covered != last:
            raise ValueError("Proposal window omits trailing evidence")
        return windows
    ends = {}
    windows = []
    for window in plan["windows"]:
        messages = list(trace)
        seen = set()
        for span in window["tool_excerpts"]:
            i, lo, hi = span["message_index"], span["char_start"], span["char_end"]
            if i in seen or not 0 <= i < len(trace) or trace[i]["role"] != "tool":
                raise ValueError("Invalid tool result in proposal window")
            seen.add(i)
            original = trace[i]["content"]
            if not (0 <= lo <= ends.get(i, 0) < hi <= len(original)):
                raise ValueError(
                    "Proposal windows leave a gap or duplicate a whole range"
                )
            messages[i] = {**trace[i], "content": original[lo:hi]}
            ends[i] = hi
        windows.append(
            (messages, {**window, "retained_message_indices": list(range(len(trace)))})
        )
    if not ends or any(end != len(trace[i]["content"]) for i, end in ends.items()):
        raise ValueError("Proposal windows omit tool evidence")
    return windows


async def plan_revision(decisions, provider, checks, state):
    trace = state["messages"]
    limit = min(
        provider.config.context_tokens - provider.config.output_tokens,
        decisions.config.max_request_tokens or provider.config.context_tokens,
    )

    async def count(messages, partial):
        body = provider.question_body(
            decisions.model,
            {**state, "messages": messages},
            _live_questions(checks, partial),
        )
        return await provider.count(body)

    count_field = (
        "native_input_tokens"
        if provider.config.token_endpoint
        else "estimated_input_tokens"
    )
    full = await count(trace, False)
    plan = {
        "trace_hash": content_hash(trace),
        "full_input_tokens": full,
        "windows": [],
        "limit": limit,
        "checks": [c.name for c in checks],
    }
    if full <= limit:
        return plan
    bulk = sorted(
        (
            i
            for i, msg in enumerate(trace)
            if msg["role"] == "tool"
            and isinstance(msg.get("content"), str)
            and len(msg["content"]) > 1024
        ),
        key=lambda i: len(trace[i]["content"]),
        reverse=True,
    )
    parts = 2
    while bulk and parts <= min(len(trace[i]["content"]) for i in bulk):
        # Prefer two windows and slice as few tool results as possible.
        sizes = range(1, len(bulk) + 1) if parts == 2 else [len(bulk)]
        for size in sizes:
            windows = [{"tool_excerpts": []} for _ in range(parts)]
            for i in sorted(bulk[:size]):
                length = len(trace[i]["content"])
                overlap = min(256, length // (parts * 4))
                for j, win in enumerate(windows):
                    lo = max(0, length * j // parts - overlap)
                    hi = min(length, length * (j + 1) // parts + overlap)
                    win["tool_excerpts"].append(
                        {
                            "message_index": i,
                            "char_start": lo,
                            "char_end": hi,
                            "source_chars": length,
                        }
                    )
            plan["windows"] = windows
            for win, (messages, _) in zip(
                windows, materialize(trace, plan), strict=True
            ):
                win[count_field] = await count(messages, True)
                if win[count_field] > limit:
                    break
            else:
                return plan
        # If even the nonsliced evidence exceeds the limit, smaller excerpts cannot help.
        scaffold = [
            {**m, "content": ""} if i in bulk else m for i, m in enumerate(trace)
        ]
        if await count(scaffold, True) >= limit:
            break
        parts *= 2
    # When the surrounding turns are themselves too large, retain the proposal
    # in every window and cover the preceding messages in overlapping ranges.
    cursor = 0
    last = len(trace) - 1
    plan["windows"] = []
    while cursor < last:
        low, high = cursor + 1, last
        stop = cursor
        while low <= high:
            mid = (low + high) // 2
            n = await count([*trace[cursor:mid], trace[last]], True)
            if n <= limit:
                stop, tokens, low = mid, n, mid + 1
            else:
                high = mid - 1
        if stop == cursor:
            raise ValueError(
                "One complete message and the proposal exceed the decision context"
            )
        plan["windows"].append(
            {
                "message_start": cursor,
                "message_stop": stop,
                count_field: tokens,
            }
        )
        if stop == last:
            return plan
        cursor = stop - 1 if stop > cursor + 1 else stop
    raise ValueError("The proposal alone exceeds the decision context")


def validate_verdicts(verdicts, checks, provider):
    if [v.name for v in verdicts] != [check.name for check in checks]:
        raise ValueError("Incomplete submission assessment")
    for verdict, check in zip(verdicts, checks, strict=True):
        if verdict.status not in check.statuses:
            raise ValueError(f"Unexpected status for {check.name}: {verdict.status}")
        if provider == "knowline" and not verdict.probabilities:
            raise ValueError(f"Missing native distribution for {check.name}")


async def assess_proposal(decisions, client, checks, trace, task, available_tools):
    state = {"messages": trace, "trace_context": client.public_context}
    if available_tools is not None:
        state["available_tools"] = available_tools
    plan = await plan_revision(decisions, client.provider, checks, state)
    full_tokens = plan["full_input_tokens"]
    windows = materialize(trace, plan) if plan["windows"] else []
    if not windows:
        verdicts, verification = await decisions._assess_patterns(
            client, checks, trace, task, available_tools
        )
        return verdicts, verification, []
    evidence = []
    results = []
    for messages, span in windows:
        start = len(client.exchanges)
        verdicts, verification = await decisions._assess_patterns(
            client, checks, messages, task, available_tools, window=span
        )
        validate_verdicts(verdicts, checks, client.provider.config.provider)
        evidence.append(
            {
                **span,
                "full_input_tokens": full_tokens,
                "checks": [asdict(v) for v in verdicts],
                "decision_exchanges": [x["exchange"] for x in client.exchanges[start:]],
                "verification": verification,
            }
        )
        results.append(verdicts)

    # Never average away a source-verified finding. Preserve every individual
    # decision and its distribution, including disagreements, in the gate report.
    def rank(v):
        return (
            bool(v.explanation_supported),
            bool(v.selected),
            v.status == "uncertain",
            v.status == "resolved"
            if client.provider.config.provider == "openai"
            else False,
            v.confidence or 0,
        )

    combined = tuple(max(group, key=rank) for group in zip(*results, strict=True))
    return combined, None, evidence
