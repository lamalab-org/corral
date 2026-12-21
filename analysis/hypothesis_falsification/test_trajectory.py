import json

from .trajectory import timeline


def test_timeline_uses_observations_and_rejects_missing_results():
    messages, log = [], []
    for key in ["sample", "product"]:
        fn = {"name": "measure_pH", "arguments": json.dumps({"label": key})}
        messages.extend(
            [
                {"role": "assistant", "tool_calls": [{"function": fn, "id": key}]},
                {
                    "role": "tool",
                    "name": "measure_pH",
                    "tool_call_id": key,
                    "content": key,
                },
            ]
        )
        log.insert(0, {"tool_name": "measure_pH", "result": key})
    trial = {"messages": messages, "tool_calls": log}
    assert [e.args["label"] for e in timeline(trial, {"measure_pH"})] == [
        "sample",
        "product",
    ]
    messages.pop()
    assert timeline(trial, {"measure_pH"}) is None
