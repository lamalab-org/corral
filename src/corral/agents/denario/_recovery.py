"""Denario 1.0.1 step recovery inside an isolated continuation workspace."""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import pickletools
import re
from pathlib import Path


class _Opaque:
    """Inert stand-in for SDK and cost-report objects. Never import pickle globals."""

    def __new__(cls, *_args):
        return super().__new__(cls)

    def __setstate__(self, state):
        self.state = state


class _ContextReader(pickle.Unpickler):
    def find_class(self, module, name):
        # Even reducers such as NumPy's _reconstruct only get an inert object.
        # The workspace can be written by generated code. It is not trusted.
        if (module, name) in {
            ("autogen.agentchat.group.context_variables", "ContextVariables"),
            ("pandas.core.frame", "DataFrame"),
            ("pandas.core.internals.managers", "BlockManager"),
            ("pandas._libs.internals", "_unpickle_block"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("builtins", "slice"),
            ("pandas.core.indexes.base", "_new_Index"),
            ("pandas.core.indexes.base", "Index"),
        }:
            return _Opaque
        raise ValueError("Unexpected object in Denario checkpoint")


def read_context(path, digest):
    """Extract plain context data, discarding the SDK's pandas cost table."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Denario context checksum mismatch")
    # Extension codes can consult the interpreter's extension cache directly.
    if any(op.name.startswith("EXT") for op, _, _ in pickletools.genops(raw)):
        raise ValueError("Unsupported Denario checkpoint extension")
    obj = _ContextReader(io.BytesIO(raw)).load()
    data = obj.state["__dict__"]["data"]
    data.pop("cost_dataframe", None)
    return json.loads(json.dumps(data, allow_nan=False))


def recovery_config(workspace, saved, messages, spec):
    """Validate a fork just after the step's initial native status result."""
    if set(spec) != {"step", "prior_calls", "call_limit", "context_sha256"}:
        raise ValueError("Invalid Denario recovery fields")
    for field in ("step", "prior_calls", "call_limit"):
        if type(spec[field]) is not int or spec[field] <= 0:
            raise ValueError(f"Invalid Denario recovery {field}")
    step = spec["step"]
    if spec["prior_calls"] >= spec["call_limit"]:
        raise ValueError("No calls left for Denario recovery")
    if saved.get("phase") != "experiment":
        raise ValueError("Denario recovery requires the experiment phase")
    project = workspace / Path(saved["project_dir"]).name
    if (
        not re.fullmatch(r"denario-[0-9a-f]{32}", project.name)
        or project.resolve() != project
    ):
        raise ValueError("Invalid Denario project directory")
    base = project / "experiment_generation_output"
    context = base / "context" / f"context_step_{step - 1}.pkl"
    expected = [context, base / "planning" / "final_plan.json"]
    expected.extend(
        project / "input_files" / name
        for name in ("data_description.md", "idea.md", "methods.md")
    )
    if any(
        p.resolve() != p or not p.is_file() or not p.stat().st_size for p in expected
    ):
        raise ValueError("Missing or unsafe Denario recovery files")
    if (project / "input_files/results.md").exists() or (
        context.parent / f"context_step_{step}.pkl"
    ).exists():
        raise ValueError("Denario workspace has advanced beyond this step")
    if hashlib.sha256(context.read_bytes()).hexdigest() != spec["context_sha256"]:
        raise ValueError("Denario context checksum mismatch")
    requests = [
        m["sdk_event"]
        for m in messages
        if m.get("sdk_event", {}).get("type") == "model_request"
    ]
    if not requests or len(requests) > spec["prior_calls"]:
        raise ValueError("Invalid Denario request count")
    finished = sum(
        m.get("sdk_event", {}).get("type") == "native_step_finished" for m in messages
    )
    if finished != step - 1 or any(m.get("status_code") == 400 for m in messages):
        raise ValueError("Denario recovery needs a clean step boundary")
    request = requests[-1]
    controller = "control" if step == 1 else "control_starter"
    tool = "record_status" if step == 1 else "record_status_starter"
    if (
        request["agent"] != controller
        or request["request"]["model"] != saved["denario_model"]
    ):
        raise ValueError("Expected the first controller turn of the interrupted step")
    (reply,) = (m for m in messages if m.get("request_id") == request["request_id"])
    (call,) = reply["model_output"]["tool_calls"]
    result = messages[-1]
    if (
        reply.get("status_code") != 200
        or reply.get("is_error")
        or call["function"]["name"] != tool
        or result.get("role") != "tool"
        or result.get("name") != tool
        or result.get("tool_call_id") != call["id"]
        or not result.get("sdk_native")
        or result.get("is_error")
        or not re.search(rf"Step number:\*\*\s*{step} out of \d+", result["content"])
    ):
        raise ValueError("Expected a complete Denario step handoff")
    return project, {
        "step": step,
        "context_sha256": spec["context_sha256"],
        "controller": controller,
        "request": request["request"],
        "endpoint": request["endpoint"],
        "output": reply["model_output"],
        "result": result["content"],
    }
