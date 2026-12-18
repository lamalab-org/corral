"""Offline tests for the opt-in Claude bridge and Denario step recovery."""

from __future__ import annotations

import asyncio
import hashlib
import json
import pickle
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from tests.agents.test_denario import fake_worker

from corral.agents import DenarioAgent
from corral.agents.denario._anthropic import messages_request
from corral.agents.denario._bridge import Bridge, completion_event
from corral.agents.denario._recovery import read_context, recovery_config

MODEL = "claude-opus-4-7"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def bridge():
    config = {
        "model": MODEL,
        "provider": "anthropic",
        "anthropic_prompt_caching": True,
        "model_settings": {"reasoning_effort": "medium"},
        "tools": [],
    }
    instance = Bridge(config, None, None)
    try:
        yield instance
    finally:
        instance.server.server_close()


@pytest.mark.parametrize("streaming", [True, False])
def test_native_claude_transport(bridge, monkeypatch, streaming):
    agent = DenarioAgent(model=MODEL, anthropic_prompt_caching=True)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    client = httpx.AsyncClient
    events = []

    def respond(request):
        assert str(request.url) == "https://api.anthropic.com/v1/messages"
        assert request.headers["x-api-key"] == "fake"
        assert request.headers["anthropic-version"] == "2023-06-01"
        assert "authorization" not in request.headers
        data = json.loads(request.content)
        assert data["cache_control"] == {"type": "ephemeral"}
        assert data["output_config"] == {"effort": "medium"}
        assert data["tool_choice"] == {
            "type": "tool",
            "name": "measure",
            "disable_parallel_tool_use": True,
        }
        assert data["tools"][0]["input_schema"]["type"] == "object"
        assert data["system"] == [{"type": "text", "text": "Measure."}]
        assert data["max_tokens"] == 16384
        assert "stream" not in data
        return httpx.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "model": MODEL,
                "role": "assistant",
                "stop_reason": "tool_use",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "abc",
                        "name": "measure",
                        "input": {"x": 1},
                    }
                ],
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 5,
                    "cache_creation_input_tokens": 100,
                    "cache_read_input_tokens": 2000,
                },
            },
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(respond), **kw),
    )

    def rpc(kind, **fields):
        events.append(kind)
        if kind == "model_start":
            return asyncio.run(
                agent._request_model(fields["endpoint"], fields["request"])
            )
        assert fields["usage"]["prompt_tokens"] == 2111
        assert fields["usage"]["total_tokens"] == 2116
        assert fields["usage"]["cache_read_input_tokens"] == 2000
        assert fields["usage"]["cache_creation_input_tokens"] == 100
        return None

    monkeypatch.setattr(bridge, "rpc", rpc)
    bridge.agent = "engineer" if streaming else "researcher"
    status, _, body = bridge.model(
        {
            "messages": [
                {"role": "system", "content": "Measure."},
                {"role": "user", "content": "Sample A"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "measure", "parameters": {"type": "object"}},
                }
            ],
            "tool_choice": {"type": "function", "function": {"name": "measure"}},
            "parallel_tool_calls": False,
            "stream": streaming,
        }
    )
    assert status == 200
    msg, usage = completion_event(body, streaming=streaming)
    assert events == ["model_start", "model_end"]
    assert msg["tool_calls"][0]["id"] == "abc"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"x": 1}
    assert usage["prompt_tokens_details"]["cached_tokens"] == 2000


def test_structured_planner_with_tool_history():
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    body = {
        "model": MODEL,
        "max_completion_tokens": 1024,
        "response_format": {"type": "json_schema", "json_schema": {"schema": schema}},
        "messages": [
            {"role": "user", "content": "Run."},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "a", "function": {"name": "prior", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "ok"},
            {"role": "user", "content": "Plan."},
        ],
    }
    result = messages_request(body, agent="planner")
    assert "cache_control" not in result
    assert result["tool_choice"] == {"type": "none"}
    assert result["output_config"]["format"] == {
        "type": "json_schema",
        "schema": schema,
    }
    assert result["max_tokens"] == 1024
    assert result["messages"][-1]["content"] == [
        {"type": "tool_result", "tool_use_id": "a", "content": "ok"},
        {"type": "text", "text": "Plan."},
    ]
    body["messages"][2]["tool_call_id"] = "wrong"
    with pytest.raises(ValueError, match="tool result"):
        messages_request(body, agent="planner")


@pytest.mark.anyio
async def test_no_provider_fallback():
    with pytest.raises(ValueError, match="direct Anthropic"):
        DenarioAgent(
            model="openrouter/anthropic/" + MODEL, anthropic_prompt_caching=True
        )
    agent = DenarioAgent(model=MODEL, anthropic_prompt_caching=True)
    with pytest.raises(ValueError, match="Messages"):
        await agent._request_model("chat/completions", {})
    with pytest.raises(ValueError, match="Messages"):
        await agent._request_model("messages", {"model": MODEL})


@pytest.fixture
def checkpoint(tmp_path):
    project = tmp_path / ("denario-" + "a" * 32)
    base = project / "experiment_generation_output"
    context = base / "context/context_step_0.pkl"
    for path in [
        context,
        base / "planning/final_plan.json",
        *(
            project / "input_files" / name
            for name in ("data_description.md", "idea.md", "methods.md")
        ),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    saved = {
        "phase": "experiment",
        "project_dir": str(project),
        "denario_mode": "native_experiment",
        "denario_model": MODEL,
        "denario_iterations": 4,
        "provider": "anthropic",
    }
    spec = {
        "step": 1,
        "prior_calls": 99,
        "call_limit": 100,
        "context_sha256": hashlib.sha256(context.read_bytes()).hexdigest(),
    }
    req = {
        "model": MODEL,
        "reasoning_effort": "medium",
        "messages": [{"role": "user", "content": "Start."}],
    }
    call = {
        "id": "record",
        "type": "function",
        "function": {"name": "record_status", "arguments": "{}"},
    }
    history = [
        {
            "role": "system",
            "sdk_event": {
                "type": "model_request",
                "agent": "control",
                "request_id": "req",
                "endpoint": "chat/completions",
                "request": req,
            },
        },
        {
            "role": "assistant",
            "request_id": "req",
            "status_code": 200,
            "model_output": {
                "role": "assistant",
                "content": None,
                "tool_calls": [call],
            },
        },
        {
            "role": "tool",
            "tool_call_id": "record",
            "name": "record_status",
            "sdk_native": True,
            "content": "**Step number:** 1 out of 5.",
        },
    ]
    return tmp_path, saved, history, spec


def test_controller_replayed_locally_once(checkpoint, bridge):
    _, bridge.recovery = recovery_config(*checkpoint)
    bridge.agent = "control"
    req = bridge.recovery["request"]
    with pytest.raises(ValueError, match="differs"):
        bridge.model(dict(req, messages=[{"role": "user", "content": "Different."}]))
    status, _, body = bridge.model(req)
    assert status == 200
    assert json.loads(body)["choices"][0]["message"] == checkpoint[2][1]["model_output"]
    with pytest.raises(ValueError, match="differs"):
        bridge.model(req)
    with pytest.raises(RuntimeError, match="diverged"):
        bridge.rpc("messages", messages=[dict(checkpoint[2][-1], content="wrong")])
    bridge.rpc("messages", messages=[checkpoint[2][-1]])
    assert bridge.recovery is None


def test_refuse_damaged_or_exhausted_checkpoint(checkpoint):
    wd, saved, messages, spec = checkpoint
    with pytest.raises(ValueError, match="checksum"):
        recovery_config(wd, saved, messages, dict(spec, context_sha256="0" * 64))
    with pytest.raises(ValueError, match="No calls"):
        recovery_config(wd, saved, messages, dict(spec, prior_calls=100))
    messages[-1]["is_error"] = True
    with pytest.raises(ValueError, match="complete Denario"):
        recovery_config(*checkpoint)


def test_checkpoint_cannot_request_arbitrary_globals(tmp_path):
    path = tmp_path / "context.pkl"
    data = pickle.dumps(print)
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Unexpected object"):
        read_context(path, hashlib.sha256(data).hexdigest())


@pytest.mark.anyio
@pytest.mark.parametrize("credit_error", [True, False])
async def test_recovery_budget_and_credit_stop(monkeypatch, checkpoint, credit_error):
    wd, saved, history, spec = checkpoint
    session = SimpleNamespace(
        submission=None,
        native_tool_workspace=wd,
        get_agent_state=lambda _: saved,
        prompt="Measure.",
        messages=history,
        tools=[],
        iteration_limit=100,
        set_agent_state=AsyncMock(),
        record_message=AsyncMock(),
    )
    agent = DenarioAgent(
        model=MODEL, anthropic_prompt_caching=True, denario_recovery=spec
    )
    program = """
assert config["recovery"]["step"] == 1
rpc("model_start",id="1")
rpc("model_end",id="1",agent="engineer",input=[],message={"role":"assistant","content":CONTENT},
    usage=USAGE,is_error=ERROR)
model(2)
"""
    usage = (
        {}
        if credit_error
        else {
            "prompt_tokens": 21,
            "completion_tokens": 2,
            "cache_creation_input_tokens": 10,
            "cache_read_input_tokens": 7,
        }
    )
    content = "Your credit balance is too low" if credit_error else "ok"
    fake_worker(
        monkeypatch,
        agent,
        program.replace("CONTENT", repr(content))
        .replace("ERROR", repr(credit_error))
        .replace("USAGE", repr(usage)),
    )
    result = await agent.run_session(session)
    assert result.status == ("agent_failure" if credit_error else "iteration_limit")
    assert result.metadata["new_call_limit"] == 1
    assert result.metadata["cache_read_input_tokens"] == (0 if credit_error else 7)
    assert result.metadata["cache_creation_input_tokens"] == (0 if credit_error else 10)
    agent._request_model.assert_awaited_once()
