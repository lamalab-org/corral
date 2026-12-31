"""Opt-in Claude Messages transport for Denario's Chat Completions clients."""

from __future__ import annotations

import json


def _content(value):
    if isinstance(value, list):
        blocks = []
        for part in value:
            if part["type"] == "text":
                if part["text"].strip():
                    blocks.append({"type": "text", "text": part["text"]})
            elif part["type"] == "image_url":
                url = part["image_url"]["url"]
                if url.startswith("data:"):
                    media, data = url[5:].split(";base64,", 1)
                    source = {"type": "base64", "media_type": media, "data": data}
                else:
                    source = {"type": "url", "url": url}
                blocks.append({"type": "image", "source": source})
            else:
                raise ValueError(f"Unsupported Claude content: {part['type']}")
        return blocks
    return [{"type": "text", "text": value}] if value and value.strip() else []


def messages_request(body, *, agent):
    """Translate a single buffered turn, keeping the prefix stable between calls."""
    if body.get("n", 1) != 1:
        raise ValueError("Denario requires one completion")
    for key in ("seed", "frequency_penalty", "presence_penalty"):
        if body.get(key) is not None:
            raise ValueError(f"Claude Messages does not support {key}")
    request = {
        "model": body["model"],
        "max_tokens": body.get("max_completion_tokens")
        or body.get("max_tokens")
        or 16384,
    }
    # These are the two roles whose conversations repeatedly grow in place.
    # The other roles mostly rebuild their prompts and incur cold writes.
    if agent in {"engineer", "researcher"}:
        request["cache_control"] = {"type": "ephemeral"}
    for key in ("temperature", "top_p"):
        if body.get(key) is not None:
            request[key] = body[key]
    if stop := body.get("stop"):
        request["stop_sequences"] = [stop] if isinstance(stop, str) else stop
    output = {}
    if effort := body.get("reasoning_effort"):
        output["effort"] = effort
    if fmt := body.get("response_format"):
        if fmt["type"] != "json_schema":
            raise ValueError("Claude Messages requires a JSON schema")
        output["format"] = {
            "type": "json_schema",
            "schema": fmt["json_schema"]["schema"],
        }
    if output:
        request["output_config"] = output
    if body.get("tools"):
        tools = []
        for item in body["tools"]:
            fn = item["function"]
            tools.append(
                {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "input_schema": fn.get(
                        "parameters", {"type": "object", "properties": {}}
                    ),
                }
            )
        request["tools"] = tools
        choice = body.get("tool_choice") or "auto"
        if isinstance(choice, dict):
            choice = {"type": "tool", "name": choice["function"]["name"]}
        else:
            choice = {"type": "any" if choice == "required" else choice}
        if choice["type"] != "none" and body.get("parallel_tool_calls") is False:
            choice["disable_parallel_tool_use"] = True
        request["tool_choice"] = choice

    messages = []
    system = []
    pending = set()
    historical_tools = set()
    for msg in body["messages"]:
        role = msg["role"]
        if role in ("system", "developer"):
            if messages:
                raise ValueError("Claude requires leading system instructions")
            system.extend(_content(msg["content"]))
            continue
        if role == "tool":
            cid = msg["tool_call_id"]
            if cid not in pending:
                raise ValueError("Unexpected Claude tool result")
            pending.remove(cid)
            role = "user"
            blocks = [
                {
                    "type": "tool_result",
                    "tool_use_id": cid,
                    "content": msg.get("content") or "",
                }
            ]
        else:
            if pending or role not in ("assistant", "user"):
                raise ValueError("Invalid Claude conversation order")
            blocks = _content(msg.get("content"))
            for call in msg.get("tool_calls") or []:
                fn = call["function"]
                if role != "assistant" or call["id"] in pending:
                    raise ValueError("Invalid Claude tool call")
                pending.add(call["id"])
                historical_tools.add(fn["name"])
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": fn["name"],
                        "input": json.loads(fn["arguments"] or "{}"),
                    }
                )
        if not blocks:
            continue
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": role, "content": blocks})
    if (
        pending
        or not messages
        or messages[0]["role"] != "user"
        or messages[-1]["role"] != "user"
    ):
        raise ValueError("Incomplete Claude conversation")
    if system:
        request["system"] = system
    if historical_tools and "tools" not in request:
        # Planner turns can contain another role's tool history but have no
        # tools of their own. Declare that history without granting new calls.
        request["tools"] = [
            {"name": name, "input_schema": {"type": "object", "properties": {}}}
            for name in sorted(historical_tools)
        ]
        request["tool_choice"] = {"type": "none"}
    request["messages"] = messages
    return request


def chat_completion(data):
    """Return one OpenAI-style response including all three input billing buckets."""
    if data["type"] != "message" or data["role"] != "assistant":
        raise ValueError("Invalid Claude message")
    text = []
    calls = []
    for block in data["content"]:
        if block["type"] == "text":
            text.append(block["text"])
        elif block["type"] == "tool_use":
            calls.append(
                {
                    "id": block["id"],
                    "type": "function",
                    "function": {
                        "name": block["name"],
                        "arguments": json.dumps(block["input"], ensure_ascii=False),
                    },
                }
            )
    message = {"role": "assistant", "content": "".join(text)}
    if calls:
        message["tool_calls"] = calls
        message["content"] = message["content"] or None
    usage = data["usage"]
    read = usage.get("cache_read_input_tokens", 0)
    write = usage.get("cache_creation_input_tokens", 0)
    inputs = usage["input_tokens"] + read + write
    outputs = usage["output_tokens"]
    finish = {
        "max_tokens": "length",
        "model_context_window_exceeded": "length",
        "refusal": "content_filter",
    }.get(data["stop_reason"], "tool_calls" if calls else "stop")
    return {
        "id": data["id"],
        "model": data["model"],
        "object": "chat.completion",
        "created": 0,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": inputs,
            "completion_tokens": outputs,
            "total_tokens": inputs + outputs,
            "prompt_tokens_details": {"cached_tokens": read},
            "cache_read_input_tokens": read,
            "cache_creation_input_tokens": write,
        },
    }
