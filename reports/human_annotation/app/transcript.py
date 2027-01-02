"""Readable views of saved tool calls without changing source coordinates."""

import json
import re

SAVED_FIELDS = "\n[saved message fields]\n"
ACTION = re.compile(
    r"<action>(.*?)</action>\s*<action_input>(.*?)</action_input>", re.DOTALL
)


def _saved_json_members(text):
    """Return exact top-level JSON member bounds, including escaped string values."""
    decoder = json.JSONDecoder()
    position = text.index("{") + 1
    while True:
        while text[position].isspace() or text[position] == ",":
            position += 1
        if text[position] == "}":
            return
        key, position = decoder.raw_decode(text, position)
        while text[position].isspace():
            position += 1
        if text[position] != ":":
            raise ValueError("Invalid saved JSON member")
        position += 1
        while text[position].isspace():
            position += 1
        start = position
        value, position = decoder.raw_decode(text, position)
        yield key, value, start, position


def split_saved_fields(content):
    """Split the saved transcript suffix only when it is a valid object."""
    base, marker, suffix = content.rpartition(SAVED_FIELDS)
    if marker:
        try:
            fields = json.loads(suffix)
        except ValueError:
            pass
        else:
            if isinstance(fields, dict):
                return base, suffix, fields
    return content, "", {}


def call_entries(suffix):
    decoder = json.JSONDecoder()
    for key, value, start, end in _saved_json_members(suffix):
        if key == "function_call" and isinstance(value, dict):
            yield value, start, end
        elif key == "tool_calls" and isinstance(value, list):
            offset = start + 1
            for _ in value:
                while suffix[offset].isspace() or suffix[offset] == ",":
                    offset += 1
                item, next_offset = decoder.raw_decode(suffix, offset)
                yield item, offset, next_offset
                offset = next_offset


def decode_arguments(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def display_message(message):
    content = message["content"]
    base, suffix, fields = split_saved_fields(content)
    if not suffix:
        return message
    view = {"body": base, "calls": [], "has_original": True}
    if message["role"] == "assistant":
        if base.strip() == "null":
            view["body"] = ""
        offset = len(content) - len(suffix)
        for item, start, end in call_entries(suffix):
            if not isinstance(item, dict):
                continue
            function = item.get("function", item)
            if not isinstance(function, dict) or not function.get("name"):
                continue
            view["calls"].append(
                {
                    "name": function["name"],
                    "arguments": decode_arguments(function.get("arguments")),
                    "start": offset + start,
                    "end": offset + end,
                }
            )
        # A ReAct response can contain proposed actions beyond the call that
        # was recorded at this message. Keep the full response selectable in
        # the source view and let the recorded calls and results read in order.
        actions = list(ACTION.finditer(base))
        recorded_names = {call["name"] for call in view["calls"]}
        if len(actions) > 1 and any(
            action[1].strip() in recorded_names for action in actions
        ):
            view["body"] = base[: actions[0].start()]
            view["proposed_action_count"] = len(actions)
    elif message["call_message"] is not None:
        decoded = decode_arguments(base)
        if isinstance(decoded, dict | list):
            view["result"] = decoded
        view["paired_call"] = message["call_message"]
        if fields.get("name"):
            view["tool_name"] = fields["name"]
    return {**message, "display": view}
