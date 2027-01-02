"""Test the token endpoint without loading a model."""

import json


def test_native_token_endpoint_uses_server_renderer_without_model_execution(
    monkeypatch, tmp_path
):
    import importlib
    import io
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    server = importlib.import_module("serve_knowline_benchmark")

    class Handler:
        def do_GET(self):
            raise AssertionError("Unexpected GET fallback")

        def do_POST(self):
            raise AssertionError("Unexpected POST fallback")

        def _send(self, code, value):
            return code, value

    vendor = SimpleNamespace(Handler=Handler, REQUEST_MAX_BYTES=100000)
    server.install_annotation_endpoints(vendor, tmp_path, 1000, "pinned")
    handler = Handler()
    handler.path = "/tokenize"
    body = json.dumps(
        {"state": {"messages": []}, "questions": {"q": {"type": "choice"}}}
    ).encode()
    handler.headers = {"Content-Length": str(len(body))}
    handler.rfile = io.BytesIO(body)
    handler.server = SimpleNamespace(
        engine=SimpleNamespace(
            _render=lambda *args: (
                "prefix",
                {"q": ("native rendered prompt", ["present", "absent"])},
                [],
            ),
            processor=SimpleNamespace(
                encode=lambda text, add_special_tokens: list(text)
            ),
        )
    )
    status, response = handler.do_POST()
    assert status == 200
    assert response["count"] == len("native rendered prompt")
