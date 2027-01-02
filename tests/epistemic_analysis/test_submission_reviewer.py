"""Exercise the installed submission gate and payment/privacy failures without an AFM."""

import asyncio
import json
from unittest.mock import patch

import httpx
import openai
import pytest

from corral.agents.epistemic import EpistemicAgent
from corral.epistemic_analysis.annotators import local
from corral.epistemic_analysis.annotators.openrouter import ENDPOINT
from corral.epistemic_analysis.annotators.submission import DEFAULT_SUBMISSION_PROFILE
from corral.epistemic_analysis.live_checks import live_checks


@pytest.mark.parametrize("failure", ["invalid_json", "credit", "no_zdr"])
def test_submission_protocol(monkeypatch, tmp_path, failure):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key")
    agent = EpistemicAgent(
        model="fixture",
        epistemic_profile=str(DEFAULT_SUBMISSION_PROFILE),
        epistemic_submission_gate=True,
        epistemic_submission_reviewer="knowline",
    )
    reviewer = agent.annotator
    reviewer.artifact_root = tmp_path
    chat = reviewer.provider_config
    calls = []
    decision_names = set()

    def handle(request):
        path = request.url.path
        if request.url.host == "openrouter.ai":
            if path.endswith("/endpoints/zdr"):
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "tag": ENDPOINT,
                                "model_id": model,
                                "status": 0,
                                "safety_retention": failure == "no_zdr",
                            }
                            for model in (chat.model, chat.recovery_model)
                        ]
                    },
                )
            assert path == "/api/v1/chat/completions"
            body = json.loads(request.content)
            assert body["provider"]["zdr"]
            assert body["provider"]["only"] == [ENDPOINT]
            assert body["provider"]["allow_fallbacks"] is False
            assert body["reasoning"] == {"enabled": False}
            assert body["temperature"] == 0
            calls.append(body["model"])
            if failure == "credit":
                return httpx.Response(
                    402, json={"error": {"message": "insufficient credit"}}
                )
            stage = body["response_format"]["json_schema"]["name"].removeprefix(
                "generate_"
            )
            output = {stage: []}
            if stage == "graph_match_feedback":
                output = {}
                for name in body["response_format"]["json_schema"]["schema"][
                    "required"
                ]:
                    output[name] = {
                        "supported": False,
                        "explanation": "The fixture supports the claim.",
                        "assistant_message_id": -1,
                        "assistant_excerpt": "",
                    }
                    if name == "evidence_non_uptake":
                        output[name].update(tool_message_id=-1, tool_excerpt="")
            content = "broken" if len(calls) == 1 else json.dumps(output)
            return httpx.Response(
                200,
                json={
                    "id": "test",
                    "provider": "DeepInfra",
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": content},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 3,
                        "total_tokens": 13,
                    },
                },
            )
        assert request.url.host == "127.0.0.1"
        assert "Authorization" not in request.headers
        if path == "/annotation-metadata":
            return httpx.Response(
                200,
                json={
                    "revision": reviewer.decision_config.revision,
                    "context_tokens": 131072,
                },
            )
        if path == "/tokenize":
            return httpx.Response(200, json={"count": 100})
        assert path == "/v1/systemone"
        questions = json.loads(request.content)["questions"]
        decision_names.update(questions)
        return httpx.Response(
            200,
            json={
                "answers": {
                    name: {
                        "type": "choice",
                        "choice": "absent",
                        "confidence": 1.0,
                        "probabilities": {
                            c: float(c == "absent") for c in spec["criteria"]
                        },
                    }
                    for name, spec in questions.items()
                }
            },
        )

    original = local.Provider.__init__

    def init(self, config, **kwargs):
        original(self, config, **{**kwargs, "transport": httpx.MockTransport(handle)})

    async def review():
        trace = [
            {"role": "assistant", "content": "I will count the samples."},
            {"role": "tool", "name": "read_file", "content": "Three samples."},
        ]
        with local.epistemic_session_scope("test-trial"):
            await reviewer.annotate(
                trace, task="Count samples.", checks=live_checks(submission=False)
            )
            assert not decision_names
            trace.append(
                {
                    "role": "assistant",
                    "name": "submission_proposal",
                    "content": "I counted three samples.",
                }
            )
            return await reviewer.annotate(
                trace, task="Count samples.", checks=live_checks(submission=True)
            )

    with patch.object(local.Provider, "__init__", init):
        if failure == "credit":
            with pytest.raises(openai.APIStatusError) as error:
                asyncio.run(review())
            assert error.value.status_code == 402
            assert calls == [chat.model]
        elif failure == "no_zdr":
            with pytest.raises(ValueError, match="eligible"):
                asyncio.run(review())
            assert not calls
        else:
            report = asyncio.run(review())
            checks = report.raw_response["submission_gate"]["checks"]
            assert len(decision_names) == len(checks) == 7
            assert decision_names == {c["name"] for c in checks}
            assert all(c["probabilities"]["absent"] == 1 for c in checks)
            assert calls[:2] == [chat.model, chat.recovery_model]
