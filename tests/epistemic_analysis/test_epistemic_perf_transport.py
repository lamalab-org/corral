"""Unit tests for PR 1: transport pooling, sticky replicas, KV key ordering, and actionable filtering."""

from __future__ import annotations

import json
from dataclasses import asdict

import httpx
import pytest
from openai import AsyncOpenAI
from tests.epistemic_analysis.test_decisions import (
    decision_payload,
    explanation_payload,
)
from tests.epistemic_analysis.test_knowline_graph import config
from tests.epistemic_analysis.test_shared_client import chat_config, chat_response

from corral.epistemic_analysis.annotators.local import (
    GraphQuestionClient,
    KnowLineClient,
    LocalMotifAnnotator,
    OpenAIClient,
    ProviderConfig,
    StickyReplicaPool,
)
from corral.epistemic_analysis.decisions import DecisionsAnnotator
from corral.epistemic_analysis.live_checks import live_checks
from corral.epistemic_analysis.motifs import MOTIFS
from corral.epistemic_analysis.patterns import DESCRIPTIVE_ANTIPATTERNS


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_sticky_replica_pool_pins_sessions_and_preflights_once():
    preflights = []

    def make_replica(port: int) -> ProviderConfig:
        return ProviderConfig(
            provider="knowline",
            model="local",
            endpoint=f"http://127.0.0.1:{port}/v1/systemone",
            token_endpoint=f"http://127.0.0.1:{port}/tokenize",
            metadata_endpoint=f"http://127.0.0.1:{port}/metadata",
            retries=0,
        )

    def factory(cfg: ProviderConfig):
        def handle(request):
            if request.url.path == "/metadata":
                preflights.append(cfg.endpoint)
                return httpx.Response(200, json={"context_tokens": 131072})
            return httpx.Response(200, json={})

        return KnowLineClient(cfg, transport=httpx.MockTransport(handle))

    configs = [make_replica(8781), make_replica(8782), make_replica(8783)]
    pool = StickyReplicaPool(configs, factory=factory)
    try:
        p1 = await pool.acquire("trial-alpha")
        p2 = await pool.acquire("trial-alpha")
        assert p1 is p2
        # Distinct sessions deterministically map to stable slots and only preflight once per slot.
        slots = {pool.slot_for(f"trial-{i}") for i in range(30)}
        assert slots == {0, 1, 2}
        for i in range(10):
            await pool.acquire(f"trial-{i}")
        assert len(preflights) <= 3
        assert len(preflights) == len(set(preflights))
    finally:
        await pool.close()


@pytest.mark.anyio
async def test_kv_friendly_key_order_and_skip_persist_when_disabled(tmp_path):
    seen_bodies = []

    def handle(request):
        body = json.loads(request.content)
        seen_bodies.append(body)
        return httpx.Response(
            200, json=chat_response('{"q":{"choice":"yes","confidence":0.9}}')
        )

    client = OpenAIClient(chat_config(), transport=httpx.MockTransport(handle))
    try:
        qclient = GraphQuestionClient(
            client, tmp_path, {"task": "Find R"}, reuse=False, persist=False
        )
        await qclient.evaluate(
            "custom",
            {"messages": [{"role": "assistant", "content": "Measure R."}]},
            {"q": {"type": "choice", "criteria": {"yes": "Yes", "no": "No"}}},
        )
    finally:
        await client.close()

    # Shared append-only `state` precedes per-batch `questions`, and `trace_context` precedes `messages`.
    raw_user = seen_bodies[0]["messages"][1]["content"]
    assert raw_user.index('"state"') < raw_user.index('"questions"')
    assert raw_user.index('"trace_context"') < raw_user.index('"messages"')
    # No disk state/exchange files were written (no synchronous fsync on live path).
    assert list(tmp_path.rglob("*.json")) == []


@pytest.mark.anyio
async def test_local_motif_annotator_actionable_only_and_persistent_client(
    monkeypatch, tmp_path
):
    preflight_calls = 0
    seen_question_sets = []

    def handle_native(request):
        nonlocal preflight_calls
        if request.url.path == "/metadata":
            preflight_calls += 1
            return httpx.Response(
                200,
                json={"revision": "revision", "scoring": {}, "context_tokens": 131072},
            )
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"count": 50})
        body = json.loads(request.content)
        seen_question_sets.append(set(body["questions"]))
        answers = {
            name: {
                "type": "choice",
                "choice": "absent",
                "confidence": 0.99,
                "probabilities": {k: float(k == "absent") for k in q["criteria"]},
            }
            for name, q in body["questions"].items()
        }
        return httpx.Response(200, json={"answers": answers, "usage": {}})

    monkeypatch.setattr(
        "corral.epistemic_analysis.annotators.local.create_provider",
        lambda cfg: KnowLineClient(cfg, transport=httpx.MockTransport(handle_native)),
    )

    reviewer = LocalMotifAnnotator(
        artifact_dir=tmp_path,
        provider_config=asdict(config()),
        include_explanations=False,
    )
    try:
        messages = [{"role": "assistant", "content": "Test hypothesis."}]
        await reviewer.annotate(
            messages,
            task="Find R",
            checks=live_checks(submission=False),
            session_key="exec-1",
        )
        await reviewer.annotate(
            messages,
            task="Find R",
            checks=live_checks(submission=True),
            session_key="exec-1",
        )
    finally:
        await reviewer.aclose()

    # Preflight ran only ONCE across both turns thanks to persistent pooling.
    assert preflight_calls == 1
    # Productive motifs & descriptive antipatterns are excluded by default (22->14, 24->16).
    excluded = {
        m.name
        for m in MOTIFS
        if m.kind != "antipattern" or m.name in DESCRIPTIVE_ANTIPATTERNS
    }
    assert len(excluded) == 8
    assert seen_question_sets[0].isdisjoint(excluded)
    assert seen_question_sets[1].isdisjoint(excluded)
    assert len(seen_question_sets[0]) == 14
    assert len(seen_question_sets[1]) == 16


@pytest.mark.anyio
async def test_decisions_annotator_actionable_filter_and_batched_explanations():
    requests = []
    payload = decision_payload("absent")
    # Make 1 productive motif active, 1 descriptive antipattern active, 2 actionable antipatterns active,
    # and leave all others absent (with threshold=0.0 patterns still selected=True!).
    idx_by_name = {m.name: i for i, m in enumerate(MOTIFS)}
    for name in (
        "refutation_driven_belief_revision",
        "fixed_belief_trace",
        "untested_claim",
        "unsupported_judgment",
    ):
        i = idx_by_name[name]
        payload["answers"][i] = decision_payload("active")["answers"][i]

    def respond(request):
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        if request.url.path == "/v1/decisions":
            return httpx.Response(200, json=payload)
        names = body["text"]["format"]["schema"]["required"]
        return httpx.Response(
            200,
            json=explanation_payload(
                {
                    n: {"supported": True, "explanation": f"Reason for {n}."}
                    for n in names
                }
            ),
        )

    async with AsyncOpenAI(
        api_key="test-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        annotator = DecisionsAnnotator(
            client=client,
            pattern_thresholds="positive-mass-20261020-v1",
            explain_actionable_only=True,
            batch_explanations=True,
        )
        report = await annotator.annotate(
            [{"role": "assistant", "content": "Claim X."}], task="Solve X"
        )

    # 1 decisions call + ONLY 1 batched explanation call covering strictly the 2 active antipatterns!
    assert len(requests) == 2
    exp_body = requests[1][1]
    assert set(exp_body["text"]["format"]["schema"]["required"]) == {
        "untested_claim",
        "unsupported_judgment",
    }
    assert {a.name for a in report.present_antipatterns} == {
        "untested_claim",
        "unsupported_judgment",
    }
