"""Check graph batch queues, handoff conditions and retries."""

import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from corral.epistemic_analysis.schema import AnnotationConfig, content_hash
from corral.epistemic_analysis.storage import atomic_save


def test_graph_priority_queue_has_no_behavioral_barrier(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from run_graph_annotation_batch import predecessor_status

    assert predecessor_status({"predecessor": None})["ready"]


def test_graph_queue_refills_before_slow_trace_finishes(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "run_graph_annotation_batch.py"
    spec = importlib.util.spec_from_file_location("rolling_graph_queue", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    profile = {"replicas": {"0": {}}}
    atomic_save(tmp_path / "profile.json", profile)
    atomic_save(
        tmp_path / "queue-request.json",
        {
            "execution_enabled": True,
            "method": "knowline",
            "predecessor": None,
            "profile_fingerprint": content_hash(profile),
            "selection": [{"id": str(i), "gpu": 0} for i in range(8)],
        },
    )
    closed = []

    class Client:
        def __init__(self, config):
            pass

        async def preflight(self):
            pass

        async def close(self):
            closed.append(True)

    monkeypatch.setattr(module, "verify_code", lambda root, manifest=None: None)
    monkeypatch.setattr(module, "ProviderConfig", lambda **kw: kw)
    monkeypatch.setattr(module, "create_provider", Client)

    async def exercise():
        last_started = asyncio.Event()
        seen = []

        async def process(
            root, job, gpu, provider, profile, configuration, request, progress
        ):
            seen.append(job["id"])
            progress({"completed_questions": 1})
            if job["id"] == "0":
                await asyncio.wait_for(last_started.wait(), 2)
            if job["id"] == "7":
                last_started.set()
            atomic_save(root / "completed" / f"{job['id']}.json", {"state": "complete"})

        monkeypatch.setattr(module, "process_job", process)
        await module.run(tmp_path, 0)
        assert seen == [str(i) for i in range(8)]
        assert closed == [True]
        assert (
            json.loads((tmp_path / "status/gpu-0.json").read_text())["state"]
            == "finished"
        )

    asyncio.run(exercise())


def test_queue_waits_for_both_stages_and_matching_inputs(tmp_path):
    path = Path(__file__).resolve().parents[1] / "run_graph_annotation_batch.py"
    spec = importlib.util.spec_from_file_location("graph_queue", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "manifest.json").write_text("{}")
    request = {
        "predecessor": {
            "directory": str(tmp_path),
            "manifest_sha256": hashlib.sha256(b"{}").hexdigest(),
            "required_stages": ["labels", "evidence"],
            "accepted_terminal_states": ["complete", "requires_review"],
        },
        "selection": [{"id": "t", "input_fingerprint": "input"}],
    }
    assert not module.predecessor_status(request)["ready"]
    atomic_save(
        tmp_path / "completed/labels/t.json",
        {"state": "complete", "input_fingerprint": "input"},
    )
    assert not module.predecessor_status(request)["ready"]
    atomic_save(
        tmp_path / "completed/evidence/t.json",
        {"state": "requires_review", "input_fingerprint": "input"},
    )
    assert module.predecessor_status(request)["ready"]
    atomic_save(
        tmp_path / "completed/evidence/t.json",
        {"state": "failed", "input_fingerprint": "input"},
    )
    assert not module.predecessor_status(request)["ready"]
    atomic_save(
        tmp_path / "completed/evidence/t.json",
        {"state": "complete", "input_fingerprint": "changed"},
    )
    with pytest.raises(ValueError, match="fingerprint changed"):
        module.predecessor_status(request)


def test_window_retries_skip_only_identical_message_ranges(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from run_graph_annotation_batch import next_window

    cfg = AnnotationConfig("local", window=254, overlap=1)
    smaller = next_window(cfg, 45)
    assert (smaller.window, smaller.overlap) == (31, 15)
    assert next_window(cfg, 1) is None
    assert next_window(cfg, 300).window == 127
