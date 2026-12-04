"""Acceptance changes workflow state, preserving labels and genuine failures."""

import asyncio
import json
from pathlib import Path

import pytest

from corral.epistemic_analysis.sources.inputs import CheckInput
from corral.epistemic_analysis.storage import (
    accepted_annotation,
    atomic_save,
    save_record,
)


@pytest.mark.parametrize("status", ["present", "absent", "uncertain"])
def test_user_acceptance_preserves_the_model_label(status):
    original = {"state": "requires_review", "status": status, "record_hash": "sealed"}
    accepted = accepted_annotation(original)
    assert accepted["state"] == "complete"
    assert accepted["status"] == status
    assert accepted["source_record_hash"] == "sealed"
    assert "record_hash" not in accepted
    assert original["state"] == "requires_review"
    assert accepted["acceptance"]["authority"] == "user"
    assert accepted_annotation(accepted) is accepted


@pytest.mark.parametrize(
    "state", ["failed", "partial_evidence", "pending", "running", "complete"]
)
def test_failures_and_unfinished_jobs_are_not_accepted(state):
    record = {"state": state, "error": "example"}
    assert accepted_annotation(record) is record


@pytest.mark.parametrize(
    ("label_state", "receipt_state"),
    [("requires_review", "complete"), ("failed", "failed")],
)
def test_batch_worker_accepts_receipts_without_changing_label_artifacts(
    tmp_path, monkeypatch, label_state, receipt_state
):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "scripts/annotations")
    )
    import run_annotation_batch as batch

    inputs = CheckInput.from_document(
        {"messages": [{"role": "assistant", "content": "Inspect the data."}]}
    )
    atomic_save(tmp_path / "input.json", {"trace": inputs.snapshot(), "context": {}})
    artifact = tmp_path / "artifacts/gpu-0/labels/label-key.json"
    save_record(
        artifact,
        {
            "name": "check",
            "fingerprint": "label-key",
            "state": label_state,
            "status": "present",
        },
    )
    original = artifact.read_bytes()

    class Pipeline:
        def __init__(self, *_args, **_kwargs):
            pass

        async def run(self, *_args, **_kwargs):
            return {
                "state": label_state,
                "fingerprint": "run-key",
                "labels": {"check": "label-key"},
                "evidence": {},
            }

    monkeypatch.setattr(batch, "CheckPipeline", Pipeline)
    receipt = tmp_path / "completed/labels/trace.json"
    job = {
        "id": "trace",
        "gpu": 0,
        "input": "input.json",
        "input_fingerprint": inputs.fingerprint,
    }
    profile = {"threshold": 0.5, "repair_attempts": 0}
    asyncio.run(
        batch.process_job(
            tmp_path, "labels", job, receipt, None, {0: None}, None, profile
        )
    )

    record = json.loads(receipt.read_text())
    assert record["state"] == receipt_state
    assert record["labels"] == {"check": "label-key"}
    assert ("acceptance" in record) == (label_state == "requires_review")
    assert artifact.read_bytes() == original
