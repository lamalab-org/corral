"""Acceptance changes workflow state, preserving labels and genuine failures."""

import pytest

from corral.epistemic_analysis.storage import accepted_annotation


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
