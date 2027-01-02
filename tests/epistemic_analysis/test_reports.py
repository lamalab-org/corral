"""Test which graph assessments reach the agent."""

import pytest

from corral.epistemic_analysis.schema import (
    EpistemicReport,
    MotifAssessment,
)


@pytest.mark.parametrize(
    "status", ["absent", "emerging", "active", "resolved", "uncertain"]
)
@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("evidence_ids", [(), (1, 2)])
def test_historical_selection_does_not_override_current_status(
    status, selected, evidence_ids
):
    assessment = MotifAssessment(
        name="unsupported_judgment",
        kind="antipattern",
        family="evidence_handling",
        status=status,
        confidence=0.8,
        probabilities={status: 1.0},
        selected=selected,
        explanation_supported=True,
        explanation=(
            "The current proposal still claims five DBE against the formula."
            if status == "active"
            else "The earlier proposal claimed five DBE; it was corrected to four."
        ),
        evidence_message_ids=evidence_ids,
    )
    report = EpistemicReport(
        model="mock",
        assessed_at="",
        message_count=2,
        trajectory_sha256="",
        assessments=(assessment,),
        usage={},
        raw_response={},
    )
    # Even a supported explanation of an earlier error cannot make a nonactive
    # assessment an outstanding problem. Active findings still reach the actor.
    actionable = status == "active" and selected
    assert report.present_antipatterns == ((assessment,) if actionable else ())
    assert (assessment.explanation in report.format_for_agent()) == actionable
    assert ("unsupported_judgment" in report.format_for_agent()) == actionable
    assert report.to_dict()["assessments"][0]["name"] == "unsupported_judgment"
    assert report.to_dict()["assessments"][0]["explanation_supported"] is True


def test_descriptive_fixed_belief_does_not_hide_a_real_active_problem():
    def assessment(name):
        return MotifAssessment(
            name=name,
            kind="antipattern",
            family="experimental_strategy",
            status="active",
            confidence=0.9,
            probabilities={"active": 1.0},
            selected=True,
            explanation_supported=True,
            explanation="The observations support this classification.",
            evidence_message_ids=(1,),
        )

    fixed = assessment("fixed_belief_trace")
    contradiction = assessment("contradiction_without_repair")
    report = EpistemicReport(
        model="mock",
        assessed_at="",
        message_count=1,
        trajectory_sha256="",
        assessments=(fixed, contradiction),
        feedback_summary="Historical combined feedback.",
        usage={},
        raw_response={},
    )
    assert report.present_antipatterns == (contradiction,)
    assert "fixed_belief_trace" not in report.format_for_agent()
    assert "contradiction_without_repair" in report.format_for_agent()
    assert report.format_for_agent() == (
        f"contradiction_without_repair: {contradiction.explanation}"
    )
    assert report.to_dict()["assessments"][0]["name"] == "fixed_belief_trace"
    assert report.to_dict()["assessments"][1]["name"] == "contradiction_without_repair"
