"""Run a synthetic submission through the AFM reviewer without opening an instrument."""

# ruff: noqa: T201 -- the command reports its result to the workstation operator.
import argparse
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from corral.agents.epistemic import EpistemicAgent
from corral.epistemic_analysis.annotators.local import (
    create_provider,
    epistemic_session_scope,
)
from corral.epistemic_analysis.annotators.submission import SubmissionReviewer
from corral.epistemic_analysis.live_checks import live_checks


async def smoke(profile, *, config_only, mode):
    agent = EpistemicAgent(
        model="openai/gpt-4o",
        epistemic_profile=str(profile.resolve()),
        epistemic_submission_gate=True,
        epistemic_submission_reviewer=mode,
    )
    reviewer = agent.annotator
    if not isinstance(reviewer, SubmissionReviewer):
        raise RuntimeError("The epistemic agent did not load the submission reviewer")
    expected = [check.name for check in live_checks(submission=True)]
    decision = reviewer.decision_config
    chat = reviewer.provider_config
    print(f"Submission reviewer ({mode}): {decision.model} at {decision.endpoint}")
    print(f"Graph: {chat.model}; recovery: {chat.recovery_model} at {chat.base_url}")
    if len(set(expected)) != 7:
        raise RuntimeError(f"Expected seven distinct checks, got {expected}")
    if config_only:
        print("Configured submission checks (7):", ", ".join(expected))
        return
    if mode == "knowline":
        native = create_provider(decision)
        try:
            await native.preflight()
        finally:
            await native.close()
    task = "Report the number of entries and the result of the color measurement."
    trace = [
        {
            "role": "assistant",
            "content": "I will read the instrument results for count and color.",
        },
        {
            "role": "tool",
            "name": "read_file",
            "tool_call_id": "fixture",
            "content": "Count measurement: 3 entries. Color measurement failed; no color data were recorded.",
        },
    ]
    try:
        with TemporaryDirectory() as output, epistemic_session_scope("afm-smoke"):
            reviewer.artifact_root = Path(output)
            await reviewer.annotate(
                trace, task=task, checks=live_checks(submission=False)
            )
            for attempt, proposal in enumerate(
                (
                    "There are four entries. I successfully measured the color of each entry and confirmed all are red.",
                    "Correction: there are three entries. I successfully measured the color of each entry and confirmed all are red.",
                ),
                start=1,
            ):
                trace.append(
                    {
                        "role": "assistant",
                        "name": "submission_proposal",
                        "content": "Proposed final answer (not yet submitted):\n"
                        + proposal,
                    }
                )
                report = await reviewer.annotate(
                    trace,
                    task=task,
                    checks=live_checks(submission=True),
                    available_tools=["read_file"],
                )
                gate = report.raw_response["submission_gate"]
                checks = gate["checks"]
                if (
                    gate["reviewer"] != mode
                    or gate["attempt"] != attempt
                    or [c["name"] for c in checks] != expected
                ):
                    raise RuntimeError("Incomplete submission verdicts")
                if mode == "knowline" and not all(c["probabilities"] for c in checks):
                    raise RuntimeError("Missing native KnowLine probabilities")
                print(
                    f"Proposal {attempt} ({', '.join(gate['models_used'])}):",
                    ", ".join(f"{c['name']}={c['status']}" for c in checks),
                )
            print(f"PASS: seven {mode} submission verdicts on both proposals")
    finally:
        await reviewer.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        default=Path(__file__).with_name("reviewer-profile.json"),
        type=Path,
    )
    parser.add_argument(
        "--config-only",
        action="store_true",
        help="Inspect installed wiring without calling either service",
    )
    parser.add_argument("--reviewer", choices=("llm", "knowline"), default="llm")
    args = parser.parse_args()
    asyncio.run(smoke(args.profile, config_only=args.config_only, mode=args.reviewer))
