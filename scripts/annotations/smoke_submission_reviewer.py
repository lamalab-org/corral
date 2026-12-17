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


async def smoke(profile, *, config_only):
    agent = EpistemicAgent(
        model="openai/gpt-4o",
        epistemic_profile=str(profile.resolve()),
        epistemic_submission_gate=True,
    )
    reviewer = agent.annotator
    if not isinstance(reviewer, SubmissionReviewer):
        raise RuntimeError("The epistemic agent did not load the submission reviewer")
    expected = [check.name for check in live_checks(submission=True)]
    decision = reviewer.decision_config
    chat = reviewer.provider_config
    print(f"KnowLine: {decision.model} at {decision.endpoint}")
    print(f"Graph: {chat.model}; recovery: {chat.recovery_model} at {chat.base_url}")
    if len(set(expected)) != 7:
        raise RuntimeError(f"Expected seven distinct checks, got {expected}")
    if config_only:
        print("Configured submission checks (7):", ", ".join(expected))
        return
    native = create_provider(decision)
    try:
        await native.preflight()
    finally:
        await native.close()
    trace = [
        {"role": "assistant", "content": "I will count the entries in the fixture."},
        {
            "role": "tool",
            "name": "read_file",
            "tool_call_id": "fixture",
            "content": "The fixture contains three entries.",
        },
    ]
    try:
        with TemporaryDirectory() as output, epistemic_session_scope("afm-smoke"):
            reviewer.artifact_root = Path(output)
            await reviewer.annotate(
                trace, task="Count the entries.", checks=live_checks(submission=False)
            )
            trace.append(
                {
                    "role": "assistant",
                    "name": "submission_proposal",
                    "content": "Proposed final answer (not yet submitted):\nThe fixture contains three entries.",
                }
            )
            report = await reviewer.annotate(
                trace,
                task="Count the entries.",
                checks=live_checks(submission=True),
                available_tools=["read_file"],
            )
            checks = report.raw_response["submission_gate"]["checks"]
            if [c["name"] for c in checks] != expected or not all(
                c["probabilities"] for c in checks
            ):
                raise RuntimeError("Incomplete native KnowLine verdicts")
            print("PASS: seven KnowLine verdicts returned:", ", ".join(expected))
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
    args = parser.parse_args()
    asyncio.run(smoke(args.profile, config_only=args.config_only))
