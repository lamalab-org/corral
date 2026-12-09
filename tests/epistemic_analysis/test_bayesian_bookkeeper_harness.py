"""Unit and integration tests for PR 8: Bayesian epistemic bookkeeper & BookkeeperAgent harness."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from corral.agents import BookkeeperAgent, EpistemicAgent
from corral.core.action import SUBMIT_ANSWER_TOOL_NAME
from corral.epistemic_analysis.bookkeeping import (
    BOOKKEEPER_EVIDENCE_TOOL,
    BOOKKEEPER_REGISTER_TOOL,
    BOOKKEEPER_STATUS_TOOL,
    BayesianBookkeeperAnnotator,
    BayesianHypothesisLedger,
    bernoulli_log_odds,
    classify_tool_action,
    entropy_bits,
    replay_trajectory_to_ledger,
    softmax_log_weights,
    summarize_graph_bookkeeping,
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_math_primitives_numerical_stability_and_exact_entropy():
    probs = softmax_log_weights([1000.0, 1000.0, 1000.0, 1000.0])
    assert all(math.isclose(p, 0.25, abs_tol=1e-9) for p in probs)
    assert math.isclose(entropy_bits(probs), 2.0, abs_tol=1e-9)
    assert math.isclose(entropy_bits([1.0, 0.0, 0.0]), 0.0, abs_tol=1e-9)

    b_probs = bernoulli_log_odds([1000.0, 0.0, -1000.0])
    assert b_probs[0] == 1.0
    assert math.isclose(b_probs[1], 0.5, abs_tol=1e-9)
    assert b_probs[2] == 0.0
    assert math.isclose(entropy_bits([0.5, 0.5, 0.5], multi=True), 3.0, abs_tol=1e-9)


def test_test_kinds_taxonomy_and_zero_evidence_invariance():
    assert classify_tool_action("list_files", {}, "a.py\nb.py").test_kind == "lookup"
    assert (
        classify_tool_action("get_available_reagents", {}, "HCl, KOH").test_kind
        == "lookup"
    )
    assert (
        classify_tool_action("validate_schema", {}, "valid").test_kind
        == "structural_check"
    )
    assert (
        classify_tool_action("filter_solution", {}, "filtered").test_kind
        == "preparation"
    )
    assert (
        classify_tool_action("measure_nmr", {}, "Error: invalid sample").test_kind
        == "error"
    )
    assert (
        classify_tool_action("submit_answer", {"answer": "42"}, "ok").test_kind
        == "submission"
    )
    assert (
        classify_tool_action(BOOKKEEPER_REGISTER_TOOL, {}, "ok").test_kind
        == "preparation"
    )
    assert classify_tool_action(BOOKKEEPER_STATUS_TOOL, {}, "ok").test_kind == "lookup"
    assert (
        classify_tool_action("measure_nmr", {"sample": "s1"}, "128.4 ppm").test_kind
        == "empirical"
    )

    ledger = BayesianHypothesisLedger(mode="categorical")
    ledger.register_hypotheses(["H_A", "H_B", "H_C", "H_D"])
    assert math.isclose(ledger.prior_entropy_bits, 2.0, abs_tol=1e-6)

    # Non-empirical actions MUST keep empirical_count == 0 and Delta_ell == 0.
    ledger.observe_tool_call("list_files", {}, "README.md")
    ledger.observe_tool_call("prepare_script", {}, "written")
    ledger.observe_tool_call("validate_schema", {}, "ok")
    ledger.observe_tool_call("measure_nmr", {}, "Error: timeout", is_error=True)
    assert ledger.empirical_count == 0
    assert math.isclose(ledger.entropy_bits(), 2.0, abs_tol=1e-6)
    assert ledger.information_gain_bits == 0.0

    # Zero-evidence invariance rejects belief inflation without a new empirical observation.
    with pytest.raises(ValueError, match="Zero-evidence invariance"):
        ledger.apply_evidence_update({"H_A": 2.5}, observation_summary="Self-talk")


def test_categorical_and_bernoulli_updates_information_gain_and_submission_gap():
    # Categorical mode
    cat = BayesianHypothesisLedger(mode="categorical")
    cat.register_hypotheses(["H_A", "H_B", "H_C", "H_D"])
    cat.observe_tool_call("measure_spectrum", {"mode": "C13"}, "Peak at 172 ppm")
    update = cat.apply_evidence_update(
        {"H_A": 3.0, "H_B": -3.0, "H_C": -1.5, "H_D": -1.5},
        observation_summary="Carbonyl peak matches H_A",
        source_tool="measure_spectrum",
    )
    assert update["delta_ig_bits"] > 1.2
    assert cat.posteriors()["H_A"] > 0.95
    assert cat.submission_evidence_gap(["H_A"]) == 0.0
    assert (cat.submission_evidence_gap(["H_B"]) or 0.0) > 0.90

    # Submitting contradicted H_B triggers blocking contradiction + submission gap signals.
    signals = cat.assess_signals(submitted_ids=["H_B"], submission=True)
    codes = {s.code for s in signals}
    assert "unresolved_contradiction" in codes
    assert "submission_evidence_gap" in codes

    # Bernoulli multi-label mode (e.g. wetlab multi-cation mixture)
    multi = BayesianHypothesisLedger(mode="bernoulli")
    multi.register_hypotheses(
        ["Fe+3", "Al+3", "Ag+"],
        priors={"Fe+3": 0.2, "Al+3": 0.2, "Ag+": 0.2},
    )
    multi.observe_tool_call("add_reagent", {"reagent": "NH4SCN"}, "blood-red")
    multi.apply_evidence_update({"Fe+3": 4.5, "Ag+": -3.0})
    multi.observe_tool_call("add_reagent", {"reagent": "KOH"}, "amphoteric dissolve")
    multi.apply_evidence_update({"Al+3": 4.2})
    probs = multi.posteriors()
    assert probs["Fe+3"] > 0.90
    assert probs["Al+3"] > 0.90
    assert probs["Ag+"] < 0.05
    # Omitting confirmed Al+3 produces a large Bernoulli submission gap!
    assert (multi.submission_evidence_gap(["Fe+3"]) or 0.0) > 0.90
    assert (multi.submission_evidence_gap(["Fe+3", "Al+3"]) or 1.0) < 0.10


def test_pluggable_likelihood_adapter_runs_only_on_empirical_actions():
    seen_tools: list[str] = []

    class FlameAdapter:
        def observe_action(self, ledger, record):
            seen_tools.append(record.tool_name)
            if record.tool_name == "perform_flame_test" and "yellow" in record.result:
                return {"Na+": 3.5, "K+": -2.5}
            return None

    ledger = BayesianHypothesisLedger(mode="categorical", adapter=FlameAdapter())
    ledger.register_hypotheses(["Na+", "K+"])
    ledger.observe_tool_call("get_available_reagents", {}, "HCl, NaOH")
    assert seen_tools == []  # Non-empirical lookup never triggers likelihood adapter!
    ledger.observe_tool_call("perform_flame_test", {}, "bright yellow flame")
    assert seen_tools == ["perform_flame_test"]
    assert ledger.posteriors()["Na+"] > 0.99


def test_summarize_graph_bookkeeping_derives_posteriors_and_gaps():
    nodes = [
        {"node_id": "N1", "type": "H", "time": 1, "text": "Old hypothesis A"},
        {"node_id": "N2", "type": "T", "time": 2, "text": "Run test 1"},
        {"node_id": "N3", "type": "E", "time": 3, "text": "Observed contradiction"},
        {"node_id": "N4", "type": "H", "time": 4, "text": "Revised hypothesis B"},
        {"node_id": "N5", "type": "H", "time": 4, "text": "Untested hypothesis C"},
        {"node_id": "N6", "type": "E", "time": 5, "text": "Unused observation"},
        {"node_id": "N7", "type": "F", "time": 6, "text": "Submit B"},
    ]
    edges = [
        {"src": "N1", "dst": "N2", "relation": "tests"},
        {"src": "N2", "dst": "N3", "relation": "observes"},
        {"src": "N3", "dst": "N1", "relation": "contradicts"},
        {"src": "N1", "dst": "N4", "relation": "updates_to"},
        {"src": "N3", "dst": "N4", "relation": "informs"},
        {"src": "N4", "dst": "N7", "relation": "submitted_as"},
    ]
    summary = summarize_graph_bookkeeping(nodes, edges)
    assert summary["active_hypothesis_count"] == 2  # N4, N5 (N1 superseded)
    assert summary["superseded_hypothesis_count"] == 1
    assert set(summary["untested_active_hypotheses"]) == {"N4", "N5"}
    assert summary["disconnected_evidence_count"] == 1  # N6 unused
    by_id = {h["id"]: h for h in summary["hypotheses"]}
    assert by_id["N4"]["posterior"] > by_id["N5"]["posterior"]
    assert summary["submission_gap"] == 0.0


@pytest.mark.anyio
async def test_bayesian_bookkeeper_annotator_catches_zero_data_and_duplicates():
    annotator = BayesianBookkeeperAnnotator(feedback_mode="posterior")

    # Zero-empirical-evidence submission (only lookup) -> blocked in 0 ms, 0 LLM calls.
    zero_data_msgs = [
        {
            "role": "assistant",
            "content": "Check files.",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "list_files", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "list_files",
            "content": "a.txt",
        },
        {
            "role": "assistant",
            "name": "submission_proposal",
            "content": "Answer is 42.",
        },
    ]
    report = await annotator.annotate(zero_data_msgs)
    assert report.usage["llm_calls"] == 0
    assert {a.name for a in report.present_antipatterns} == {"untested_claim"}
    assert report.raw_response["bookkeeping"]["empirical_count"] == 0

    # Duplicate identical tool call mid-turn -> raises repeated_failure warning.
    dup_msgs = [
        {
            "role": "assistant",
            "content": "Measure once.",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "measure_r", "arguments": '{"x": 1}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "measure_r", "content": "10.0"},
        {
            "role": "assistant",
            "content": "Measure exact same again.",
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "measure_r", "arguments": '{"x": 1}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "name": "measure_r", "content": "10.0"},
    ]
    dup_report = await annotator.annotate(dup_msgs)
    assert {a.name for a in dup_report.present_antipatterns} == {"repeated_failure"}


@pytest.mark.anyio
async def test_bookkeeper_agent_harness_end_to_end_session(monkeypatch):
    """Verify BookkeeperAgent executes local harness tools, blocks premature submit, then accepts."""
    from tests.agents.test_tool_calling_agent import Session, call

    from corral.agents.session import ToolResponse

    def make_response(content: str, tool_calls: list[dict]):
        return SimpleNamespace(
            id="resp",
            content=content,
            tool_calls=[
                call(tc["name"], json.dumps(tc["arguments"]), tc["id"])
                for tc in tool_calls
            ],
            usage={"prompt_tokens": 10, "completion_tokens": 5},
        )

    scripted = [
        # Turn 1: Register hypotheses locally (should NOT hit session.execute).
        make_response(
            "Registering hypotheses.",
            [
                {
                    "id": "tc1",
                    "name": BOOKKEEPER_REGISTER_TOOL,
                    "arguments": {"hypotheses": ["H_A", "H_B"], "mode": "categorical"},
                }
            ],
        ),
        # Turn 2: Attempt illegal zero-evidence update (should return Error and keep Delta_ell=0).
        make_response(
            "Updating without data.",
            [
                {
                    "id": "tc2",
                    "name": BOOKKEEPER_EVIDENCE_TOOL,
                    "arguments": {
                        "observation_summary": "Guessing",
                        "log_likelihood_updates": {"H_A": 3.0},
                    },
                }
            ],
        ),
        # Turn 3: Premature submit with 0 empirical tests -> held by bookkeeper gate!
        make_response(
            "Submitting H_A now.",
            [
                {
                    "id": "tc3",
                    "name": SUBMIT_ANSWER_TOOL_NAME,
                    "arguments": {"answer": "H_A"},
                }
            ],
        ),
        # Turn 4: Run genuine empirical experiment via task environment.
        make_response(
            "Running spectrum measurement.",
            [{"id": "tc4", "name": "measure_spectrum", "arguments": {"sample": "s1"}}],
        ),
        # Turn 5: Record Bayesian update grounded in the observed measurement.
        make_response(
            "Incorporating measurement.",
            [
                {
                    "id": "tc5",
                    "name": BOOKKEEPER_EVIDENCE_TOOL,
                    "arguments": {
                        "observation_summary": "Peak matches H_A",
                        "log_likelihood_updates": {"H_A": 3.2, "H_B": -3.2},
                        "source_tool": "measure_spectrum",
                    },
                }
            ],
        ),
        # Turn 6: Submit H_A with high posterior -> accepted!
        make_response(
            "Evidence confirms H_A.",
            [
                {
                    "id": "tc6",
                    "name": SUBMIT_ANSWER_TOOL_NAME,
                    "arguments": {"answer": "H_A"},
                }
            ],
        ),
    ]
    call_idx = 0

    async def fake_acompletion(*args, **kwargs):
        nonlocal call_idx
        resp = scripted[call_idx]
        call_idx += 1
        return resp

    monkeypatch.setattr("corral.agents.tool_calling.call_model", fake_acompletion)

    class SpectrumSession(Session):
        prompt = "Determine whether sample s1 is H_A or H_B."
        iteration_limit = 12
        tools = (
            {
                "type": "function",
                "function": {
                    "name": "measure_spectrum",
                    "description": "Measure spectrum of sample.",
                    "parameters": {
                        "type": "object",
                        "properties": {"sample": {"type": "string"}},
                        "required": ["sample"],
                    },
                },
            },
        )

        async def execute(self, action, **kwargs):
            self.calls.append(action)
            if action.name == SUBMIT_ANSWER_TOOL_NAME:
                return ToolResponse(
                    success=True, result=action.arguments["answer"], error=None
                )
            return ToolResponse(
                success=True, result="Strong peak at 172 ppm", error=None
            )

    agent = BookkeeperAgent(model="openai/mock")
    session = SpectrumSession()
    tool_names = {t["function"]["name"] for t in agent._tools(session)}
    assert BOOKKEEPER_REGISTER_TOOL in tool_names
    assert BOOKKEEPER_EVIDENCE_TOOL in tool_names
    assert BOOKKEEPER_STATUS_TOOL in tool_names

    outcome = await agent.run_session(session)
    assert outcome.status == "completed"
    assert outcome.answer == "H_A"
    # Only task tools reached session.execute — NEVER the local bookkeeping tools!
    executed_names = [a.name for a in session.calls]
    assert executed_names == ["measure_spectrum", SUBMIT_ANSWER_TOOL_NAME]
    # Turn 2's illegal self-talk update returned an explicit Zero-Evidence Invariance error.
    evidence_results = [
        m["content"]
        for m in session.messages
        if m.get("role") == "tool" and m.get("name") == BOOKKEEPER_EVIDENCE_TOOL
    ]
    assert any("Zero-evidence invariance" in text for text in evidence_results)
    assert any('"status": "updated"' in text for text in evidence_results)
    # Turn 3's premature submission was held before Turn 4 ran!
    assert call_idx == 6


def test_epistemic_agent_supports_bookkeeper_backend_without_local_profile():
    agent = EpistemicAgent(epistemic_backend="bookkeeper")
    assert isinstance(agent.annotator, BayesianBookkeeperAnnotator)
    # Verify replay ignores failed bookkeeper tool results.
    ledger = replay_trajectory_to_ledger(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "1",
                        "type": "function",
                        "function": {
                            "name": BOOKKEEPER_REGISTER_TOOL,
                            "arguments": json.dumps({"hypotheses": ["X", "Y"]}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "1",
                "name": BOOKKEEPER_REGISTER_TOOL,
                "content": '{"status":"registered"}',
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "2",
                        "type": "function",
                        "function": {
                            "name": BOOKKEEPER_EVIDENCE_TOOL,
                            "arguments": json.dumps(
                                {
                                    "observation_summary": "No data",
                                    "log_likelihood_updates": {"X": 4.0},
                                }
                            ),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "2",
                "name": BOOKKEEPER_EVIDENCE_TOOL,
                "content": "Error: Zero-evidence invariance violation",
            },
        ]
    )
    assert math.isclose(ledger.posteriors()["X"], 0.5, abs_tol=1e-9)


@pytest.mark.anyio
async def test_scientific_edge_cases_priors_boundaries_compound_tools_and_lookup_only():
    # 1. Partial categorical priors allocate remaining probability mass (1 - sum) cleanly.
    ledger = BayesianHypothesisLedger(mode="categorical")
    ledger.register_hypotheses(["A", "B", "C"], priors={"A": 0.7})
    probs = ledger.posteriors()
    assert math.isclose(probs["A"], 0.7, abs_tol=1e-6)
    assert math.isclose(probs["B"], 0.15, abs_tol=1e-6)
    assert math.isclose(probs["C"], 0.15, abs_tol=1e-6)
    with pytest.raises(ValueError, match="sum to < 1.0"):
        BayesianHypothesisLedger(mode="categorical").register_hypotheses(
            ["A", "B", "C"], priors={"A": 0.6, "B": 0.5}
        )

    # 2. Boundary matching prevents "A" from matching inside "answer", while preserving "Fe+3".
    assert ledger.match_submitted_hypotheses("The answer is B.") == ["B"]
    chem = BayesianHypothesisLedger(mode="bernoulli")
    chem.register_hypotheses(["Fe+3", "Al+3", "A"])
    assert chem.match_submitted_hypotheses("The sample contains Fe+3 and Al+3.") == [
        "Fe+3",
        "Al+3",
    ]

    # 3. Compound tool names with execution verbs classify as empirical (not preparation).
    assert (
        classify_tool_action("write_and_run_simulation", {}, "E=-12.4 eV").test_kind
        == "empirical"
    )

    # 4. Lookup-only / tool-free environments do not deadlock submission gating.
    annotator = BayesianBookkeeperAnnotator(require_empirical_before_submit=True)
    report = await annotator.annotate(
        [{"role": "assistant", "name": "submission_proposal", "content": "42"}],
        available_tools=["list_files", "read_file", "submit_answer"],
    )
    assert report.present_antipatterns == ()

    # 5. Graph bookkeeping explicitly tags heuristic model_type for scientific clarity.
    graph_summary = summarize_graph_bookkeeping(
        [{"node_id": "N1", "type": "H", "time": 0, "text": "Claim"}], []
    )
    assert graph_summary["model_type"] == "heuristic_graph_log_odds_v1"
