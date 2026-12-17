"""One trial's append-only passage graph and evidence-grounded pattern feedback."""

import os
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from corral.epistemic_analysis.annotation_transcript import (
    live_annotation_trace,
    scientific_messages,
)
from corral.epistemic_analysis.annotators.generative import GenerativeGraphExtractor
from corral.epistemic_analysis.annotators.incremental import extend_graph
from corral.epistemic_analysis.annotators.local import (
    GraphAnnotator,
    GraphQuestionClient,
    create_provider,
)
from corral.epistemic_analysis.explanations import (
    explanation_schema,
    parse_explanations,
)
from corral.epistemic_analysis.live_checks import (
    GROUNDED_LIVE_VERIFICATION,
    live_checks,
)
from corral.epistemic_analysis.motif_witnesses import motif_witnesses
from corral.epistemic_analysis.motifs import MOTIFS
from corral.epistemic_analysis.patterns import DESCRIPTIVE_ANTIPATTERNS
from corral.epistemic_analysis.pipeline import annotate_trace
from corral.epistemic_analysis.schema import (
    EpistemicReport,
    MotifAssessment,
    content_hash,
)

from .local import LocalAnnotator, current_session_key, provider_config
from .proposal_windows import assess_proposal, validate_verdicts

DEFAULT_SUBMISSION_PROFILE = Path(__file__).with_name("reviewer-profile.json")
LLM_STATUSES = ("active", "resolved", "absent", "uncertain")


class SubmissionReviewer(GraphAnnotator):
    """Incremental graph feedback on turns and seven independent checks on proposals."""

    def __init__(
        self, *, reviewer="llm", profile=None, tool_output_max_chars=None, **kwargs
    ):
        if reviewer not in ("llm", "knowline"):
            raise ValueError("Submission reviewer must be 'llm' or 'knowline'")
        self.reviewer = reviewer
        super().__init__(
            profile=profile
            or os.getenv("CORRAL_ANNOTATION_PROFILE")
            or DEFAULT_SUBMISSION_PROFILE,
            tool_output_max_chars=6000
            if tool_output_max_chars is None
            else tool_output_max_chars,
            **kwargs,
        )
        if self.extraction != "generative-short":
            raise ValueError(
                "SubmissionReviewer requires generative-short graph extraction"
            )

    @property
    def decision_config(self):
        if self.reviewer == "llm":
            return self.provider_config
        return provider_config("annotation", profile=self.profile)

    async def verify_matches(self, provider, graph, start, matches, task):
        nodes = {n["node_id"]: n for n in graph.nodes}
        examples = {}
        for m in MOTIFS:
            groups = matches.get(m.name)
            if (
                not groups
                or m.kind != "antipattern"
                or m.name in DESCRIPTIVE_ANTIPATTERNS
            ):
                continue
            # Verify against the current decision. Earlier witnesses are context,
            # and earlier trace messages are never submitted for annotation again.
            order = sorted(
                groups, key=lambda g: max(nodes[n]["time"] for n in g), reverse=True
            )
            examples[m.name] = [
                [
                    {
                        "description": nodes[n]["text"][:160],
                        "support": nodes[n]["support"][:2],
                    }
                    for n in group
                ]
                for group in order[:3]
            ]
        if not examples:
            return {}, None
        view = graph.annotation_view["messages"]
        fresh = [{**m, "message_id": i} for i, m in enumerate(view) if i >= start]
        specs = {m.name: m.criteria for m in MOTIFS if m.name in examples}
        body = provider.chat_body(
            GROUNDED_LIVE_VERIFICATION,
            {
                "task": task,
                "new_messages": fresh,
                "graph_match_evidence": examples,
                "candidate_patterns": specs,
            },
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "graph_match_feedback",
                    "strict": True,
                    "schema": explanation_schema(list(examples), grounded=True),
                },
            },
        )
        exchange = await provider.infer(body)
        findings = parse_explanations(
            provider.text(exchange["response"]), list(examples), source_messages=view
        )
        return findings, exchange

    async def _graph_report(self, messages, task, previous_report):
        previous = previous_report.graph if previous_report is not None else None
        trace = live_annotation_trace(messages, task)
        start = 0 if previous is None else len(previous["messages"])
        if (
            previous
            and trace.messages == previous["messages"]
            and trace.message_sources == previous["message_sources"]
        ):
            return replace(
                previous_report, usage=dict.fromkeys(previous_report.usage, 0)
            )
        provider = self._build_provider(self.provider_config)
        q = GraphQuestionClient(
            provider,
            self.artifact_root / uuid4().hex,
            {},
            reuse=False,
            persist=self.persist_exchanges,
        )
        started = perf_counter()
        try:
            if previous is None:
                await provider.preflight()
                extractor = GenerativeGraphExtractor(q, short_citations=True)
                graph = await annotate_trace(
                    trace, extractor.backend(stop_at_submission=False), self.config
                )
            else:
                graph = await extend_graph(trace, self.config, previous, q)
            if graph.annotation_status != "complete":
                raise ValueError(f"Incomplete graph: {graph.qc.get('review_issues')}")
            positive, negative = motif_witnesses(graph.nodes, graph.edges)
            matches = {**positive, **negative}
            evidence, exchange = await self.verify_matches(
                provider, graph, start, negative, task
            )
        finally:
            await provider.close()
        assessments = []
        for m in MOTIFS:
            active = bool(matches.get(m.name))
            finding = evidence.get(m.name, {})
            explanation = finding.get("explanation")
            if finding.get("supported"):
                explanation = (
                    f"You wrote “{finding['assistant_excerpt']}”. {explanation}"
                )
            assessments.append(
                MotifAssessment(
                    name=m.name,
                    kind=m.kind,
                    family=m.family,
                    status="active" if active else "absent",
                    confidence=None,
                    probabilities={},
                    selected=active,
                    explanation=explanation,
                    explanation_supported=finding.get("supported"),
                    verification_source=finding or None,
                )
            )
        document = graph.to_dict()
        trajectory = scientific_messages(messages)
        return EpistemicReport(
            model=self.model,
            assessed_at=datetime.now(timezone.utc).isoformat(),
            message_count=len(trajectory),
            trajectory_sha256=content_hash(trajectory),
            assessments=tuple(assessments),
            usage=self._usage(q, exchange),
            raw_response={
                "backend": "graph",
                "first_new_message": start,
                "new_message_count": len(trace.messages) - start,
                "requests": q.exchanges,
                "pattern_counts": {
                    m.name: len(matches.get(m.name, ())) for m in MOTIFS
                },
            },
            raw_explanation_response=exchange,
            selection_policy={
                "name": "incremental-graph-grounded-feedback",
                "source": "accumulated graph motifs and current-turn quote verification",
            },
            graph=document,
            timings_s={"total": perf_counter() - started},
        )

    async def annotate(self, messages, *, task="", checks=(), available_tools=None):
        trace = scientific_messages(messages)
        proposal = bool(trace and trace[-1].get("name") == "submission_proposal")
        expected = live_checks(submission=proposal)
        if [c.name for c in checks] != [c.name for c in expected]:
            raise ValueError(
                "Submission marker disagrees with the scaffold's check list"
            )
        key = current_session_key()
        cached = self._get_incremental_state(key)
        previous_report, attempt = cached or (None, 0)
        graph_report = await self._graph_report(messages, task, previous_report)
        self._put_incremental_state(key, (graph_report, attempt))
        if not proposal:
            return graph_report
        attempt += 1
        self._put_incremental_state(key, (graph_report, attempt))
        config = self.decision_config
        if self.reviewer == "knowline" and config.provider != "knowline":
            raise ValueError(
                "Submission checks require the native local decision model"
            )
        # Score proposals and verify candidate findings on the graph chat route in LLM mode.
        if self.reviewer == "llm":
            expected = tuple(
                replace(
                    check,
                    statuses=LLM_STATUSES,
                    instructions=check.instructions
                    + (
                        "\nJudge the current proposal against all recorded evidence, including earlier proposals "
                        "and repairs. If it corrects one claim but still relies on another qualifying defect "
                        "under this check, mark the check active. Use resolved only when all qualifying "
                        "defects under that check have been repaired."
                    ),
                )
                for check in expected
            )
        decisions = LocalAnnotator(
            profile=self.profile,
            provider_config=asdict(config),
            explanation_config=asdict(self.provider_config)
            if self.reviewer == "llm"
            else self._explanation_options,
            pattern_active_cutoffs=self.pattern_active_cutoffs,
        )
        decisions.controller_relay_root = self.controller_relay_root
        provider = create_provider(config, **self._relay_options(config))
        questions = GraphQuestionClient(
            provider,
            self.artifact_root / "decision" / uuid4().hex,
            {"task": task},
            reuse=False,
        )
        try:
            await provider.preflight()
            verdicts, verification, windows = await assess_proposal(
                decisions, questions, expected, trace, task, available_tools
            )
        finally:
            await decisions.aclose()
            await provider.close()
        validate_verdicts(verdicts, expected, config.provider)
        models_used = sorted({request["model"] for request in questions.exchanges})
        extra_usage = decisions._usage(
            questions, verification, *(w["verification"] for w in windows)
        )
        usage = {
            k: graph_report.usage.get(k, 0) + extra_usage.get(k, 0)
            for k in graph_report.usage.keys() | extra_usage.keys()
        }
        # Keep independent decision verdicts, including absent results, for audit.
        # When both methods cover one label, either supported finding can hold it.
        merged = {a.name: a for a in graph_report.assessments}
        overlap = {}
        for v in verdicts:
            old = merged.get(v.name)
            if old is not None:
                overlap[v.name] = asdict(old)
            if old is None or v.explanation_supported or not old.explanation_supported:
                merged[v.name] = v
        return replace(
            graph_report,
            usage=usage,
            assessments=tuple(merged.values()),
            raw_response={
                **graph_report.raw_response,
                "submission_gate": {
                    "reviewer": self.reviewer,
                    "model": config.model,
                    "models_used": models_used,
                    "revision": config.revision,
                    "attempt": attempt,
                    "full_scientific_message_count": len(trace),
                    "full_trace_hash": content_hash(trace),
                    "windows": windows,
                    "checks": [asdict(v) for v in verdicts],
                    "requests": questions.exchanges,
                    "verification": verification,
                    "overlapping_graph_assessments": overlap,
                },
            },
            selection_policy={
                **graph_report.selection_policy,
                "submission_gate": "independent decisions on each full proposal trace, with source-verified active findings",
            },
        )
