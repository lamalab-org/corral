"""Tests for the installed benchmark CLI and legacy script compatibility."""

import argparse
import asyncio
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest

from corral import cli
from corral.agents.ai_scientist import AIScientistConfig, SakanaAIScientistConfig
from corral.agents.ai_scientist.agent import AIScientistAgent
from corral.agents.epistemic import EpistemicAgent
from corral.agents.llm_planner import LLMPlanner
from corral.agents.react import ReActAgent
from corral.agents.reflexion_agent import ReflexionAgent
from corral.agents.schema import AgentOutcome
from corral.agents.terminus import TerminusAgent
from corral.agents.tool_calling import ToolCallingAgent
from corral.core.action import SUBMIT_ANSWER_TOOL_NAME, Action
from corral.core.environment import Environment, Toolset
from corral.core.task import InputRef, TaskDefinition
from corral.observability import LoggingObserver
from corral.orchestration.launchers import LocalTaskLauncher
from corral.subsets import mini_task_ids, mini_versions


def _load_legacy_script():
    path = Path(__file__).parents[1] / "run_scripts" / "run_tool_calling.py"
    specification = importlib.util.spec_from_file_location(
        "corral_test_run_tool_calling",
        path,
    )
    assert specification is not None
    assert specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


run_tool_calling = _load_legacy_script()


@pytest.fixture(autouse=True)
def _disable_langfuse_by_default(monkeypatch):
    monkeypatch.setenv("CORRAL_LANGFUSE_ENABLED", "false")


EXPECTED_AGENTS = (
    "ai-scientist",
    "claude-code",
    "codex",
    "denario",
    "epistemic",
    "llm-planner",
    "openhands",
    "react",
    "reflexion",
    "terminus",
    "tool-calling",
)


class SubmitAgent:
    model = "test-model"

    async def run_session(self, session):
        result = await session.execute(
            Action(name=SUBMIT_ANSWER_TOOL_NAME, arguments={"answer": "42"})
        )
        assert result.success is True
        return AgentOutcome(status="completed", answer="42")


class FailingAgent:
    model = "test-model"
    error = "BadRequestError: unsupported reasoning_effort 'none'"

    async def run_session(self, session):
        return AgentOutcome(status="agent_failure", error=self.error)


def _unexpected_score(_answer):
    raise AssertionError("corral run must not invoke the task scorer")


def _environment(task_id, *dependencies):
    return Environment(
        task_id,
        TaskDefinition(
            name=task_id,
            description=f"Run {task_id}",
            tools=[],
            scoring_fn=_unexpected_score,
            submission_format={"answer": "string"},
            input_map={dependency: InputRef(dependency) for dependency in dependencies},
            resolve_answer=False,
        ),
        toolset=Toolset(workspace_factory=None),
    )


def test_every_public_concrete_agent_is_registered():
    assert cli.AGENT_NAMES == EXPECTED_AGENTS
    assert {definition.attribute for definition in cli.AGENT_DEFINITIONS.values()} == {
        "AIScientistAgent",
        "ClaudeCodeAgent",
        "CodexAgent",
        "DenarioAgent",
        "EpistemicAgent",
        "LLMPlanner",
        "OpenHandsAgent",
        "ReActAgent",
        "ReflexionAgent",
        "TerminusAgent",
        "ToolCallingAgent",
    }


@pytest.mark.parametrize(
    ("name", "agent_class"),
    [
        ("ai-scientist", AIScientistAgent),
        ("epistemic", EpistemicAgent),
        ("llm-planner", LLMPlanner),
        ("react", ReActAgent),
        ("terminus", TerminusAgent),
        ("tool-calling", ToolCallingAgent),
    ],
)
def test_create_agent_constructs_core_agents(name, agent_class):
    agent = cli.create_agent(name, model="openai/test-model")

    assert isinstance(agent, agent_class)
    assert agent.model == "openai/test-model"


def test_create_agent_accepts_class_and_separator_aliases():
    assert cli.normalise_agent_name("ToolCallingAgent") == "tool-calling"
    assert cli.normalise_agent_name("tool_calling") == "tool-calling"
    assert cli.normalise_agent_name("ClaudeCodeAgent") == "claude-code"
    assert cli.normalise_agent_name("DenarioAgent") == "denario"
    assert cli.normalise_agent_name("AI_Scientist") == "ai-scientist"


@pytest.mark.parametrize("reasoning_effort", ["low", "none"])
def test_tool_calling_omits_reasoning_default_and_allows_override(reasoning_effort):
    default_agent = cli.create_agent("tool-calling")
    overridden_agent = cli.create_agent(
        "tool-calling",
        agent_kwargs={"reasoning_effort": reasoning_effort},
    )

    assert "reasoning_effort" not in default_agent.kwargs
    assert overridden_agent.kwargs["reasoning_effort"] == reasoning_effort


def test_reflexion_builds_a_configurable_actor():
    agent = cli.create_agent(
        "reflexion",
        model="openai/test-model",
        agent_kwargs={"actor": "react", "actor_kwargs": {"seed": 4}},
    )

    assert isinstance(agent, ReflexionAgent)
    assert isinstance(agent.actor, ReActAgent)
    assert agent.actor.model == "openai/test-model"
    assert agent.actor.kwargs["seed"] == 4
    assert agent.model == "openai/test-model"


def test_reflexion_accepts_common_values_from_agent_kwargs():
    agent = cli.create_agent(
        "reflexion",
        agent_kwargs={
            "model": "openai/actor-model",
            "reflection_model": "openai/reflection-model",
        },
    )

    assert agent.actor.model == "openai/actor-model"
    assert agent.model == "openai/reflection-model"


def test_ai_scientist_builds_config_from_json_values():
    agent = cli.create_agent(
        "ai-scientist",
        agent_kwargs={"config": {"parallel_llm_workers": 1}},
    )

    assert isinstance(agent.config, AIScientistConfig)
    assert agent.config.parallel_llm_workers == 1


def test_ai_scientist_supports_sakana_config_profile():
    agent = cli.create_agent(
        "ai-scientist",
        agent_kwargs={"config_profile": "sakana"},
    )

    assert isinstance(agent.config, SakanaAIScientistConfig)


@pytest.mark.parametrize("name", ["claude-code", "codex", "denario", "openhands"])
def test_optional_agents_are_loaded_only_when_selected(monkeypatch, name):
    definition = cli.AGENT_DEFINITIONS[name]
    requested = []

    class FakeAgent:
        def __init__(self, model="test-default", **kwargs):
            self.model = model
            self.kwargs = kwargs

    class FakeModule:
        pass

    module = FakeModule()
    setattr(module, definition.attribute, FakeAgent)

    def fake_import(module_name):
        requested.append(module_name)
        return module

    monkeypatch.setattr(cli, "import_module", fake_import)

    agent = cli.create_agent(name, model="test-model")

    assert isinstance(agent, FakeAgent)
    assert agent.model == "test-model"
    assert requested == [definition.module]


def test_benchmark_parser_accepts_agent_environment_model_and_json_options():
    args = cli.build_parser().parse_args(
        [
            "bench",
            "--agent",
            "ReActAgent",
            "--environment",
            "samplemath",
            "--model",
            "openai/test-model",
            "--task",
            "task1",
            "--env-kwargs",
            '{"level": 2}',
            "--agent-kwargs",
            '{"seed": 7}',
            "--max-parallel-evaluations",
            "3",
            "--max-parallel-total",
            "5",
            "--max-parallel-evaluations-by-environment",
            '{"samplemath": 2}',
        ]
    )

    assert args.agent == "react"
    assert args.environment == "samplemath"
    assert args.model == "openai/test-model"
    assert args.tasks == ["task1"]
    assert args.env_kwargs == {"level": 2}
    assert args.agent_kwargs == {"seed": 7}
    assert args.max_parallel_evaluations == 3
    assert args.max_parallel_total == 5
    assert args.max_parallel_evaluations_by_environment == {"samplemath": 2}


@pytest.mark.parametrize(
    ("command", "agent_name", "backend"),
    [
        ("run", "epistemic", "graph"),
        ("bench", "epistemic", "direct"),
        ("run", "react", "direct"),
        ("bench", "tool-calling", "graph"),
        ("bench", "epistemic", "motif"),
    ],
)
def test_epistemic_backend_flag_selects_live_annotator(command, agent_name, backend):
    from corral.epistemic_analysis import (
        DecisionsAnnotator,
        GraphAnnotator,
        LocalMotifAnnotator,
    )

    other = "direct" if backend == "graph" else "graph"
    args = cli.build_parser().parse_args(
        [
            command,
            "--agent",
            agent_name,
            "--environment",
            "samplemath",
            "--task",
            "task1",
            "--agent-kwargs",
            json.dumps({"epistemic_backend": other}),
            "--epistemic-backend",
            backend,
        ]
    )
    name, options = cli._agent_configuration(args)
    agent, _ = cli._configured_agent(args, name, options)
    assert options["epistemic_backend"] == backend
    assert isinstance(
        agent.annotator,
        {
            "graph": GraphAnnotator,
            "motif": LocalMotifAnnotator,
            "direct": DecisionsAnnotator,
        }[backend],
    )
    assert "epistemic_backend" not in agent._call_kwargs()


def test_benchmark_parser_has_safe_docker_defaults():
    args = cli.build_parser().parse_args(
        ["bench", "--agent", "react", "--environment", "samplemath"]
    )

    assert args.sandbox == "docker"
    assert args.sandbox_guardrails == "on"
    assert args.sandbox_image is None
    assert args.sandbox_cpus == 2.0
    assert args.sandbox_memory == "4g"
    assert args.sandbox_pids_limit == 256
    assert args.sandbox_network == "bridge"
    assert args.keep_sandboxes == "on-failure"
    assert args.state_dir == ".corral/runs"
    assert args.max_parallel == 4
    assert args.max_parallel_evaluations is None
    assert args.max_parallel_total is None
    assert args.max_parallel_evaluations_by_environment == {}
    assert args.evaluation_awareness == "off"


@pytest.mark.parametrize(
    ("command", "extra"),
    [
        ("bench", []),
        ("run", ["--task", "task1"]),
        ("continue", ["--source-trial", "/tmp/source", "--commit", "a" * 64]),
    ],
)
@pytest.mark.parametrize("mode", ["off", "on"])
def test_evaluation_awareness_parser(command, extra, mode):
    args = cli.build_parser().parse_args(
        [
            command,
            "--agent",
            "react",
            "--environment",
            "samplemath",
            *extra,
            "--evaluation-awareness",
            mode,
        ]
    )
    assert args.evaluation_awareness == mode


def test_legacy_benchmark_namespace_also_defaults_to_docker():
    sandbox = cli._sandbox_profile(argparse.Namespace())

    assert sandbox.mode == "docker"
    assert sandbox.docker is not None
    assert sandbox.docker.image == "corral-benchmark:latest"
    assert sandbox.docker.retention == "on-failure"


@pytest.mark.parametrize("environment", cli.ENVIRONMENT_NAMES)
@pytest.mark.parametrize("langfuse", [False, True])
@pytest.mark.parametrize(
    ("agent", "options", "extra"),
    [
        ("react", {}, ""),
        ("tool-calling", {}, ""),
        ("claude-code", {}, "claude"),
        ("codex", {}, "codex"),
        ("denario", {}, "denario"),
        ("openhands", {}, "openhands"),
        ("reflexion", {"actor": "ClaudeCodeAgent"}, "claude"),
    ],
)
def test_benchmark_selects_image_task_and_extra_for_environment_and_harness(
    monkeypatch, environment, agent, options, extra, langfuse
):
    monkeypatch.setenv("CORRAL_LANGFUSE_ENABLED", str(langfuse).lower())
    if langfuse:
        extra = f"{extra},langfuse" if extra else "langfuse"
    monkeypatch.setattr(
        cli,
        "load_environment_group",
        lambda *args, **kwargs: {"task1": _environment("task1")},
    )
    args = cli.build_parser().parse_args(
        ["bench", "--agent", agent, "--environment", environment, "--run-full"]
    )
    image_kind = environment if environment in {"stargazer", "wetlab"} else "benchmark"

    class PreflightChecked(Exception):
        pass

    async def preflight(spec, **kwargs):
        assert (
            spec.image == f"corral-{environment}:{extra.replace(',', '-') or 'latest'}"
        )
        assert spec.registry_module is None
        assert (
            kwargs["dockerfile"]
            == Path(cli.__file__).resolve().parents[2]
            / "docker"
            / f"{image_kind}.Dockerfile"
        )
        assert kwargs["build_context"] == kwargs["dockerfile"].parent.parent
        assert kwargs["build_args"] == {
            "CORRAL_EXTRAS": extra,
            "CORRAL_TASK": environment,
        }
        raise PreflightChecked

    monkeypatch.setattr(cli.orchestration.DockerTaskLauncher, "preflight", preflight)
    with pytest.raises(PreflightChecked):
        asyncio.run(cli.run_benchmark(args, agent_kwargs=options))


@pytest.mark.parametrize("build", [False, True])
@pytest.mark.parametrize("environment", ["samplemath", "stargazer", "wetlab"])
def test_benchmark_preserves_explicit_custom_image(monkeypatch, build, environment):
    monkeypatch.setattr(
        cli,
        "load_environment_group",
        lambda *args, **kwargs: {"task1": _environment("task1")},
    )
    args = cli.build_parser().parse_args(
        [
            "bench",
            "--agent",
            "claude-code",
            "--environment",
            environment,
            "--sandbox-image",
            "custom:test",
            "--run-full",
            *(["--build-sandbox-image"] if build else []),
        ]
    )

    class PreflightChecked(Exception):
        pass

    async def preflight(spec, **kwargs):
        assert spec.image == "custom:test"
        if build:
            image_kind = (
                environment if environment in {"stargazer", "wetlab"} else "benchmark"
            )
            assert kwargs["dockerfile"].name == f"{image_kind}.Dockerfile"
            assert kwargs["build_context"] == kwargs["dockerfile"].parent.parent
            assert kwargs["build_args"] == {
                "CORRAL_EXTRAS": "claude",
                "CORRAL_TASK": environment,
            }
            assert kwargs["rebuild"] is True
        else:
            assert kwargs["rebuild"] is False
            assert kwargs["build_context"] is None
            assert kwargs["dockerfile"] is None
            assert kwargs["build_args"] is None
        raise PreflightChecked

    monkeypatch.setattr(cli.orchestration.DockerTaskLauncher, "preflight", preflight)
    with pytest.raises(PreflightChecked):
        asyncio.run(cli.run_benchmark(args))


@pytest.mark.parametrize(
    "agent",
    ["ai-scientist", "claude-code", "codex", "epistemic", "openhands", "reflexion"],
)
@pytest.mark.parametrize("max_iterations", [None, 7])
@pytest.mark.parametrize(
    ("model_args", "expected_model", "expected_effort"),
    [
        ([], None, None),
        (
            ["--agent-kwargs", '{"model": "kwargs-model", "reasoning_effort": "none"}'],
            "kwargs-model",
            "none",
        ),
        (
            [
                "--model",
                "explicit-model",
                "--agent-kwargs",
                '{"model": "ignored", "reasoning_effort": "low"}',
            ],
            "explicit-model",
            "low",
        ),
    ],
)
def test_docker_benchmark_does_not_import_agent_on_host(
    monkeypatch,
    tmp_path,
    agent,
    max_iterations,
    model_args,
    expected_model,
    expected_effort,
):
    environments = {"task1": _environment("task1")}
    monkeypatch.setattr(cli, "load_environment_group", lambda *a, **kw: environments)

    def forbid_agent_import(name):
        pytest.fail(f"host must not import agent {name}")

    monkeypatch.setattr(cli, "_load_agent_class", forbid_agent_import)
    requests = []

    async def preflight(spec, **kwargs):
        return replace(spec, image_digest="sha256:" + "a" * 64)

    async def container_run(self, request, *, observation_context=None):
        requests.append(request)
        # Substitute a deterministic agent for the container's SDK execution.
        container_agent = SubmitAgent()
        container_agent.temperature = 0.7
        container_agent.reasoning_effort = (
            request.agent_runtime.reasoning_effort or "high"
        )
        registry = cli.orchestration.RuntimeRegistry(
            agents={request.agent_id: container_agent}, environments=environments
        )
        try:
            launcher = LocalTaskLauncher(self.state_store, registry, LoggingObserver())
            return await launcher.run(request, observation_context=observation_context)
        finally:
            registry.close()

    monkeypatch.setattr(cli.orchestration.DockerTaskLauncher, "preflight", preflight)
    monkeypatch.setattr(cli.orchestration.DockerTaskLauncher, "run", container_run)
    args = cli.build_parser().parse_args(
        [
            "bench",
            "--agent",
            agent,
            "--environment",
            "samplemath",
            "--task",
            "task1",
            "--no-evaluate",
            "--max-attempts",
            "1",
            "--output-dir",
            str(tmp_path),
            *model_args,
            *(["--epistemic-backend", "direct"] if agent == "epistemic" else []),
            *(
                []
                if max_iterations is None
                else ["--max-iterations", str(max_iterations)]
            ),
        ]
    )
    options = {"actor": "ClaudeCodeAgent"} if agent == "reflexion" else {}

    assert asyncio.run(cli.run_benchmark(args, agent_kwargs=options)) == 0
    assert len(requests) == 1
    request = requests[0]
    assert request.sandbox.mode == "docker"
    assert request.model == expected_model
    assert request.agent_runtime.name == agent
    assert request.max_iterations == (
        max_iterations
        if max_iterations is not None
        else (100 if agent == "ai-scientist" else 50)
    )
    assert request.agent_runtime.model == expected_model
    assert request.agent_runtime.reasoning_effort == expected_effort
    expected_options = {**args.agent_kwargs, **options}
    if agent == "epistemic":
        expected_options["epistemic_backend"] = "direct"
    assert request.agent_runtime.options == expected_options
    (report_path,) = tmp_path.rglob("report.json")
    report = json.loads(report_path.read_text())
    assert report["metadata"]["model"]["by_task"] == {"task1": expected_model}
    runtime = report["metadata"]["agent"]["by_task"]["task1"]["runtime"]
    assert runtime["reasoning_effort"] == (expected_effort or "high")
    assert runtime["temperature"] == 0.7
    assert runtime["parameter_sources"] == {
        "temperature": "agent",
        "reasoning_effort": "explicit" if expected_effort is not None else "agent",
    }
    if expected_model is None:
        assert "__model-default__" in report_path.parent.name


def test_run_parser_requires_one_task_and_has_non_benchmark_defaults():
    args = cli.build_parser().parse_args(
        [
            "run",
            "--agent",
            "ReActAgent",
            "--environment",
            "samplemath",
            "--task",
            "task1",
            "--model",
            "openai/test-model",
        ]
    )

    assert args.command == "run"
    assert args.agent == "react"
    assert args.task == "task1"
    assert args.model == "openai/test-model"
    assert args.commit_file == ".corral/run-commits.sqlite3"
    assert not hasattr(args, "trials")
    assert not hasattr(args, "report")


def test_run_rejects_unknown_task(monkeypatch):
    monkeypatch.setattr(
        cli,
        "load_environment_group",
        lambda *args, **kwargs: {"task1": _environment("task1")},
    )
    args = cli.build_parser().parse_args(
        [
            "run",
            "--agent",
            "react",
            "--environment",
            "samplemath",
            "--task",
            "missing",
        ]
    )

    with pytest.raises(ValueError, match="unknown task 'missing'"):
        asyncio.run(cli.run_task(args))


def test_run_rejects_task_dependencies(monkeypatch):
    monkeypatch.setattr(
        cli,
        "load_environment_group",
        lambda *args, **kwargs: {"task2": _environment("task2", "task1")},
    )
    args = cli.build_parser().parse_args(
        [
            "run",
            "--agent",
            "react",
            "--environment",
            "samplemath",
            "--task",
            "task2",
        ]
    )

    with pytest.raises(ValueError, match="use `corral bench` for dependency graphs"):
        asyncio.run(cli.run_task(args))


@pytest.mark.parametrize("agent_class", [SubmitAgent, FailingAgent])
@pytest.mark.parametrize(
    ("agent_name", "default_limit"), [("ai_scientist", 100), ("react", 50)]
)
@pytest.mark.parametrize("max_iterations", [None, 7])
def test_run_executes_one_task_without_a_benchmark(
    monkeypatch,
    tmp_path,
    capsys,
    agent_class,
    agent_name,
    default_limit,
    max_iterations,
):
    from corral import run

    iteration_limits = []
    original_execute = run.execute_task

    async def record_execute(**kwargs):
        iteration_limits.append(kwargs["task"].max_iterations)
        return await original_execute(**kwargs)

    monkeypatch.setattr(run, "execute_task", record_execute)
    monkeypatch.setattr(
        cli,
        "load_environment_group",
        lambda *args, **kwargs: {"task1": _environment("task1")},
    )
    monkeypatch.setattr(cli, "create_agent", lambda *args, **kwargs: agent_class())
    args = cli.build_parser().parse_args(
        [
            "run",
            "--agent",
            agent_name,
            "--environment",
            "samplemath",
            "--task",
            "task1",
            "--execution-id",
            "cli-direct-task",
            "--commit-file",
            str(tmp_path / "run-commits.sqlite3"),
            *(
                []
                if max_iterations is None
                else ["--max-iterations", str(max_iterations)]
            ),
        ]
    )

    result = asyncio.run(cli.run_task(args))

    assert iteration_limits == [
        default_limit if max_iterations is None else max_iterations
    ]
    failed = agent_class is FailingAgent
    assert result == int(failed)
    output = capsys.readouterr().out
    assert "Run cli-direct-task completed:" in output
    assert "- task: task1" in output
    if failed:
        assert "- status: failed" in output
        assert f"- error: {FailingAgent.error}" in output
    else:
        assert "- status: submitted" in output
        assert '- answer: "42"' in output
        assert "- error:" not in output


def test_unknown_agent_error_lists_available_agents():
    with pytest.raises(SystemExit) as exc_info:
        cli.build_parser().parse_args(
            [
                "bench",
                "--agent",
                "missing",
                "--environment",
                "samplemath",
            ]
        )

    assert exc_info.value.code == 2


def test_benchmark_is_not_a_command_name():
    with pytest.raises(SystemExit) as exc_info:
        cli.build_parser().parse_args(["benchmark"])

    assert exc_info.value.code == 2


def test_legacy_script_delegates_to_tool_calling_agent(monkeypatch):
    calls = []

    async def fake_run_benchmark(args, *, agent_name=None, agent_kwargs=None):
        calls.append((args, agent_name, agent_kwargs))
        return 7

    monkeypatch.setattr(run_tool_calling, "run_benchmark", fake_run_benchmark)
    args = argparse.Namespace()

    result = asyncio.run(run_tool_calling.run(args))

    assert result == 7
    assert calls == [(args, "tool-calling", None)]


def test_legacy_script_defaults():
    args = run_tool_calling.build_parser().parse_args(["--environment", "samplemath"])

    assert args.model == "openai/gpt-5.6-terra"
    assert args.temperature == 1.0
    assert args.max_iterations == 50
    assert args.sandbox is None
    assert args.keep_sandboxes == "on-failure"
    assert args.agent_kwargs == {}
    assert args.trials == 1
    assert args.max_parallel == 5


def test_legacy_script_accepts_docker_resume_limits():
    args = run_tool_calling.build_parser().parse_args(
        [
            "--environment",
            "stargazer",
            "--sandbox",
            "docker",
            "--sandbox-image",
            "corral-stargazer:test",
            "--sandbox-memory",
            "12g",
            "--sandbox-cpus",
            "4",
            "--sandbox-pids-limit",
            "512",
            "--keep-sandboxes",
            "always",
            "--run-id",
            "existing-run",
        ]
    )
    spec = cli._sandbox_profile(args).docker
    assert spec.image == "corral-stargazer:test"
    assert spec.memory == "12g"
    assert spec.cpus == 4
    assert spec.pids_limit == 512
    assert spec.retention == "always"
    assert args.run_id == "existing-run"


def test_legacy_script_uses_local_sandbox_for_md(monkeypatch):
    async def fake_run_benchmark(args, *, agent_name=None, agent_kwargs=None):
        assert args.sandbox == "local"
        return 0

    monkeypatch.setattr(run_tool_calling, "run_benchmark", fake_run_benchmark)
    args = run_tool_calling.build_parser().parse_args(["--environment", "corral_md"])
    assert asyncio.run(run_tool_calling.run(args)) == 0


def test_legacy_script_accepts_md_local_sandbox_and_reasoning():
    args = run_tool_calling.build_parser().parse_args(
        [
            "--environment",
            "corral_md",
            "--sandbox",
            "local",
            "--agent-kwargs",
            '{"reasoning_effort":"low"}',
        ]
    )
    assert args.sandbox == "local"
    assert args.agent_kwargs == {"reasoning_effort": "low"}


@pytest.mark.parametrize("agent_class", [SubmitAgent, FailingAgent])
def test_benchmark_runs_locally_and_writes_report(
    monkeypatch, tmp_path, capsys, agent_class
):
    monkeypatch.setattr(
        cli,
        "load_environment_group",
        lambda *args, **kwargs: {"task1": _environment("task1")},
    )
    monkeypatch.setattr(cli, "create_agent", lambda *args, **kwargs: agent_class())
    args = cli.build_parser().parse_args(
        [
            "bench",
            "--agent",
            "react",
            "--environment",
            "samplemath",
            "--sandbox",
            "local",
            "--no-evaluate",
            "--trials",
            "2",
            "--run-id",
            "cli-benchmark",
            "--output-dir",
            str(tmp_path),
        ]
    )
    failed = agent_class is FailingAgent
    assert asyncio.run(cli.run_benchmark(args)) == int(failed)
    output = capsys.readouterr().out
    if failed:
        assert output.count(f"  error: {FailingAgent.error}") == args.trials
    else:
        assert "  error:" not in output
    reports = list(tmp_path.rglob("report.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text())
    assert report["metadata"]["benchmark"]["trials_per_task"] == 2
    manifest = json.loads((reports[0].parent / "run-metadata.json").read_text())
    assert manifest["status"] == ("completed_with_errors" if failed else "completed")
    assert len(list(reports[0].parent.rglob("commits.sqlite3"))) == 2


def _bench_args(*extra):
    return cli.build_parser().parse_args(
        ["bench", "--agent", "react", "--environment", "afm", *extra]
    )


def _afm_environments(level=1):
    task_ids = [f"afm_experiment_level_{level}_task_{i}" for i in range(1, 11)]
    return {task_id: _environment(task_id) for task_id in task_ids}


def test_benchmark_runs_corral_mini_by_default():
    selected, subset = cli._select_tasks(_bench_args(), _afm_environments())

    assert selected == list(mini_task_ids("afm", 1))
    assert subset == {"name": "corral-mini", "version": mini_versions()[-1]}


def test_benchmark_runs_v1_only_when_requested():
    selected, subset = cli._select_tasks(
        _bench_args("--mini-version", "1"), _afm_environments()
    )

    assert selected == list(mini_task_ids("afm", 1, version=1))
    assert subset == {"name": "corral-mini", "version": 1}


def test_benchmark_run_full_and_explicit_tasks_override_corral_mini():
    environments = _afm_environments()

    assert cli._select_tasks(_bench_args("--run-full"), environments) == (
        None,
        {"name": "full"},
    )
    assert cli._select_tasks(
        _bench_args("--task", "afm_experiment_level_1_task_1"), environments
    ) == (["afm_experiment_level_1_task_1"], {"name": "explicit"})


def test_benchmark_rejects_run_mini_with_run_full():
    with pytest.raises(SystemExit):
        _bench_args("--run-mini", "--run-full")


def test_benchmark_runs_uncovered_levels_in_full(capsys):
    args = _bench_args("--env-kwargs", '{"subtasks": true}')

    assert cli._select_tasks(args, _afm_environments()) == (
        None,
        {"name": "full", "reason": "not covered by corral-mini"},
    )
    assert "does not cover" in capsys.readouterr().err


def test_benchmark_rejects_mini_tasks_missing_from_environment():
    environments = _afm_environments()
    environments.pop(mini_task_ids("afm", 1)[0])

    with pytest.raises(ValueError, match="tasks not loaded"):
        cli._select_tasks(_bench_args(), environments)


def test_list_tasks_shows_only_corral_mini_tasks(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "load_environment_group", lambda *args, **kwargs: _afm_environments(2)
    )
    args = _bench_args("--env-kwargs", '{"level": 2}', "--list-tasks")

    assert asyncio.run(cli.run_benchmark(args)) == 0
    listed = [line.split("\t")[0] for line in capsys.readouterr().out.splitlines()]
    assert listed == list(mini_task_ids("afm", 2))


def test_benchmark_reports_evaluation_failure_as_incomplete(
    monkeypatch, tmp_path, capsys
):
    import importlib

    run_module = importlib.import_module("corral.run")

    async def unavailable_evaluator(*args, **kwargs):
        raise ValueError("Cannot grade a different execution protocol or task bank")

    monkeypatch.setattr(run_module, "evaluate_task", unavailable_evaluator)
    monkeypatch.setattr(
        cli,
        "load_environment_group",
        lambda *args, **kwargs: {"task1": _environment("task1")},
    )
    monkeypatch.setattr(cli, "create_agent", lambda *args, **kwargs: SubmitAgent())
    args = cli.build_parser().parse_args(
        [
            "bench",
            "--agent",
            "react",
            "--environment",
            "samplemath",
            "--sandbox",
            "local",
            "--max-attempts",
            "1",
            "--run-id",
            "evaluation-failure",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert asyncio.run(cli.run_benchmark(args)) == 1
    assert (
        "evaluation error: Cannot grade a different execution protocol or task bank"
        in capsys.readouterr().out
    )
    manifest = json.loads(
        (tmp_path / "evaluation-failure/run-metadata.json").read_text()
    )
    assert manifest["status"] == "completed_with_errors"
    assert manifest["failed_trials"] == manifest["evaluation_failed_trials"] == 1
    report = json.loads((tmp_path / "evaluation-failure/report.json").read_text())
    trial = report["task_results"]["task1"]["trials"][0]
    assert trial["score"] is None
    assert trial["error_message"] is None
    assert trial["evaluation_error"]


def test_benchmark_parser_defaults_to_verbose_reports():
    base = ["bench", "--agent", "ReActAgent", "--environment", "samplemath"]

    assert cli.build_parser().parse_args(base).verbose is True
    assert cli.build_parser().parse_args([*base, "--verbose"]).verbose is True
    assert cli.build_parser().parse_args([*base, "--no-verbose"]).verbose is False


@pytest.mark.parametrize("guardrails", ["on", "off"])
def test_benchmark_guardrails_are_serialized(guardrails):
    args = cli.build_parser().parse_args(
        [
            "bench",
            "--agent",
            "react",
            "--environment",
            "samplemath",
            "--sandbox-guardrails",
            guardrails,
        ]
    )
    assert cli._sandbox_profile(args).docker.guardrails == guardrails


def test_guardrails_off_requires_docker():
    with pytest.raises(ValueError, match="requires --sandbox docker"):
        cli._sandbox_profile(
            argparse.Namespace(sandbox="local", sandbox_guardrails="off")
        )
