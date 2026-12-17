"""Retrosynthesis environment definitions."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from retrosynthesis.catalog_profile import CATALOG_SERVICE, install_unconfined_profile
from retrosynthesis.checks import check_database
from retrosynthesis.config import get_db_config
from retrosynthesis.score import (
    check_reactants,
    score_final,
    score_final_without_price,
)
from retrosynthesis.tools import create_tools

from corral.core.environment import Environment, Toolset, build_environments
from corral.core.resources import declare_file_resource
from corral.core.state import ExecutionState
from corral.core.task import TaskDefinition, with_fixed_inputs
from corral.report.logging import event, exception_fields
from corral.runtime import permissions

BASE_WORK_DIR = os.environ.get("CORRAL_WORK_DIR", "CORRAL_WORK_DIR/rethrosynthesis")

SCORING_FUNCTIONS = {
    "score_final": score_final,
    "check_reactants": check_reactants,
    "score_final_without_price": score_final_without_price,
}


def load_tasks_from_json(
    json_path: Path, work_dir: str = BASE_WORK_DIR
) -> dict[str, TaskDefinition]:
    task_files = json_path.glob("*.json")
    tasks = {}
    for task_file in task_files:
        if not Path(task_file).exists():
            raise ValueError(f"Task file {task_file} is not a valid file.")

        with task_file.open() as f:
            task_data = json.load(f)
        for task in task_data:
            task_id = task["id"]
            initial_input = task.get("initial_inputs", {})
            initial_input["work_dir"] = work_dir
            raw_target = task["output"][0]["target"]
            scoring_name = task["scoring_function"]
            tasks[task_id] = TaskDefinition(
                name=task["name"],
                description=task["input"]["prompt"],
                tools=task.get("tools", []),
                scoring_fn=with_fixed_inputs(
                    SCORING_FUNCTIONS[scoring_name],
                    target=raw_target,
                ),
                scorer_version=(
                    "retrosynthesis-prescribed-route-v4"
                    if scoring_name in {"check_reactants", "score_final_without_price"}
                    else "retrosynthesis-route-v2"
                ),
                scoring_inputs=raw_target,
                submission_format=task.get("submission_format", ""),
                initial_input=initial_input,
                prompt_fn=_retro_prompt,
                resolve_answer=False,
            )
    return tasks


def _retro_prompt(env: Environment, _state: ExecutionState) -> str:
    """Render task instructions and connection details for terminal users."""
    task = env.current_task
    catalog = ""
    if "terminal" in env.tools:
        db = get_db_config()
        catalog = (
            f"The terminal can query the PostgreSQL reaction catalog at "
            f"{db['host']}:{db['port']} (database {db['database']}).\n\n"
        )
        if os.environ.get("RETRO_DB_SERVICE") == CATALOG_SERVICE:
            catalog += (
                "The terminal has a read-only PostgreSQL profile in "
                "`.pg_service.conf` at `$PGSERVICEFILE`. Run SQL directly with psql.\n"
                "```sh\npsql -X -w \"service=retro\" -c 'SELECT current_user;'\n```\n"
                "You can also connect in Python.\n"
                "```python\nimport psycopg2\n"
                'conn = psycopg2.connect("service=retro")\n```\n'
                "Authentication is preconfigured. Do not print or copy the password file.\n\n"
            )
    prompt = (
        f"{task.description}\n\n"
        f"{catalog}"
        "Please return your answer in this format so I can use it directly:\n"
        f"{task.submission_format}\n\n"
    )

    event(
        "DEBUG",
        "environment.prompt_generated",
        subsystem="runtime",
        benchmark="retrosynthesis",
        task_id=env.task_id,
        prompt=prompt,
    )
    return prompt


def create_rethrosynthesis_environments(
    work_dir: str = BASE_WORK_DIR,
    subtask_level: bool = False,
    level: int = 2,
) -> dict[str, Environment]:
    """Create environments for the rethrosynthesis benchmark tasks."""
    started = perf_counter()
    if subtask_level:
        raise ValueError("Retrosynthesis provides full-route tasks at levels 2 and 3.")
    if (
        permissions.guardrails_disabled()
        and os.environ.get("RETRO_DB_SERVICE") == CATALOG_SERVICE
    ):
        install_unconfined_profile()
    name = "rethrosynthesis"
    event(
        "INFO",
        "environment.started",
        subsystem="runtime",
        benchmark=name,
        operation="create",
    )
    json_path = Path(__file__).parent.parent / "environments" / f"level_{level}" / "tasks_json"
    event(
        "DEBUG",
        "environment.tasks_loading",
        subsystem="runtime",
        benchmark=name,
        task_source=str(json_path),
    )
    try:
        if not json_path.exists():
            raise ValueError(f"Task file {json_path} does not exist.")
        tasks = load_tasks_from_json(json_path, work_dir=work_dir)
        tool_pool = create_tools()
        buyables_path = Path(__file__).parent / "data" / "buyables.sqlite"
        buyables_resource = declare_file_resource(
            "buyables_database",
            buyables_path,
            runtime_version="retrosynthesis-buyables-v1",
        )
        environments = build_environments(
            tasks,
            base_work_dir=work_dir,
            name=name,
            toolset=Toolset(
                pool=tool_pool,
                common=tool_pool,
                workspace_factory=None,
            ),
            file_resources={"buyables_database": buyables_resource},
            file_resource_sources={"buyables_database": buyables_path},
        )
    except Exception as exc:
        event(
            "ERROR",
            "environment.failed",
            subsystem="runtime",
            benchmark=name,
            operation="create",
            status="failed",
            duration_ms=round((perf_counter() - started) * 1000, 3),
            **exception_fields(exc),
        )
        raise

    event(
        "INFO",
        "environment.completed",
        subsystem="runtime",
        benchmark=name,
        operation="create",
        status="completed",
        duration_ms=round((perf_counter() - started) * 1000, 3),
        environment_count=len(environments),
    )
    return environments


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect retrosynthesis environments")

    parser.add_argument(
        "--level",
        type=int,
        default=2,
        choices=(2, 3),
        help="Retrosynthesis benchmark level",
    )
    args = parser.parse_args()

    # Check database availability and schema before starting the environment
    check_started = perf_counter()
    event(
        "INFO",
        "environment.database_check_started",
        subsystem="runtime",
        benchmark="retrosynthesis",
    )
    try:
        check_database()
    except (ConnectionError, ValueError) as exc:
        event(
            "ERROR",
            "environment.database_check_failed",
            subsystem="runtime",
            benchmark="retrosynthesis",
            status="failed",
            duration_ms=round((perf_counter() - check_started) * 1000, 3),
            remediation="Run the retrosynthesis database setup script.",
            **exception_fields(exc),
        )
        raise SystemExit(1) from exc
    event(
        "INFO",
        "environment.database_check_completed",
        subsystem="runtime",
        benchmark="retrosynthesis",
        status="completed",
        duration_ms=round((perf_counter() - check_started) * 1000, 3),
    )

    Path(BASE_WORK_DIR).mkdir(parents=True, exist_ok=True)

    # Create all environments with file system tools
    environments = create_rethrosynthesis_environments(
        work_dir=BASE_WORK_DIR, level=args.level
    )

    for env_id, env in environments.items():
        event(
            "DEBUG",
            "environment.created",
            subsystem="runtime",
            benchmark="retrosynthesis",
            task_id=env_id,
            task_name=env.current_task.name,
            dependencies=sorted(env.current_task.dependencies()),
        )
