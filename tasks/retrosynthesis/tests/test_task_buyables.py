"""Regression tests for task-leaf coverage and level-3 price budgets."""

import json
import os
import runpy
from contextlib import closing
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

import psycopg2
import pytest
from retrosynthesis import retrosynthesis_utils
from retrosynthesis.price_db import canonicalize_smiles, lookup_prices
from retrosynthesis.score import (
    collect_leaf_molecules,
    score_final,
    score_final_without_price,
)
from retrosynthesis.tools import verify_step

ENVIRONMENTS = Path(__file__).parents[1] / "environments"


def _task(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))[0]


def _reference_leaves(task_number: int) -> list[str]:
    path = ENVIRONMENTS / "level_2" / "tasks_json" / f"make_{task_number}.json"
    return collect_leaf_molecules(_task(path)["output"][0]["target"])


@pytest.mark.parametrize("task_number", range(1, 11))
def test_all_reference_route_leaves_are_buyable(task_number):
    leaves = _reference_leaves(task_number)
    prices = lookup_prices(leaves)

    assert all(prices[smiles] is not None for smiles in leaves)


@pytest.mark.parametrize("task_number", range(1, 11))
def test_catalog_templates_reproduce_reference_route(task_number, monkeypatch):
    dsn = os.getenv("RETRO_TEST_DB_DSN")
    if not dsn:
        pytest.skip("Set RETRO_TEST_DB_DSN to test the restored catalog")

    def connect():
        conn = psycopg2.connect(dsn)
        conn.set_session(readonly=True)
        return conn

    monkeypatch.setattr(retrosynthesis_utils, "get_production_connection", connect)
    route = _task(ENVIRONMENTS / "level_2" / "tasks_json" / f"make_{task_number}.json")[
        "output"
    ][0]["target"]
    level_3 = _task(ENVIRONMENTS / "level_3" / "tasks_json" / f"make_{task_number}.json")[
        "output"
    ][0]["target"]

    with closing(connect()) as conn, conn.cursor() as cur:
        pending = [route]
        while pending:
            product = pending.pop()
            for step in product.get("children", []):
                template_id = step["template_id"]
                cur.execute(
                    """SELECT mol_from_smiles(%s) @> product_qmol
                       FROM reactions WHERE reaction_id = %s""",
                    (product["smiles"], template_id),
                )
                assert cur.fetchone() == (True,), template_id
                outcomes = retrosynthesis_utils.apply_template_retro(
                    product["smiles"], str(template_id)
                )
                expected = sorted(
                    canonicalize_smiles(node["smiles"]) for node in step["children"]
                )
                assert any(
                    sorted(map(canonicalize_smiles, outcome)) == expected
                    for outcome in outcomes
                ), template_id
                assert verify_step.execute(
                    molecule_smiles=product["smiles"],
                    template_id=str(template_id),
                    precursors=[node["smiles"] for node in step["children"]],
                ) == "True", template_id
                pending.extend(step["children"])

    assert score_final_without_price(route, route) == 1
    assert score_final(route, level_3) == 1


@pytest.mark.parametrize("task_number", [1, 2, 3, 4, 9, 10])
def test_tight_budgets_are_ten_percent_above_reference_cost(task_number):
    leaves = _reference_leaves(task_number)
    prices = lookup_prices(leaves)
    reference_cost = sum(prices[smiles]["price_usd_per_g"] for smiles in leaves)
    expected_budget = (Decimal(str(reference_cost)) * Decimal("1.10")).quantize(
        Decimal("0.01"), rounding=ROUND_CEILING
    )

    task_path = ENVIRONMENTS / "level_3" / "tasks_json" / f"make_{task_number}.json"
    actual_budget = _task(task_path)["output"][0]["target"]["prize"]

    assert Decimal(str(actual_budget)) == expected_budget


@pytest.mark.parametrize("level", [2, 3])
def test_existing_generators_include_all_ten_tasks(level, tmp_path):
    directory = ENVIRONMENTS / f"level_{level}"
    generator = runpy.run_path(str(directory / "generate_tasks.py"))
    generator["main"](tmp_path)

    assert len(list(tmp_path.glob("*.json"))) == 10
    for number in range(1, 11):
        generated = _task(tmp_path / f"make_{number}.json")
        committed = _task(directory / "tasks_json" / f"make_{number}.json")
        for key in ("id", "input", "output", "scoring_function", "tools"):
            assert generated[key] == committed[key]


@pytest.mark.parametrize("level", [2, 3])
def test_agent_prompt_contains_only_the_instructions_and_submission_format(
    tmp_path, level
):
    from corral.runtime.environment_loader import load_environment_group

    options = {"work_dir": str(tmp_path), "level": level}
    environments = load_environment_group("retrosynthesis", env_kwargs=options)
    assert len(environments) == 10
    for number in range(1, 11):
        task = _task(
            ENVIRONMENTS / f"level_{level}" / "tasks_json" / f"make_{number}.json"
        )
        env = environments[task["id"]]
        prompt = env.initial_event(execution_id="prompt-regression").task["prompt"]
        assert prompt == (
            f"{task['input']['prompt']}\n\n"
            "Please return your answer in this format so I can use it directly:\n"
            f"{task['submission_format']}\n\n"
        )
        assert task["name"] not in prompt
        if "uuid" in task:
            assert task["uuid"] not in prompt


@pytest.mark.parametrize("level", [2, 3])
@pytest.mark.parametrize("managed", [True, False])
def test_docker_terminal_prompt_includes_public_catalog_address(
    tmp_path, monkeypatch, level, managed
):
    from corral.runtime.environment_loader import load_environment_group
    from corral.workspace import AbsoluteWorkspaceFilesystem, build_terminal_tool

    monkeypatch.setenv("RETRO_DB_HOST", "corral-retro-db")
    monkeypatch.delenv("RETRO_SCORER_DB_HOST", raising=False)
    if managed:
        monkeypatch.setenv("RETRO_DB_SERVICE", "retro")
    else:
        monkeypatch.delenv("RETRO_DB_SERVICE", raising=False)
    monkeypatch.setenv("RETRO_DB_PORT", "5432")
    monkeypatch.setenv("RETRO_DB_NAME", "reactions_production_db")
    monkeypatch.setenv("RETRO_DB_PASSWORD", "private-test-value")
    env = load_environment_group(
        "retrosynthesis", env_kwargs={"work_dir": str(tmp_path), "level": level}
    )[f"make_1_lvl{level}"]
    env.tools["terminal"] = build_terminal_tool(AbsoluteWorkspaceFilesystem(tmp_path))
    prompt = env.initial_event(execution_id="terminal-prompt").task["prompt"]
    assert "corral-retro-db:5432 (database reactions_production_db)" in prompt
    assert "private-test-value" not in prompt
    assert ('psql -X -w "service=retro"' in prompt) == managed
    assert ('psycopg2.connect("service=retro")' in prompt) == managed
    assert (".pg_service.conf" in prompt) == managed
    assert ("$PGSERVICEFILE" in prompt) == managed


def test_removed_level_two_subtasks_are_unavailable(tmp_path):
    from corral.runtime.environment_loader import load_environment_group

    with pytest.raises(ValueError, match="full-route tasks"):
        load_environment_group(
            "retrosynthesis", env_kwargs={"work_dir": str(tmp_path), "level": 2, "subtasks": True}
        )
