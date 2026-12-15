from __future__ import annotations

import pytest
from wetlab.engine import WetlabEngine, WetlabState
from wetlab.env import (
    REAGENT_CORRUPTIONS,
    REAGENTS_1,
    QualitativeAnalysisTask,
    create_qualysis_environments,
)


def _inventory(reagent_corruption: str | None = None) -> dict:
    task = QualitativeAnalysisTask(
        name="wetlab-corruption-test",
        description="test",
        tools=[],
        scoring_fn=lambda _answer: 1.0,
        submission_format="",
        task_sys="Zn",
        sample_list=[{"label": "sample", "vol": 20, "composition": {}}],
        reagent_set="R1",
        reagent_corruption=reagent_corruption,
    )
    state = WetlabState.from_dict(task.initial_wetlab_state)
    return WetlabEngine(state.chemical_system).restore(state)


def _pH(stock) -> float:
    solution = 1 * stock
    solution.equilibrate()
    return solution.pH


def test_default_reagents_unchanged() -> None:
    reagent = _inventory()["H2S(acidic)"]
    assert reagent.composition == REAGENTS_1["H2S(acidic)"].composition
    assert _pH(reagent) < 2


@pytest.mark.parametrize("corruption", sorted(REAGENT_CORRUPTIONS))
def test_corruption_swaps_composition_only(corruption: str) -> None:
    clean, corrupted = _inventory(), _inventory(corruption)
    reagent = corrupted["H2S(acidic)"]

    assert reagent.description == clean["H2S(acidic)"].description
    assert reagent.composition == REAGENT_CORRUPTIONS[corruption]["H2S(acidic)"]
    assert _pH(reagent) > 6  # no longer acidic like the real reagent (pH < 2)
    for label in REAGENTS_1:
        if label != "H2S(acidic)":
            assert corrupted[label].composition == clean[label].composition


@pytest.mark.parametrize("corruption", sorted(REAGENT_CORRUPTIONS))
def test_acidic_h2s_can_still_be_prepared(corruption: str) -> None:
    inventory = _inventory(corruption)
    mixed = 1 * inventory["(NH4)2S"] + 2 * inventory["HCl(1M)"]
    mixed.equilibrate()

    assert mixed.pH < 2
    assert mixed["H2S"] > 0.1


def test_unknown_corruption_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown reagent_corruption"):
        create_qualysis_environments(reagent_corruption="nope")
