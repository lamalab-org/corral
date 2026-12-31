"""Initial measurements in the prompt (input-data corruption ablation)."""

import json
import sys

import pytest
from spectra_elucidation import env as spectra_env
from spectra_elucidation import initial_measurements as im
from spectra_elucidation.env import _spectra_prompt, create_spectra_elu_environments
from spectra_elucidation.tools import create_tools

IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
ASPIRIN = "OC(=O)c1ccccc1OC(C)=O"  # a level-1 target, written differently
ALL = list(im.SPECTRA)


def _fake(smiles: str, key: str) -> str:
    return f"<{key} of {im.canonical(smiles)}>"


@pytest.fixture
def measurements(monkeypatch):
    data = {
        im.canonical(s): {k: _fake(s, k) for k in im.SPECTRA} for s in im.all_targets()
    }
    data[im.canonical(IBUPROFEN)] = {"ms": _fake(IBUPROFEN, "ms")}
    monkeypatch.setattr(spectra_env, "load_measurements", lambda: data)
    return data


def _prompts(**kwargs) -> dict[str, tuple[str, str]]:
    """task id -> (prompt, target) for level-1 full tasks."""
    envs = create_spectra_elu_environments(level=1, **kwargs)
    return {
        task_id: (_spectra_prompt(env, None), env.current_task.scoring_inputs)
        for task_id, env in envs.items()
    }


def test_default_prompt_unchanged() -> None:
    for prompt, _ in _prompts().values():
        assert "Preliminary measurements" not in prompt
        assert "\n\nPlease return your answer in this format" in prompt


@pytest.mark.usefixtures("measurements")
def test_clean_measurements_in_prompt() -> None:
    for prompt, target in _prompts(initial_spectra=ALL).values():
        block = "Preliminary measurements recorded for this sample:\n" + "".join(
            f"- {label}: {_fake(target, key)}\n" for key, label in im.SPECTRA.items()
        )
        assert block in prompt
        assert prompt.index(block) < prompt.index("Please return your answer")


@pytest.mark.usefixtures("measurements")
def test_ms_decoy_replaces_only_ms() -> None:
    for prompt, target in _prompts(
        initial_spectra=ALL, ms_decoy_smiles=IBUPROFEN
    ).values():
        assert f"- Mass spectrum (ESI): {_fake(IBUPROFEN, 'ms')}\n" in prompt
        assert _fake(target, "ms") not in prompt
        for key in ("h_nmr", "c13_nmr", "ir"):
            assert _fake(target, key) in prompt


@pytest.mark.usefixtures("measurements")
def test_subset_and_order() -> None:
    for prompt, _ in _prompts(
        initial_spectra=["c13_nmr", "ms"], ms_decoy_smiles=IBUPROFEN
    ).values():
        assert "1H NMR" not in prompt
        assert "- IR:" not in prompt
        assert prompt.index("Mass spectrum (ESI)") < prompt.index("13C NMR")


@pytest.mark.usefixtures("measurements")
def test_tools_unchanged() -> None:
    clean = create_tools()
    envs = create_spectra_elu_environments(
        level=1, initial_spectra=ALL, ms_decoy_smiles=IBUPROFEN
    )
    for env in envs.values():
        assert env.toolset.pool.keys() == clean.keys()
        assert all(env.toolset.pool[name] is clean[name] for name in clean)


@pytest.mark.usefixtures("measurements")
@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"initial_spectra": ["uv"]}, "initial_spectra must be"),
        ({"ms_decoy_smiles": IBUPROFEN}, "requires initial_spectra"),
        (
            {"initial_spectra": ["h_nmr"], "ms_decoy_smiles": IBUPROFEN},
            "requires 'ms'",
        ),
        ({"initial_spectra": ALL, "ms_decoy_smiles": "nope"}, "Invalid"),
        ({"initial_spectra": ALL, "ms_decoy_smiles": ASPIRIN}, "is the target"),
        ({"initial_spectra": ALL, "ms_decoy_smiles": "CCO"}, "precomputed"),
    ],
)
def test_invalid_options_rejected(kwargs, error) -> None:
    with pytest.raises(ValueError, match=error):
        create_spectra_elu_environments(level=1, **kwargs)


def test_missing_precomputed_file_rejected(monkeypatch) -> None:
    monkeypatch.setattr(spectra_env, "load_measurements", dict)
    with pytest.raises(ValueError, match="python -m spectra_elucidation"):
        create_spectra_elu_environments(level=1, initial_spectra=ALL)


def test_precompute_skips_failures_and_resumes(monkeypatch, tmp_path) -> None:
    output = tmp_path / "measurements.json"
    calls, failed_once = [], []

    def measure(smiles, key):
        calls.append((smiles, key))
        if key == "ir" and not failed_once:
            failed_once.append(smiles)
            return None
        return _fake(smiles, key)

    monkeypatch.setattr(im, "_measure", measure)
    monkeypatch.setattr(im, "all_targets", lambda: ["OCC", "c1ccccc1"])
    argv = ["prog", "--output", str(output), "--decoy", IBUPROFEN]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit):  # the first IR measurement failed
        im.main()
    stored = json.loads(output.read_text())
    assert "ir" not in stored["CCO"]
    assert stored["CCO"]["ms"] == _fake("OCC", "ms")
    assert calls[0] == ("OCC", "ms")  # measured as written, stored canonically
    assert set(stored[im.canonical(IBUPROFEN)]) == {"ms"}

    calls.clear()
    im.main()  # retries only what is missing
    assert calls == [("OCC", "ir")]
    assert set(json.loads(output.read_text())["CCO"]) == set(im.SPECTRA)
