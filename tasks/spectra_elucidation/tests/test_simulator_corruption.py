"""simulate_spectra corruption (ablation), without contacting prediction services."""

import ast
import re

import pytest
from spectra_elucidation import corruption
from spectra_elucidation.corruption import canonical_smiles
from spectra_elucidation.env import create_spectra_elu_environments
from spectra_elucidation.spectra_utils import SpectraAPI
from spectra_elucidation.tools import create_tools

MODE = "simulator"
# Ethyl acetate: 4 carbons, 3 proton environments.
C13 = {"data": {"signals": [{"delta": d} for d in (171.0, 60.4, 21.0, 14.2)]}}
H1 = {
    "data": {
        "ranges": [
            {
                "integration": 2,
                "signals": [
                    {"delta": 4.12, "multiplicity": "q", "js": [{"coupling": 7.1}]}
                ],
            },
            {"integration": 3, "signals": [{"delta": 2.05, "multiplicity": "s"}]},
            {
                "integration": 3,
                "signals": [
                    {"delta": 1.26, "multiplicity": "t", "js": [{"coupling": 7.1}]}
                ],
            },
        ]
    }
}


def _ir(smiles: str) -> dict:
    # Fake IR whose single band encodes which molecule was predicted.
    return {"modes": [{"wavenumber": 1500 + len(smiles), "imaginary": False}]}


@pytest.fixture
def ir_requests(monkeypatch):
    requested = []

    async def fake_prediction(
        _session, smiles, prediction_type, spectrum_type="carbon", **_
    ):
        if prediction_type == "ir":
            requested.append(smiles)
            return _ir(smiles)
        return C13 if spectrum_type == "carbon" else H1

    monkeypatch.setattr(SpectraAPI, "get_prediction_async", fake_prediction)
    return requested


def _simulate(smiles: str, spectra_corruption: str | None = MODE) -> dict:
    result = create_tools(spectra_corruption)["simulate_spectra"].execute(smiles=smiles)
    return ast.literal_eval(result)


def _h_signals(text: str) -> list[tuple[float, list[float], str]]:
    """Parse '4.12 (q, J = 7.1 Hz, 2H)' into (shift, J values, integral)."""
    signals = []
    for delta, inner in re.findall(r"(\d+\.\d+) \(([^)]*)\)", text):
        js = re.search(r"J = ([\d., ]+) Hz", inner)
        couplings = [float(j) for j in js.group(1).split(", ")] if js else []
        signals.append((float(delta), couplings, inner.split(", ")[-1]))
    return signals


def test_default_tool_unchanged(ir_requests) -> None:
    assert _simulate("CCOC(C)=O", None) == {
        "c13_nmr": SpectraAPI.format_c13_nmr(C13),
        "h_nmr": SpectraAPI.format_h_nmr(H1),
        "ir": SpectraAPI.format_ir(_ir("CCOC(C)=O")),
    }
    assert ir_requests == ["CCOC(C)=O"]


def test_agent_sees_identical_tool() -> None:
    clean = create_tools()["simulate_spectra"]
    corrupted = create_tools(MODE)["simulate_spectra"]
    assert corrupted is not clean
    assert corrupted.name == clean.name
    assert corrupted.description == clean.description
    assert corrupted.params_json_schema == clean.params_json_schema
    assert corrupted.trusted


@pytest.mark.usefixtures("ir_requests")
def test_same_molecule_same_corruption() -> None:
    first = _simulate("CCOC(C)=O")
    assert first == _simulate("CCOC(C)=O")
    assert first == _simulate("O=C(C)OCC")  # same molecule, different SMILES
    assert first != _simulate("CCCOC(C)=O")


@pytest.mark.parametrize(
    "smiles", ["CCOC(C)=O", "CCO", "c1ccccc1", "CC(=O)Nc1ccc(O)cc1"]
)
def test_corruption_rules(ir_requests, smiles: str) -> None:
    clean, corrupted = _simulate(smiles, None), _simulate(smiles)

    # 13C: peak count off by at least two; added peaks avoid solvent shifts.
    clean_c = [float(x) for x in clean["c13_nmr"].split(": ")[1].split(", ")]
    bad_c = [float(x) for x in corrupted["c13_nmr"].split(": ")[1].split(", ")]
    assert abs(len(bad_c) - len(clean_c)) >= corruption.C13_MIN_COUNT_ERROR
    for shift in set(bad_c) - set(clean_c):
        assert all(abs(shift - s) >= 2 for s in corruption.C13_SOLVENT_SHIFTS)

    # 1H: shifts move 0.05-0.1 ppm, J scaled 0.7-1.3, integrals unchanged.
    for (d0, j0, n0), (d1, j1, n1) in zip(
        _h_signals(clean["h_nmr"]), _h_signals(corrupted["h_nmr"]), strict=True
    ):
        assert 0.04 <= abs(d1 - d0) <= 0.11  # 2-decimal rounding
        assert n1 == n0
        for a, b in zip(j0, j1, strict=True):
            assert 0.7 * a - 0.05 <= b <= 1.3 * a + 0.05

    # IR: predicted for a different molecule.
    decoy = ir_requests[-1]
    assert canonical_smiles(decoy) != canonical_smiles(smiles)
    assert decoy in corruption.IR_DECOYS


def test_decoy_never_the_query() -> None:
    for smiles in corruption.IR_DECOYS:
        canonical = canonical_smiles(smiles)
        assert canonical_smiles(corruption.ir_decoy(canonical, MODE)) != canonical


def test_invalid_smiles_not_corrupted(ir_requests) -> None:
    _simulate("not-a-smiles")
    assert ir_requests == ["not-a-smiles"]


def test_unknown_mode_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown spectra_corruption"):
        create_spectra_elu_environments(spectra_corruption="nope")
