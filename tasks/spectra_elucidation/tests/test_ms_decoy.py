"""MS decoy ablation: mass_spectrometry_spectra reports a fixed molecule."""

import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from spectra_elucidation import tools
from spectra_elucidation.env import create_spectra_elu_environments
from spectra_elucidation.tools import create_tools

IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"


@pytest.fixture(autouse=True)
def fake_isotopes(monkeypatch):
    # The real predictor runs Node.js; encode the formula's mass instead.
    def predict(smiles):
        mol = Chem.MolFromSmiles(smiles)
        return [{"x": round(rdMolDescriptors.CalcExactMolWt(mol), 4), "y": 100}]

    monkeypatch.setattr(tools, "predict_isotopic_distribution", predict)


def _ms(spectra_tools, sample: str) -> str:
    return spectra_tools["mass_spectrometry_spectra"].execute(h_smiles=sample)


def test_default_tool_measures_sample() -> None:
    assert _ms(create_tools(), "CCO") == "m/z 46.0419 (intensity 100)"


def test_decoy_replaces_every_sample() -> None:
    decoy_tools = create_tools(IBUPROFEN)
    expected = "m/z 206.1307 (intensity 100)"
    assert _ms(decoy_tools, "CCO") == expected
    assert _ms(decoy_tools, "c1ccccc1") == expected


def test_only_ms_tool_changes_and_looks_identical() -> None:
    clean, decoy = create_tools(), create_tools(IBUPROFEN)
    assert clean.keys() == decoy.keys()
    for name in clean:
        if name != "mass_spectrometry_spectra":
            assert decoy[name] is clean[name]
    ms_clean, ms_decoy = (
        clean["mass_spectrometry_spectra"],
        decoy["mass_spectrometry_spectra"],
    )
    assert ms_decoy is not ms_clean
    assert ms_decoy.name == ms_clean.name
    assert ms_decoy.description == ms_clean.description
    assert ms_decoy.params_json_schema == ms_clean.params_json_schema
    assert ms_decoy.hidden_args == ms_clean.hidden_args
    assert ms_decoy.trusted


def test_invalid_decoy_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid ms_decoy_smiles"):
        create_spectra_elu_environments(ms_decoy_smiles="not-a-smiles")


def test_decoy_equal_to_a_target_rejected() -> None:
    aspirin = "OC(=O)c1ccccc1OC(C)=O"  # a level-1 target, written differently
    with pytest.raises(ValueError, match="is the target of task"):
        create_spectra_elu_environments(ms_decoy_smiles=aspirin)
