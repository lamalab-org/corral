"""Tests for retrosynthesis_utils.py functions."""

import hashlib
import importlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from retrosynthesis.retrosynthesis_utils import (
    _is_buyable,
    check_price,
    detect_functional_groups_in_molecule,
    get_functional_groups,
    return_matching,
    species_match,
    valid_smiles,
    validate_molecule,
    validate_reaction,
)


@pytest.mark.parametrize(
    ("primary_present", "already_imported"), [(True, False), (True, True), (False, True)]
)
def test_custom_import_preserves_a_different_template_with_the_same_hash(
    monkeypatch, primary_present, already_imported
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "database_config"))
    importer = importlib.import_module("add_custom_reactions")
    result = importer.process_single_reaction(importer.CUSTOM_REACTIONS[-3])
    smarts = result["templates"]["retro_smarts"]
    # Template 70274 requires an N-methyl substituent; the new morpholine
    # template has no methyl constraint, despite an identical fingerprint hash.
    methyl_smarts = smarts.replace("[C:3]", "[C;D1;H3:3]")
    assert methyl_smarts != smarts
    conn = MagicMock()
    cursor = conn.cursor.return_value
    fingerprint = result["templates"]["template_hash"]
    exact_hash = hashlib.sha256(smarts.encode()).hexdigest()
    cursor.fetchall.return_value = []
    if primary_present:
        cursor.fetchall.return_value.append((fingerprint, methyl_smarts, 70274))
    if already_imported:
        cursor.fetchall.return_value.append((exact_hash, smarts, 1914400))
    metadata_count = sum(len(values) for values in result["bonds"].values()) + sum(
        len(values) for values in result["fgs"].values()
    )
    cursor.fetchone.side_effect = [
        *([] if already_imported else [(1914400,)]),
        *([(1,)] * metadata_count),
    ]

    added = importer.insert_reaction_to_database(conn, result)

    assert added["reaction_id"] == 1914400
    assert added["template_hash"] == exact_hash
    assert result["templates"]["template_hash"] == fingerprint
    updates = [
        call
        for call in cursor.execute.call_args_list
        if call.args[0].lstrip().startswith("UPDATE reactions")
    ]
    assert len(updates) == int(already_imported)
    assert all(call.args[1][-1] == 1914400 for call in updates)
    conn.commit.assert_called_once()
    conn.rollback.assert_not_called()


class TestValidSmiles:
    """Tests for valid_smiles function."""

    def test_valid_simple_smiles(self):
        """Test validation of simple valid SMILES."""
        assert valid_smiles("CCO") is True
        assert valid_smiles("c1ccccc1") is True
        assert valid_smiles("CC(=O)O") is True

    def test_invalid_smiles(self):
        """Test validation of invalid SMILES."""
        assert valid_smiles("invalid_smiles") is False
        assert valid_smiles("C1CCC") is False
        assert valid_smiles("XYZ") is False

    def test_empty_smiles(self):
        """Test validation of empty SMILES."""
        # RDKit actually considers empty string as valid (creates an empty molecule)
        assert valid_smiles("") is True

    def test_complex_valid_smiles(self):
        """Test validation of complex valid SMILES."""
        assert valid_smiles("CC(=O)Oc1ccccc1C(=O)O") is True  # Aspirin
        assert valid_smiles("CN1C=NC2=C1C(=O)N(C(=O)N2C)C") is True  # Caffeine


class TestSpeciesMatch:
    """Tests for species_match and _species_match_single functions."""

    def test_exact_match(self):
        """Test exact match of species."""
        ground_truth = ["CCO", "CC"]
        predicted = ["CCO", "CC"]
        assert species_match(ground_truth, predicted) is True

    def test_order_independent_match(self):
        """Test that order doesn't matter."""
        ground_truth = ["CCO", "CC"]
        predicted = ["CC", "CCO"]
        assert species_match(ground_truth, predicted) is True

    def test_stereochemistry_ignored(self):
        """Test that stereochemistry is ignored in matching."""
        ground_truth = ["C[C@H](O)C"]
        predicted = ["C[C@@H](O)C"]
        assert species_match(ground_truth, predicted) is True

    def test_different_length_lists(self):
        """Test mismatch when lists have different lengths."""
        ground_truth = ["CCO", "CC"]
        predicted = ["CCO"]
        assert species_match(ground_truth, predicted) is False

    def test_different_molecules(self):
        """Test mismatch when molecules are different."""
        ground_truth = ["CCO", "CC"]
        predicted = ["CCO", "CCC"]
        assert species_match(ground_truth, predicted) is False

    def test_tuple_of_tuples_predicted(self):
        """Test with predicted as tuple of tuples (multiple outcomes)."""
        ground_truth = ["CCO", "CC"]
        predicted = (("CC", "CCO"), ("CCC", "C"))
        assert species_match(ground_truth, predicted) is True

    def test_tuple_of_tuples_no_match(self):
        """Test with predicted as tuple of tuples with no match."""
        ground_truth = ["CCO", "CC"]
        predicted = (("CCC", "C"), ("CCCC", "C"))
        assert species_match(ground_truth, predicted) is False

    def test_invalid_smiles_in_ground_truth(self):
        """Test with invalid SMILES in ground truth."""
        ground_truth = ["CCO", "invalid"]
        predicted = ["CCO", "CC"]
        assert species_match(ground_truth, predicted) is False

    def test_invalid_smiles_in_predicted(self):
        """Test with invalid SMILES in predicted."""
        ground_truth = ["CCO", "CC"]
        predicted = ["CCO", "invalid"]
        assert species_match(ground_truth, predicted) is False


class TestIsBuyable:
    """Tests for availability backed by the local lookup."""

    @patch("retrosynthesis.retrosynthesis_utils.lookup_prices")
    def test_is_buyable_preserves_input_order(self, mock_lookup):
        mock_lookup.return_value = {
            "CCO": {
                "canonical_smiles": "CCO",
                "price_usd_per_g": 3.2,
                "sources": ["test"],
            },
            "CCCCCCCCCC": None,
        }

        assert _is_buyable(["CCO", "CCCCCCCCCC"]) == [True, False]
        mock_lookup.assert_called_once_with(["CCO", "CCCCCCCCCC"])


class TestCheckPrice:
    """Tests for the compatibility shape returned by check_price."""

    @patch("retrosynthesis.retrosynthesis_utils.lookup_prices")
    def test_check_price_returns_one_gram_usd_entry(self, mock_lookup):
        mock_lookup.return_value = {
            "C1=CC=CC=C1": {
                "canonical_smiles": "c1ccccc1",
                "price_usd_per_g": 4.25,
                "sources": ["chemcost", "coprinet_mcule"],
            },
            "not-smiles": None,
        }

        result = check_price(["C1=CC=CC=C1", "not-smiles"], limit=5)

        assert result["C1=CC=CC=C1"] == [
            {
                "SMILES": "c1ccccc1",
                "Supplier": "chemcost, coprinet_mcule",
                "Purity": None,
                "Amount": 1.0,
                "Measure": "g",
                "Price": 4.25,
            }
        ]
        assert result["not-smiles"] == []

    @patch("retrosynthesis.retrosynthesis_utils.lookup_prices")
    def test_check_price_zero_limit_still_returns_frozen_offer(self, mock_lookup):
        mock_lookup.return_value = {
            "CCO": {
                "canonical_smiles": "CCO",
                "price_usd_per_g": 3.2,
                "sources": ["test"],
            }
        }

        assert len(check_price(["CCO"], limit=0)["CCO"]) == 1


class TestDetectFunctionalGroups:
    """Tests for detect_functional_groups_in_molecule function."""

    @pytest.mark.parametrize(
        ("smiles", "expected"),
        [
            ("O=C1C=CCC1", {"five-membered ring"}),  # Ring in reaction 6
            ("O=C1CCCC1", {"five-membered ring"}),
            ("C1=CCC1", {"four-membered ring"}),
            ("c1ccoc1", {"five-membered ring", "furan"}),
            ("c1ccc2occc2c1", {"five-membered ring"}),
            ("C=CCCC", set()),
        ],
    )
    def test_ring_labels_in_runtime_and_database_builder(self, smiles, expected, monkeypatch):
        monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "database_config"))
        builder = importlib.import_module("phase_b_chemistry_utils")
        ring_labels = {"four-membered ring", "five-membered ring", "furan"}
        runtime_labels = set(detect_functional_groups_in_molecule(smiles))
        builder_labels = set(builder.detect_functional_groups_in_molecule(smiles))
        assert runtime_labels & ring_labels == expected
        assert builder_labels & ring_labels == expected

    @pytest.mark.parametrize(
        ("label", "examples", "counterexamples"),
        [
            ("aldehyde", ["CC=O", "O=C", "O=Cc1ccccc1"], ["CC(C)=O", "OC=O", "COC=O"]),
            ("thiol", ["CCS", "Sc1ccccc1"], ["CSC", "CSSC", "CC(=O)S"]),
            (
                "amide",
                ["CC(N)=O", "CC(=O)NC", "CC(=O)N(C)C", "NC=O", "O=C1CCN1"],
                ["CCN", "NC(=O)N", "COC(=O)N", "O=C1CCC(=O)N1"],
            ),
        ],
    )
    def test_functional_groups_with_implicit_hydrogens(self, label, examples, counterexamples):
        for smiles in examples:
            assert label in detect_functional_groups_in_molecule(smiles), smiles
        for smiles in counterexamples:
            assert label not in detect_functional_groups_in_molecule(smiles), smiles

    def test_side_chain_amide_loss_with_a_retained_lactam(self, monkeypatch):
        monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "database_config"))
        builder = importlib.import_module("phase_b_chemistry_utils")
        changes = builder.get_functional_groups("CC(=O)NC1CN(C)C1=O>>NC1CN(C)C1=O")
        assert changes == {"formed": ["primary amine"], "broken": ["amide"]}

    def test_invalid_smiles(self):
        """Test with invalid SMILES."""
        result = detect_functional_groups_in_molecule("invalid_smiles")
        assert result == []

    def test_complex_molecule(self):
        """Test with complex molecule (aspirin)."""
        result = detect_functional_groups_in_molecule("CC(=O)Oc1ccccc1C(=O)O")
        assert isinstance(result, list)
        # Aspirin has multiple functional groups
        assert len(result) > 0


class TestGetFunctionalGroups:
    """Tests for get_functional_groups function."""

    def test_get_functional_groups_invalid(self):
        """Test with invalid SMILES."""
        # Invalid SMILES returns empty list instead of raising exception
        result = get_functional_groups("invalid_smiles")
        assert result == []


class TestReturnMatching:
    """Tests for return_matching function."""

    @patch("retrosynthesis.retrosynthesis_utils.apply_template_retro")
    def test_return_matching_with_matches(self, mock_apply_template):
        """Test when template produces matches."""
        # Mock apply_template_retro to return some reactants
        mock_apply_template.return_value = (("CCO", "CC"),)

        result = return_matching("CCCO", "1")
        assert result is True

    @patch("retrosynthesis.retrosynthesis_utils.apply_template_retro")
    def test_return_matching_no_matches(self, mock_apply_template):
        """Test when template produces no matches."""
        # Mock apply_template_retro to return empty tuple
        mock_apply_template.return_value = ()

        result = return_matching("CCCO", "1")
        assert result is False


class TestValidateMolecule:
    """Tests for validate_molecule function."""

    def test_valid_simple_molecule(self):
        """Test validation of a simple valid molecule."""
        mol = {"type": "mol", "smiles": "CCO"}
        is_valid, error = validate_molecule(mol)
        assert is_valid is True
        assert error == ""

    def test_valid_molecule_with_children(self):
        """Test validation of molecule with reaction children."""
        mol = {
            "type": "mol",
            "smiles": "CCO",
            "children": [
                {
                    "type": "reaction",
                    "template_id": 1,
                    "children": [
                        {"type": "mol", "smiles": "CC"},
                        {"type": "mol", "smiles": "CO"},
                    ],
                }
            ],
        }
        is_valid, error = validate_molecule(mol)
        assert is_valid is True

    def test_invalid_type(self):
        """Test validation with wrong type."""
        mol = {"type": "reaction", "smiles": "CCO"}
        is_valid, error = validate_molecule(mol)
        assert is_valid is False
        assert "type 'reaction'" in error

    def test_missing_smiles(self):
        """Test validation with missing SMILES."""
        mol = {"type": "mol"}
        is_valid, error = validate_molecule(mol)
        assert is_valid is False
        assert "missing required 'smiles' field" in error

    def test_empty_smiles(self):
        """Test validation with empty SMILES."""
        mol = {"type": "mol", "smiles": "  "}
        is_valid, error = validate_molecule(mol)
        assert is_valid is False
        assert "empty SMILES" in error

    def test_non_string_smiles(self):
        """Test validation with non-string SMILES."""
        mol = {"type": "mol", "smiles": 123}
        is_valid, error = validate_molecule(mol)
        assert is_valid is False
        assert "non-string 'smiles'" in error

    def test_invalid_children_type(self):
        """Test validation with non-list children."""
        mol = {"type": "mol", "smiles": "CCO", "children": "not a list"}
        is_valid, error = validate_molecule(mol)
        assert is_valid is False
        assert "non-list 'children'" in error

    def test_wrong_number_of_children(self):
        """Test validation with wrong number of children."""
        mol = {
            "type": "mol",
            "smiles": "CCO",
            "children": [
                {"type": "reaction", "template_id": 1, "children": []},
                {"type": "reaction", "template_id": 2, "children": []},
            ],
        }
        is_valid, error = validate_molecule(mol)
        assert is_valid is False
        assert "2 children, expected exactly 1" in error

    def test_not_dict(self):
        """Test validation with non-dict input."""
        is_valid, error = validate_molecule("not a dict")
        assert is_valid is False
        assert "not a dictionary" in error


class TestValidateReaction:
    """Tests for validate_reaction function."""

    def test_valid_reaction(self):
        """Test validation of a valid reaction."""
        reaction = {
            "type": "reaction",
            "template_id": 1,
            "children": [
                {"type": "mol", "smiles": "CC"},
                {"type": "mol", "smiles": "CO"},
            ],
        }
        is_valid, error = validate_reaction(reaction)
        assert is_valid is True
        assert error == ""

    def test_invalid_type(self):
        """Test validation with wrong type."""
        reaction = {"type": "mol", "template_id": 1, "children": []}
        is_valid, error = validate_reaction(reaction)
        assert is_valid is False
        assert "type 'mol'" in error

    def test_missing_template_id(self):
        """Test validation with missing template_id."""
        reaction = {"type": "reaction", "children": []}
        is_valid, error = validate_reaction(reaction)
        assert is_valid is False
        assert "missing required 'template_id'" in error

    def test_non_integer_template_id(self):
        """Test validation with non-integer template_id."""
        reaction = {"type": "reaction", "template_id": "not an int", "children": []}
        is_valid, error = validate_reaction(reaction)
        assert is_valid is False
        assert "non-integer 'template_id'" in error

    def test_missing_children(self):
        """Test validation with missing children."""
        reaction = {"type": "reaction", "template_id": 1}
        is_valid, error = validate_reaction(reaction)
        assert is_valid is False
        assert "missing required 'children'" in error

    def test_non_list_children(self):
        """Test validation with non-list children."""
        reaction = {"type": "reaction", "template_id": 1, "children": "not a list"}
        is_valid, error = validate_reaction(reaction)
        assert is_valid is False
        assert "non-list 'children'" in error

    def test_invalid_child_molecule(self):
        """Test validation with invalid child molecule."""
        reaction = {
            "type": "reaction",
            "template_id": 1,
            "children": [
                {"type": "mol", "smiles": "CC"},
                {"type": "mol"},  # Missing smiles
            ],
        }
        is_valid, error = validate_reaction(reaction)
        assert is_valid is False
        assert "missing required 'smiles' field" in error

    def test_not_dict(self):
        """Test validation with non-dict input."""
        is_valid, error = validate_reaction("not a dict")
        assert is_valid is False
        assert "not a dictionary" in error

    def test_nested_reaction_structure(self):
        """Test validation with nested structure."""
        reaction = {
            "type": "reaction",
            "template_id": 1,
            "children": [
                {
                    "type": "mol",
                    "smiles": "CCO",
                    "children": [
                        {
                            "type": "reaction",
                            "template_id": 2,
                            "children": [
                                {"type": "mol", "smiles": "CC"},
                                {"type": "mol", "smiles": "CO"},
                            ],
                        }
                    ],
                }
            ],
        }
        is_valid, error = validate_reaction(reaction)
        assert is_valid is True
