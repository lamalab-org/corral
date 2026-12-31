import ast
import json

from loguru import logger
from rdkit import Chem
from retrosynthesis.price_db import canonicalize_smiles
from retrosynthesis.retrosynthesis_utils import (
    apply_template_retro,
    check_price,
    check_templates_equal,
    search_by_template,
    validate_molecule,
    validate_route_reactions,
)


def count_reactions(node):
    """
    Recursively count the total number of reactions in the tree.
    Each reaction node counts as 1, and we recursively check all children.
    """
    if isinstance(node, str):
        node = json.loads(node.replace("'", '"'))
    count = 0

    if node["type"] == "reaction":
        # Count this reaction
        count = 1
        # Recursively count reactions in all children
        if "children" in node:
            for child in node["children"]:
                count += count_reactions(child)
    elif node["type"] == "mol":
        # For molecule nodes, recursively check all children
        if node.get("children"):
            for child in node["children"]:
                count += count_reactions(child)

    return count


def collect_leaf_molecules(node):
    """
    Recursively collect all leaf molecules (molecules without children).
    These are the starting materials that need to be buyable.
    """
    if isinstance(node, str):
        node = json.loads(node.replace("'", '"'))
    if node["type"] == "mol":
        if "children" not in node or not node["children"]:
            # This is a leaf molecule (starting material)
            return [node["smiles"]]
        else:
            # This molecule has children, so collect from children
            leaf_molecules = []
            for child in node["children"]:
                leaf_molecules.extend(collect_leaf_molecules(child))
            return leaf_molecules
    elif node["type"] == "reaction":
        # For reaction nodes, collect from all children
        leaf_molecules = []
        for child in node["children"]:
            leaf_molecules.extend(collect_leaf_molecules(child))
        return leaf_molecules
    else:
        return []


def validate_reactions_with_products(node, expected_product=None):
    """Validate the complete route using the same checks as ``verify_route``."""
    if expected_product is not None:
        node = {"type": "mol", "smiles": expected_product, "children": [node]}
    valid, error = validate_route_reactions(node)
    if not valid:
        logger.info("Invalid route: {}", error)
    return valid


def _parse_route(prediction: str | dict) -> dict:
    if isinstance(prediction, str):
        answer = prediction.strip().removeprefix("```json").removeprefix("```")
        return json.loads(answer.removesuffix("```").strip())
    return prediction


def _scored_route(
    prediction: str | dict, product_smiles: str, min_steps: int, max_steps: int
) -> dict | None:
    expected = canonicalize_smiles(product_smiles)
    if expected is None:
        raise ValueError("Invalid product_smiles in route scoring target")
    try:
        prediction = _parse_route(prediction)
        if (
            not isinstance(prediction, dict)
            or canonicalize_smiles(prediction.get("smiles")) != expected
        ):
            return None
        if not min_steps <= count_reactions(prediction) <= max_steps:
            return None
        if validate_reactions_with_products(prediction):
            return prediction
    except (ValueError, KeyError, TypeError, RecursionError):
        pass
    return None


def score_final(prediction: str | dict, target: dict) -> float:
    """Score a route to the requested product against the step limit and leaf budget."""
    try:
        product = target["product_smiles"]
        max_steps = int(target["max_steps"])
        budget = float(target["prize"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid route scoring target: {exc}") from exc

    route = _scored_route(prediction, product, 1, max_steps)
    if route is None:
        return 0.0
    leaves = collect_leaf_molecules(route)
    prices = check_price(leaves, limit=1)
    if not all(prices.get(smiles) for smiles in leaves):
        return 0.0
    return float(sum(float(prices[smiles][0]["Price"]) for smiles in leaves) <= budget)


def _route_key(molecule: dict) -> tuple:
    """Compare molecular trees independently of template IDs, atom maps and sibling order."""
    smiles = canonicalize_smiles(molecule["smiles"])
    if smiles is None:
        raise ValueError("Invalid molecule in route")
    if not molecule.get("children"):
        return smiles, ()
    reaction = molecule["children"][0]
    precursors = tuple(sorted(_route_key(child) for child in reaction["children"]))
    return smiles, precursors


def score_final_without_price(prediction: str | dict, target: dict) -> float:
    """Require the reference molecular tree and a valid catalog template at every step."""
    if not isinstance(target, dict) or target.get("type") != "mol" or not target.get("children"):
        raise ValueError("Level 2 requires a reference route. Regenerate the task definitions.")
    expected = _route_key(target)
    try:
        route = _parse_route(prediction)
        valid, _ = validate_molecule(route)
        if not valid or _route_key(route) != expected:
            return 0.0
    except (ValueError, KeyError, TypeError, RecursionError):
        return 0.0
    return float(validate_reactions_with_products(route))


def check_reactants(prediction: str | dict, target: dict) -> float:
    """Score the prescribed level-2 route."""
    return score_final_without_price(prediction, target)


def check_template(prediction: str, target: str) -> float:
    """
    Scoring function to check if the predicted template matches the target template.
    It works by comparing the predicted template ID and the mapped reaction
    with the ground truth template's mapped reaction.

    Args:
        prediction: A JSON string containing 'template_id' and 'mapped_rxn'.
        target: The target template ID as a string.

    Returns:
        1.0 if the templates match, 0.0 otherwise.
    """
    target = int(target)
    prediction = prediction.replace("```json", "").replace("```", "").strip()
    prediction = prediction.replace("'", '"')
    try:
        prediction = json.loads(prediction)
    except Exception as e:
        logger.warning(f"Exception during JSON loading: {e}")
        return 0.0
    try:
        pred_template = prediction.get("template_id")
        if pred_template is None or pred_template != target:
            return 0.0

        ground_rxn = search_by_template(target)
        ground_rxn_mapped = ground_rxn["mapped_rxn"]
        pred_rxn = prediction.get("mapped_rxn")
        return check_templates_equal(pred_rxn, ground_rxn_mapped)

    except Exception as e:
        logger.warning(f"Exception during template checking: {e}")
        return 0.0


def check_apply_template(prediction: dict, target: str) -> float:
    """
    Scoring function to check if applying the given template to the input molecule
    produces the expected output molecule.

    Args:
        prediction (dict): A dictionary containing 'input_molecule' and 'template_id'.
        target (str): The initial molecule of the retrosynthesis.

    Returns:
        float: 1.0 if the application is correct, 0.0 otherwise.
    """
    prediction_rxn = prediction.get("mapped_rxn")
    real_rxn = search_by_template(prediction.get("template_id")).get("mapped_rxn")
    if prediction_rxn != real_rxn:
        return 0.0

    try:
        precursors = apply_template_retro(target, prediction.get("template_id"))
        if precursors:
            return 1.0
    except Exception:
        return 0.0
    return 0.0


def check_list_molecules(prediction: list, target: list) -> float:
    """
    Scoring function to check if the predicted molecules match the target molecules.
    It works by comparing the canonical SMILES of the predicted molecules with those of the target molecules.
    The comparison ignores atom mapping numbers and stereochemistry.
    For the comparison, both predicted and target molecules are converted to RDKit mol objects.

    Args:
        prediction: A list containing the predicted molecules SMILES.
        target: A list of target molecule SMILES strings.

    Returns:
        1.0 is all predicted molecules match the target molecules, 0.0 otherwise.
    """
    target = target[0]
    try:
        # Convert prediction to list if it's a string representation
        if isinstance(prediction, str):
            try:
                # Try ast.literal_eval first (safest for Python literals)
                prediction = ast.literal_eval(prediction)
            except (ValueError, SyntaxError):
                # If that fails, try json.loads (works for JSON-formatted strings)
                try:
                    prediction = json.loads(prediction)
                except json.JSONDecodeError:
                    # If both fail, return 0.0
                    logger.warning(
                        f"Could not convert prediction string to list: {prediction}"
                    )
                    return 0.0

        # Convert all molecules to RDKit mol objects (canonical SMILES for comparison)
        # Use canonical SMILES as the key for comparison
        for poss in prediction:
            leaf_mols = {}
            for smiles in poss:
                pred_mol = Chem.MolFromSmiles(smiles)
                if pred_mol is None:
                    return 0.0
                # Remove atom mapping numbers
                for atom in pred_mol.GetAtoms():
                    atom.SetAtomMapNum(0)
                # Remove stereochemistry for comparison
                Chem.RemoveStereochemistry(pred_mol)
                canonical_smiles = Chem.MolToSmiles(pred_mol)
                leaf_mols[canonical_smiles] = pred_mol

            target_mols = {}
            for target_smiles in target:
                target_mol = Chem.MolFromSmiles(target_smiles)
                if target_mol is None:
                    return 0.0
                # Remove atom mapping numbers
                for atom in target_mol.GetAtoms():
                    atom.SetAtomMapNum(0)
                # Remove stereochemistry for comparison
                Chem.RemoveStereochemistry(target_mol)
                canonical_smiles = Chem.MolToSmiles(target_mol)
                target_mols[canonical_smiles] = target_mol

            if all(target_canonical in leaf_mols for target_canonical in target_mols):
                return 1.0

        return 0.0
    except Exception as e:
        logger.warning(f"Exception during molecule checking: {e}")
        return 0.0
