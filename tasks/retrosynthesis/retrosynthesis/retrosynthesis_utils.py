from typing import Any

import psycopg2
from loguru import logger
from psycopg2.extras import RealDictCursor
from rdkit import Chem
from retrosynthesis.config import get_db_config
from retrosynthesis.constants import FG_PATTERNS
from retrosynthesis.price_db import lookup_prices
from rxnutils.chem.reaction import ChemicalReaction
from rxnutils.chem.template import ReactionTemplate


def get_production_connection():
    """Connect to Phase B production database"""
    conn = psycopg2.connect(**get_db_config())
    conn.set_client_encoding("UTF8")
    return conn


def search_by_template(template_id: str) -> dict[str, Any] | None:
    """
    Retrieve complete reaction information by reaction ID.

    Args:
        reaction_id (str): The unique reaction identifier (primary key)

    Returns:
        dict[str, Any]: dict containing all reaction table fields, or None if not found

    Example:
        >>> reaction = search_by_template(42)
        >>> if reaction:
        ...     print(reaction['retro_smarts_template'])
        ...     print(reaction['product_smiles'])
    """
    conn = get_production_connection()
    cursor = conn.cursor(cursor_factory=RealDictCursor)

    try:
        cursor.execute(
            """
            SELECT
                reaction_id,
                template_hash,
                retro_smarts_template,
                canonical_smarts_template,
                mapped_rxn
            FROM reactions
            WHERE reaction_id = %s
        """,
            (template_id,),
        )

        result = cursor.fetchone()

        if result:
            logger.info(f"Found reaction with reaction_id: {template_id}")
            return dict(result)
        else:
            logger.warning(f"No reaction found with reaction_id: {template_id}")
            return None

    except Exception as e:
        logger.error(f"Error retrieving reaction by reaction_id '{template_id}': {e}")
        raise
    finally:
        cursor.close()
        conn.close()


def apply_template_retro(
    product_smiles: str,
    template_id: str | None = None,
    reaction_data: dict[str, Any] | None = None,
) -> tuple[tuple[str, ...], ...]:
    """
    Apply a catalog's retrosynthetic SMARTS to a product to obtain precursor sets.

    product_smiles: str
        The SMILES of the expected product molecule.
    template_id: str | None
        The identifier of the reaction template to use. Required if reaction_data is not provided.
    reaction_data: dict[str, Any] | None
        Optional dictionary containing reaction information. If provided, it will be used directly
        instead of querying the database. This avoids redundant database queries.
        Provide 'retro_smarts_template', or 'mapped_rxn' when SMARTS are unavailable.

    Returns:
        tuple[tuple[str, ...], ...]: A tuple of tuples, where each inner tuple contains SMILES strings
        representing one possible set of predicted reactants.
    """
    # Use provided reaction_data or fetch from database
    if reaction_data is None:
        if template_id is None:
            raise ValueError("Either template_id or reaction_data must be provided.")
        reaction_data = search_by_template(template_id)
        if reaction_data is None:
            raise ValueError(f"Template ID {template_id} not found in database.")

    template_identifier = (
        template_id if template_id else reaction_data.get("reaction_id", "unknown")
    )

    try:
        if retro_smarts := reaction_data.get("retro_smarts_template"):
            return ReactionTemplate(retro_smarts, direction="retro").apply(product_smiles)

        # Older callers may supply a representative reaction without stored SMARTS.
        rxn = ChemicalReaction(reaction_data["mapped_rxn"])
        rxn.generate_reaction_template()
        return rxn.retro_template.apply(product_smiles)
    except RuntimeError as e:
        # Handle stereochemistry violation errors by removing E/Z stereochemistry
        mapped_rxn = reaction_data.get("mapped_rxn")
        if mapped_rxn and "Stereo atoms should be specified before specifying CIS/TRANS" in str(e):
            logger.warning(
                f"Stereochemistry error for template {template_identifier}. "
                "Retrying with E/Z stereochemistry removed."
            )
            try:
                # Remove E/Z (cis/trans) stereochemistry markers (/ and \)
                # while preserving tetrahedral stereochemistry (@ and @@)
                sanitized_rxn = mapped_rxn.replace("/", "").replace("\\", "")
                rxn = ChemicalReaction(sanitized_rxn)
                rxn.generate_reaction_template()
                return rxn.retro_template.apply(product_smiles)
            except Exception as e2:
                raise Exception(
                    f"Error applying template {template_identifier} to {product_smiles} "
                    f"(even after removing E/Z stereochemistry): {e2}"
                ) from e2
        else:
            raise Exception(
                f"Error applying template {template_identifier} to {product_smiles}: {e}"
            ) from e
    except Exception as e:
        raise Exception(
            f"Error applying template {template_identifier} to {product_smiles}: {e}"
        ) from e


def _is_buyable(smiles: list[str], db_path: str | None = None) -> list[bool]:
    hits = lookup_prices(smiles) if db_path is None else lookup_prices(smiles, db_path)
    return [hits[item] is not None for item in smiles]


def check_price(
    smiles_list: list[str], limit: int = 5, db_path: str | None = None
) -> dict[str, list[dict[str, Any]]]:
    """
    Check the price of chemicals given a list of SMILES strings.

    Args:
        smiles_list (list[str]): List of SMILES strings to check prices for.
        limit (int): Maximum number of entries to return per SMILES.

    Returns:
        A dictionary mapping each input SMILES to zero or one frozen price entries.
    """
    hits = (
        lookup_prices(smiles_list)
        if db_path is None
        else lookup_prices(smiles_list, db_path)
    )
    results: dict[str, list[dict[str, Any]]] = {}

    for smiles in smiles_list:
        hit = hits[smiles]
        if hit is None:
            results[smiles] = []
            continue

        entries = [
            {
                "SMILES": hit["canonical_smiles"],
                "Supplier": ", ".join(hit["sources"]),
                "Purity": None,
                "Amount": 1.0,
                "Measure": "g",
                "Price": hit["price_usd_per_g"],
            }
        ]
        results[smiles] = entries[:limit] if limit > 0 else entries

    return results


def valid_smiles(smiles: str) -> bool:
    """Check if a SMILES string is valid."""
    return Chem.MolFromSmiles(smiles) is not None


def species_match(
    ground_truth: list[str], predicted: tuple[tuple[str, ...], ...] | list[str]
) -> bool:
    """
    Check if predicted species match ground truth, ignoring order and stereochemistry.

    Args:
        ground_truth: List of SMILES strings representing the expected molecules
        predicted: Either a tuple of tuples (multiple possible outcomes, each containing SMILES strings)
                  or a list of SMILES strings (single outcome)

    Returns:
        bool: True if any predicted outcome matches the ground truth
    """
    # Convert predicted to list of outcomes
    if isinstance(predicted, tuple):
        # predicted is tuple of tuples: ((smiles1, smiles2, ...), (alt_smiles1, alt_smiles2, ...), ...)
        outcomes = [list(outcome) for outcome in predicted]
    else:
        # predicted is a list: [smiles1, smiles2, ...]
        outcomes = [predicted]

    # Try to match against any outcome
    return any(_species_match_single(ground_truth, outcome) for outcome in outcomes)


def _species_match_single(ground_truth: list[str], predicted: list[str]) -> bool:
    """Check if two lists of species (SMILES) match, ignoring order and stereochemistry."""
    # First check if both lists have the same length
    if len(ground_truth) != len(predicted):
        return False

    # Validate all SMILES strings
    for smiles in ground_truth + predicted:
        if not valid_smiles(smiles):
            return False

    # Convert all SMILES to canonical form for comparison
    actual_canonical = []
    predicted_canonical = []

    for smiles in ground_truth:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        # Remove stereochemistry for comparison
        Chem.RemoveStereochemistry(mol)
        actual_canonical.append(Chem.MolToSmiles(mol))

    for smiles in predicted:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        # Remove stereochemistry for comparison
        Chem.RemoveStereochemistry(mol)
        predicted_canonical.append(Chem.MolToSmiles(mol))

    # Check if both lists contain the same canonical SMILES (ignoring order)
    return sorted(actual_canonical) == sorted(predicted_canonical)


def apply_template_forward(
    reactants: str, template_id: str
) -> tuple[tuple[str, ...], ...]:
    """
    Apply a reaction template in the forward direction to predict products.

    reactants: str
        The SMILES of the reactants, separated by dots if multiple.
    template_id: str
        The numeric catalog identifier, or a retrosynthetic SMARTS template
        in product>>precursors orientation.

    Returns:
        tuple[tuple[str, ...], ...]: A tuple of tuples, where each inner tuple contains SMILES strings
        representing one possible set of predicted products.
    """
    if '>>' in template_id:
        # verify_step has always documented a retrosynthetic SMARTS input.
        # Reverse that template for the forward check instead of treating the
        # SMARTS string as an integer database identifier.
        parts = template_id.split('>>')
        if len(parts) != 2 or not all(parts):
            raise ValueError('Expected a retrosynthetic SMARTS template: product>>precursors')
        products, precursors = parts
        return ReactionTemplate(f'{precursors}>>{products}').apply(reactants)
    reaction_data = search_by_template(template_id)
    if reaction_data is None:
        raise ValueError(f'Template ID {template_id} not found in database.')
    try:
        rxn = ChemicalReaction(reaction_data["mapped_rxn"])
        rxn.generate_reaction_template()
        return rxn.canonical_template.apply(reactants)
    except RuntimeError as e:
        # Handle stereochemistry violation errors by removing E/Z stereochemistry
        if "Stereo atoms should be specified before specifying CIS/TRANS" in str(e):
            logger.warning(
                f"Stereochemistry error for template {template_id}. "
                "Retrying with E/Z stereochemistry removed."
            )
            try:
                # Remove E/Z (cis/trans) stereochemistry markers (/ and \)
                # while preserving tetrahedral stereochemistry (@ and @@)
                sanitized_rxn = (
                    reaction_data["mapped_rxn"].replace("/", "").replace("\\", "")
                )
                rxn = ChemicalReaction(sanitized_rxn)
                rxn.generate_reaction_template()
                return rxn.canonical_template.apply(reactants)
            except Exception as e2:
                raise Exception(
                    f"Error applying template {template_id} to {reactants} "
                    f"(even after removing E/Z stereochemistry): {e2}"
                ) from e2
        else:
            raise Exception(
                f"Error applying template {template_id} to {reactants}: {e}"
            ) from e
    except Exception as e:
        raise Exception(
            f"Error applying template {template_id} to {reactants}: {e}"
        ) from e


def detect_functional_groups_in_molecule(smiles: str) -> list[str]:
    """
    Detect functional groups in a single molecule.

    Args:
        smiles (str): SMILES string

    Returns:
        list[str]: List of functional group names detected
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    detected = set()
    for name, patt in FG_PATTERNS.items():
        if mol.HasSubstructMatch(patt):
            detected.add(name)

    return sorted(detected)


def get_functional_groups(smiles: str) -> list[str]:
    """
    Detect functional groups formed and broken in reaction.

    Args:
        mapped_rxn (str): Atom-mapped reaction SMILES

    Returns:
       list[str]: List of functional groups detected
    """
    try:
        products_str = smiles

        # Detect FGs in all products
        product_fgs = set()
        for p_smiles in products_str.split("."):
            product_fgs.update(detect_functional_groups_in_molecule(p_smiles))

        return sorted(product_fgs)

    except Exception as e:
        logger.error(f"Error detecting functional groups in SMILES '{smiles}': {e}")
        raise Exception(
            f"Error detecting functional groups in SMILES '{smiles}': {e}"
        ) from e


def return_matching(smiles, template_id):
    """
    Check if a given reaction template matches the provided SMILES.

    Args:
        smiles: The SMILES string to check.
        template_id: The identifier of the reaction template.

    Returns:
        bool: True if the SMILES matches the template, False otherwise.
    """
    matches = apply_template_retro(smiles, template_id)
    return len(matches) > 0


def validate_molecule(mol: dict[str, Any], path: str = "root") -> tuple[bool, str]:
    """Validate a molecule node"""
    # Check required fields
    if not isinstance(mol, dict):
        return False, f"Node at {path} is not a dictionary"

    if mol.get("type") != "mol":
        actual_type = mol.get("type", "missing")
        return False, f"Molecule at {path} has type '{actual_type}', expected 'mol'"

    if "smiles" not in mol:
        return False, f"Molecule at {path} is missing required 'smiles' field"

    if not isinstance(mol["smiles"], str):
        return False, f"Molecule at {path} has non-string 'smiles' field"

    # SMILES should not be empty
    if not mol["smiles"].strip():
        return False, f"Molecule at {path} has empty SMILES string"
    if not valid_smiles(mol["smiles"]):
        return False, f"Molecule at {path} has invalid SMILES"

    # Check optional children
    if "children" in mol:
        if not isinstance(mol["children"], list):
            return False, f"Molecule at {path} has non-list 'children' field"
        if not mol["children"]:
            return True, ""
        # Children should contain exactly one reaction for synthesis routes
        if len(mol["children"]) != 1:
            return (
                False,
                f"Molecule at {path} has {len(mol['children'])} children, expected exactly 1 reaction",
            )
        is_valid, error = validate_reaction(mol["children"][0], f"{path}.children[0]")
        if not is_valid:
            return False, error

    return True, ""


def validate_reaction(
    reaction: dict[str, Any], path: str = "reaction"
) -> tuple[bool, str]:
    """Validate a reaction node"""
    if not isinstance(reaction, dict):
        return False, f"Reaction at {path} is not a dictionary"

    if reaction.get("type") != "reaction":
        actual_type = reaction.get("type", "missing")
        return (
            False,
            f"Reaction at {path} has type '{actual_type}', expected 'reaction'",
        )

    if "template_id" not in reaction:
        return False, f"Reaction at {path} is missing required 'template_id' field"

    if type(reaction["template_id"]) is not int:
        return False, f"Reaction at {path} has non-integer 'template_id' field"
    if reaction["template_id"] <= 0:
        return False, f"Reaction at {path} must have a positive catalog 'template_id'"
    # reactions.reaction_id is a PostgreSQL INTEGER. Reject impossible IDs
    # before lookup, while letting the catalog decide which in-range IDs exist.
    if reaction["template_id"] > 2**31 - 1:
        return (
            False,
            f"Reaction at {path} has 'template_id' outside the catalog integer range",
        )

    if "children" not in reaction:
        return False, f"Reaction at {path} is missing required 'children' field"

    if not isinstance(reaction["children"], list):
        return False, f"Reaction at {path} has non-list 'children' field"
    if not reaction["children"]:
        return False, f"Reaction at {path} has no reactants"

    # All children must be valid molecules
    for i, child in enumerate(reaction["children"]):
        is_valid, error = validate_molecule(child, f"{path}.children[{i}]")
        if not is_valid:
            return False, error

    return True, ""


def validate_route_reactions(route: dict[str, Any]) -> tuple[bool, str]:
    """Check the schema and every catalog reaction, including intermediate steps.

    Each submitted reactant multiset must match one complete outcome of applying
    its catalog template to the parent product. Atom maps and stereochemistry
    are ignored, as in the existing species comparison. This does not establish
    experimental feasibility or check task-specific prices and step limits.
    Database failures propagate so callers can distinguish unavailable evidence
    from an invalid reaction.
    """
    valid, error = validate_molecule(route)
    if not valid:
        return False, error

    def visit(molecule: dict[str, Any], path: str) -> tuple[bool, str]:
        if not molecule.get("children"):
            return True, ""
        reaction = molecule["children"][0]
        reaction_path = f"{path}.children[0]"
        template_id = reaction["template_id"]
        reactants = [child["smiles"] for child in reaction["children"]]
        try:
            outcomes = apply_template_retro(molecule["smiles"], str(template_id))
        except psycopg2.Error:
            raise
        except Exception as exc:
            return False, f"Reaction at {reaction_path}, template {template_id}: {exc}"
        if not outcomes:
            return False, (
                f"Reaction at {reaction_path}: template {template_id} does not apply "
                "to the parent molecule"
            )
        if not species_match(reactants, outcomes):
            return False, (
                f"Reaction at {reaction_path}: reactants do not match any complete "
                f"outcome of template {template_id}"
            )
        for index, child in enumerate(reaction["children"]):
            valid, error = visit(child, f"{reaction_path}.children[{index}]")
            if not valid:
                return False, error
        return True, ""

    valid, error = visit(route, "root")
    if not valid:
        return False, error
    return True, (
        "Route structure and catalog reaction steps are valid; "
        "prices and task-specific constraints have not been checked"
    )


def check_templates_equal(pred_rxn: str, ground_rxn_mapped: str) -> float:
    """
    Check if two mapped reactions are equal.

    Args:
        pred_rxn: The predicted mapped reaction SMILES.
        ground_rxn_mapped: The ground truth mapped reaction SMILES.
    """
    try:
        pred_reaction = ChemicalReaction(pred_rxn)
        ground_reaction = ChemicalReaction(ground_rxn_mapped)

        pred_reaction.generate_reaction_template()
        ground_reaction.generate_reaction_template()
        pred_hash = pred_reaction.retro_template.hash_from_bits()
        ground_hash = ground_reaction.retro_template.hash_from_bits()

        return 1.0 if pred_hash == ground_hash else 0.0
    except Exception as e:
        logger.warning(
            f"Error comparing reactions:\nPredicted: {pred_rxn}\nGround Truth: {ground_rxn_mapped}\nError: {e}"
        )
        return 0.0
