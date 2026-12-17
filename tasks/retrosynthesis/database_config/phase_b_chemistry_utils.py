"""
Chemistry utility functions for Phase B production database.

This module provides functions to extract:
- Bond changes (formed, broken, order changed)
- Functional groups (formed, broken)

Replace the placeholder implementations with your actual code.
"""

import sys
from collections import Counter
from collections.abc import Iterator
from itertools import count
from pathlib import Path

from loguru import logger
from rdkit import Chem
from rxnutils.chem.reaction import ChemicalReaction
from rxnutils.chem.utils import split_rsmi, split_smiles_from_reaction

# The database scripts can run directly from a checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrosynthesis.constants import FG_PATTERNS, SMARTS

FG_SMARTS = SMARTS


def _mol_info_from_smiles_list(
    smiles_list: list[str], unmapped_ids: Iterator[int]
) -> tuple[dict, dict]:
    """Index bonds by original atom maps or unique, reaction-local negative IDs."""
    bonds = {}
    amapZ = {}
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        atom_ids = []
        for atom in mol.GetAtoms():
            atom_id = atom.GetAtomMapNum() or next(unmapped_ids)
            atom_ids.append(atom_id)
            amapZ[atom_id] = atom.GetAtomicNum()

        for b in mol.GetBonds():
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            m1, m2 = atom_ids[a1.GetIdx()], atom_ids[a2.GetIdx()]
            key = tuple(sorted((m1, m2)))
            bt = b.GetBondType()
            arom = bt == Chem.BondType.AROMATIC or (
                a1.GetIsAromatic() and a2.GetIsAromatic()
            )
            order = "AROMATIC" if arom else b.GetBondTypeAsDouble()
            bonds[key] = {"order": order, "aromatic": arom}

    return bonds, amapZ


def _pairZ_label(map_pair, rZ, pZ):
    """Create atomic number pair label (e.g., '6-8' for C-O bond)"""
    m1, m2 = map_pair
    z1 = rZ.get(m1, pZ.get(m1))
    z2 = rZ.get(m2, pZ.get(m2))
    if z1 is None or z2 is None:
        return None
    a, b = sorted((z1, z2))
    return f"{a}-{b}"


def obtain_bonds(mapped_rxn: str) -> dict[str, list[str]]:
    """
    Extract bond changes from mapped reaction SMILES.

    Filters out internal bonds within leaving groups (only reports bonds
    where at least one atom persists in products).

    Args:
        mapped_rxn (str): Atom-mapped reaction SMILES (reactants>>products)

    Returns:
        dict[str, list[str]]: Dict with keys:
        - 'formed': List of formed bonds (e.g., ['6-7', '6-8'])
        - 'broken': List of broken bonds
        - 'order_changed': List of bonds with order changes (e.g., ['6-6 (1.0->2.0)'])
    """
    try:
        rxn = ChemicalReaction(mapped_rxn)
        reactants_smiles = rxn.reactants_list
        products_smiles = rxn.products_list

        # Each unmapped atom on either side gets a fresh ID. Only the original
        # positive map numbers can identify the same atom across the arrow.
        unmapped_ids = count(-1, -1)
        rbonds, rZ = _mol_info_from_smiles_list(reactants_smiles, unmapped_ids)
        pbonds, pZ = _mol_info_from_smiles_list(products_smiles, unmapped_ids)

        persistent_atoms = set(rZ.keys()) & set(pZ.keys())

        rkeys, pkeys = set(rbonds), set(pbonds)

        # Broken bonds (only if at least one atom persists)
        broken_keys = []
        for k in rkeys - pkeys:
            m1, m2 = k
            if m1 in persistent_atoms or m2 in persistent_atoms:
                broken_keys.append(k)

        # Formed bonds
        formed_keys = list(pkeys - rkeys)

        # Order changed bonds
        order_changed_keys = [
            k for k in (rkeys & pkeys) if rbonds[k]["order"] != pbonds[k]["order"]
        ]

        # Build output lists
        formed = []
        broken = []
        order_changed = []

        for k in formed_keys:
            label = _pairZ_label(k, rZ, pZ)
            if label:
                formed.append(label)

        for k in broken_keys:
            label = _pairZ_label(k, rZ, pZ)
            if label:
                broken.append(label)

        for k in order_changed_keys:
            label = _pairZ_label(k, rZ, pZ)
            if label:
                old = rbonds[k]["order"]
                new = pbonds[k]["order"]
                order_changed.append(f"{label} ({old}->{new})")

        return {
            "formed": sorted(formed),
            "broken": sorted(broken),
            "order_changed": sorted(order_changed),
        }

    except Exception as e:
        logger.warning(f"Bond detection failed for {mapped_rxn[:50]}...: {e}")
        return {"formed": [], "broken": [], "order_changed": []}


def _functional_group_sites(mol: Chem.Mol, shared_maps: set[int]) -> Counter:
    """Count each group at the atoms that can be traced across the reaction."""
    atom_maps = [atom.GetAtomMapNum() for atom in mol.GetAtoms()]
    sites = Counter()
    for name, pattern in FG_PATTERNS.items():
        for match in mol.GetSubstructMatches(pattern):
            site = frozenset(atom_maps[i] for i in match if atom_maps[i] in shared_maps)
            if site or not shared_maps:
                sites[name, site] += 1
    return sites


def detect_functional_groups_in_molecule(smiles: str) -> list[str]:
    """Return one label per matching group, including repeated occurrences."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    return sorted(name for name, _ in _functional_group_sites(mol, set()).elements())


def get_functional_groups(mapped_rxn: str) -> dict[str, list[str]]:
    """Compare group occurrences at retained atoms. With no atom maps, compare counts."""
    reactants, _, products = split_rsmi(mapped_rxn)
    sides = []
    for side in (reactants, products):
        mol = Chem.MolFromSmiles(".".join(split_smiles_from_reaction(side)))
        if mol is None:
            raise ValueError(f"Invalid reaction component: {side}")
        sides.append(mol)
    before, after = sides
    shared_maps = {a.GetAtomMapNum() for a in before.GetAtoms()}.intersection(
        a.GetAtomMapNum() for a in after.GetAtoms()
    )
    shared_maps.discard(0)
    reactant_sites = _functional_group_sites(before, shared_maps)
    product_sites = _functional_group_sites(after, shared_maps)
    return {
        "formed": sorted(name for name, _ in (product_sites - reactant_sites).elements()),
        "broken": sorted(name for name, _ in (reactant_sites - product_sites).elements()),
    }
