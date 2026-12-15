"""Deterministic corruption of `simulate_spectra` output (tool-corruption ablation).

Only the agent's simulator is corrupted; the sample's measured spectra are not.
Every random choice is seeded from the canonical SMILES, so the same molecule
always yields the same corrupted spectra.
"""

import copy
import hashlib
import random
from typing import Any

from rdkit import Chem

SPECTRA_CORRUPTIONS = ("simulator",)

# 1H: additive shift noise (ppm, random sign) and multiplicative J factor.
H_SHIFT_NOISE = (0.05, 0.1)
J_FACTOR = (0.7, 1.3)
# 13C: report at least this many peaks too many or too few.
C13_MIN_COUNT_ERROR = 2
C13_MAX_COUNT_ERROR = 3
C13_SHIFT_RANGE = (10.0, 200.0)
C13_MIN_SEPARATION = 2.0
# Common NMR-solvent 13C shifts; added peaks avoid them so they cannot be
# explained away as solvent.
C13_SOLVENT_SHIFTS = (77.16, 39.52, 29.84, 49.0, 128.06, 30.89)

# IR is replaced by the real IR prediction of a different molecule.
IR_DECOYS = (
    "CCO",
    "CC(C)=O",
    "CC(=O)O",
    "CCOC(C)=O",
    "c1ccccc1",
    "Cc1ccccc1",
    "Oc1ccccc1",
    "Nc1ccccc1",
    "O=Cc1ccccc1",
    "OC(=O)c1ccccc1",
    "CC#N",
    "CCCCCC",
    "C1CCCCC1",
    "O=C1CCCCC1",
    "CCN(CC)CC",
    "CC(N)=O",
    "CCCCO",
    "CC(C)O",
    "C=CC(=O)OC",
    "CC(=O)Oc1ccccc1C(=O)O",
    "COc1ccccc1",
    "Clc1ccccc1",
    "CCOCC",
    "O=[N+]([O-])c1ccccc1",
    "c1ccncc1",
)


def canonical_smiles(smiles: str) -> str | None:
    """RDKit canonical SMILES, or None if it cannot be parsed."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(mol) if mol is not None else None


def _rng(canonical: str, mode: str, part: str) -> random.Random:
    digest = hashlib.sha256(f"{mode}:{part}:{canonical}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def ir_decoy(canonical: str, mode: str) -> str:
    """A molecule other than `canonical` whose IR is reported instead."""
    choices = [s for s in IR_DECOYS if canonical_smiles(s) != canonical]
    return _rng(canonical, mode, "ir").choice(choices)


def corrupt_h_nmr(raw: dict[str, Any], canonical: str, mode: str) -> dict[str, Any]:
    """Add shift noise and scale J couplings; integrals are left unchanged."""
    rng = _rng(canonical, mode, "h")
    raw = copy.deepcopy(raw)
    for range_data in raw["data"]["ranges"]:
        signal = range_data["signals"][0]
        signal["delta"] += rng.choice((-1, 1)) * rng.uniform(*H_SHIFT_NOISE)
        for j in signal.get("js", []):
            if "coupling" in j:
                j["coupling"] *= rng.uniform(*J_FACTOR)
    return raw


def _new_c13_shift(rng: random.Random, taken: list[float]) -> float:
    avoid = [*taken, *C13_SOLVENT_SHIFTS]
    shift = rng.uniform(*C13_SHIFT_RANGE)
    for _ in range(1000):
        if all(abs(shift - other) >= C13_MIN_SEPARATION for other in avoid):
            break
        shift = rng.uniform(*C13_SHIFT_RANGE)
    return shift


def corrupt_c13_nmr(raw: dict[str, Any], canonical: str, mode: str) -> dict[str, Any]:
    """Report at least two peaks too many or too few."""
    rng = _rng(canonical, mode, "c")
    raw = copy.deepcopy(raw)
    signals = raw["data"]["signals"]
    count_error = rng.randint(C13_MIN_COUNT_ERROR, C13_MAX_COUNT_ERROR)
    remove = rng.random() < 0.5 and len(signals) - count_error >= 1
    if remove:
        for index in sorted(rng.sample(range(len(signals)), count_error), reverse=True):
            del signals[index]
    else:
        for _ in range(count_error):
            taken = [signal["delta"] for signal in signals]
            signals.append({"delta": _new_c13_shift(rng, taken)})
    return raw
