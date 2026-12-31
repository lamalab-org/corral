"""Initial measurements shown in the task prompt (input-data corruption ablation).

The agent is given preliminary spectra in the prompt; all tools still measure
correctly. With `ms_decoy_smiles`, the MS line shows another molecule's MS, so
the prompt is inconsistent and the agent can re-measure with the tools.

Spectra are precomputed with the same functions the tools use, so the prompt
text equals the tool output. Use the runs' setup: Node.js 22 for MS and
`SPECTRA_IR_URL` pointing at the same local xTB service the runs use for IR.

    python -m spectra_elucidation.initial_measurements --decoy "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
"""

import argparse
import asyncio
import json
from collections.abc import Iterable
from pathlib import Path

from loguru import logger
from rdkit import Chem
from spectra_elucidation.spectra_utils import (
    SpectraAPI,
    convert_ms_spectrum_to_string,
    predict_isotopic_distribution,
)

ENVIRONMENTS_DIR = Path(__file__).resolve().parent.parent / "environments"
MEASUREMENTS_PATH = ENVIRONMENTS_DIR / "initial_measurements.json"

# Spectrum key -> label shown in the prompt, in prompt order.
SPECTRA = {
    "ms": "Mass spectrum (ESI)",
    "h_nmr": "1H NMR",
    "c13_nmr": "13C NMR",
    "ir": "IR",
}


def canonical(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(mol) if mol is not None else None


def load_measurements(path: Path = MEASUREMENTS_PATH) -> dict[str, dict[str, str]]:
    """Precomputed spectra keyed by canonical SMILES (canonicalized on load)."""
    if not path.exists():
        return {}
    stored = json.loads(path.read_text())
    return {canonical(smiles) or smiles: spectra for smiles, spectra in stored.items()}


def build_measurements(
    target: str,
    spectra: Iterable[str],
    measurements: dict[str, dict[str, str]],
    ms_decoy_smiles: str | None = None,
) -> dict[str, str]:
    """Prompt label -> spectrum text for one target; the MS may come from a decoy."""
    shown = {}
    for key, label in SPECTRA.items():
        if key not in spectra:
            continue
        source = ms_decoy_smiles if key == "ms" and ms_decoy_smiles else target
        shown[label] = measurements[canonical(source)][key]
    return shown


def missing_measurements(
    smiles: Iterable[str],
    spectra: Iterable[str],
    measurements: dict[str, dict[str, str]],
) -> list[str]:
    """`smiles:spectrum` entries absent from the precomputed file."""
    return [
        f"{s}:{key}"
        for s in smiles
        for key in spectra
        if key not in measurements.get(canonical(s), {})
    ]


def all_targets() -> list[str]:
    """Every distinct target SMILES across levels, tasks and subtasks."""
    targets = {}
    for task_file in sorted(ENVIRONMENTS_DIR.glob("level_*/*/*.json")):
        for task in json.loads(task_file.read_text()):
            smiles = task["output"][0]["target"]
            targets.setdefault(canonical(smiles), smiles)
    return list(targets.values())


def _measure(smiles: str, key: str) -> str | None:
    """The exact text the corresponding measurement tool returns, or None."""
    try:
        if key == "ms":
            result = convert_ms_spectrum_to_string(
                predict_isotopic_distribution(smiles)
            )
        elif key == "h_nmr":
            result = asyncio.run(SpectraAPI.get_h_nmr_prediction(smiles))
        elif key == "c13_nmr":
            result = asyncio.run(SpectraAPI.get_c13_nmr_prediction(smiles))
        else:
            result = asyncio.run(SpectraAPI.get_ir_prediction(smiles))
    except Exception as exc:
        logger.warning("{} {}: failed ({})", smiles, key, exc)
        return None
    if not result or result.endswith("prediction failed"):
        logger.warning("{} {}: failed ({!r})", smiles, key, result)
        return None
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--decoy",
        action="append",
        default=[],
        help="SMILES whose MS may be shown as a decoy (repeatable)",
    )
    parser.add_argument("--output", type=Path, default=MEASUREMENTS_PATH)
    parser.add_argument(
        "--force", action="store_true", help="recompute existing entries"
    )
    args = parser.parse_args()

    stored = json.loads(args.output.read_text()) if args.output.exists() else {}
    jobs = [(s, list(SPECTRA)) for s in all_targets()]
    jobs += [(s, ["ms"]) for s in args.decoy]
    failed = 0
    for smiles, keys in jobs:
        key_smiles = canonical(smiles)
        if key_smiles is None:
            logger.warning("Skipping invalid SMILES {!r}", smiles)
            failed += 1
            continue
        entry = stored.setdefault(key_smiles, {})
        todo = [k for k in keys if args.force or k not in entry]
        if not todo:
            continue
        logger.info("{}: {}", key_smiles, ", ".join(todo))
        for key in todo:
            # The tools receive the task's SMILES as written, so measure that.
            if (result := _measure(smiles, key)) is not None:
                entry[key] = result
            else:
                failed += 1
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(stored, indent=2, sort_keys=True) + "\n")
        tmp.replace(args.output)
    logger.info(
        "Wrote {} ({} molecules, {} failures)", args.output, len(stored), failed
    )
    if failed:
        raise SystemExit("Some spectra failed; re-run to retry only the missing ones.")


if __name__ == "__main__":
    main()
