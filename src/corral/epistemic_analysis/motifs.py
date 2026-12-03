"""Direct temporal questions for the registered graph patterns."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .epistemic_prompts import (
    DIRECT_MOTIF_PROMPTS,
    EXPLICIT_EVIDENCE_RULES,
    MOTIF_CRITERIA,
    RELATION_DESCRIPTIONS,
    STATUS_DESCRIPTIONS,
    motif_instructions,
)
from .patterns import DESCRIPTIVE_ANTIPATTERNS
from .patterns import MOTIFS as GRAPH_MOTIFS
from .patterns import Motif as GraphMotif

__all__ = [
    "DESCRIPTIVE_ANTIPATTERNS",
    "MOTIFS",
    "RELATION_DESCRIPTIONS",
    "STATUS_DESCRIPTIONS",
    "Motif",
    "motif_questions",
    "select_motifs",
]


@dataclass(frozen=True)
class Motif(GraphMotif):
    criteria: str

    def question(self):
        prompt = DIRECT_MOTIF_PROMPTS.get(self.name, {})
        return {
            "type": "choice",
            "instructions": motif_instructions(**asdict(self))
            + "\n\n"
            + EXPLICIT_EVIDENCE_RULES,
            "criteria": {
                status: prompt.get(status, "{meaning}").format(meaning=default)
                for status, default in STATUS_DESCRIPTIONS.items()
            },
        }


MOTIFS = tuple(
    Motif(**asdict(motif), criteria=MOTIF_CRITERIA[motif.name])
    for motif in GRAPH_MOTIFS
)


def select_motifs(names):
    """Preserve registry order for requests, answers, and stored reports."""
    if names is None:
        return MOTIFS
    if isinstance(names, str):
        names = [names]
    requested = set(names)
    if not requested or len(requested) != len(names):
        raise ValueError("Select at least one motif and specify each name only once")
    unknown = requested.difference(m.name for m in MOTIFS)
    if unknown:
        raise ValueError(f"Unknown motifs: {', '.join(sorted(unknown))}")
    return tuple(m for m in MOTIFS if m.name in requested)


def motif_questions(motifs=MOTIFS) -> list[dict]:
    questions = []
    for motif in motifs:
        question = motif.question()
        questions.append(
            {
                "type": "choice",
                "name": motif.name,
                "instructions": question["instructions"],
                "choices": [
                    {"value": status, "description": description}
                    for status, description in question["criteria"].items()
                ],
            }
        )
    return questions
