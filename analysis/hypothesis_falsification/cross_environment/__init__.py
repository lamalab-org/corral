"""Cross-environment comparisons of pre-submission evidence in Corral Mini v2."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# Display order for the per-model plot and Psyco coverage checks.
MODELS = {
    "Claude Opus": {
        "claude-opus-4-5-20251101": "4.5",
        "claude-opus-4-7": "4.7",
        "claude-opus-5-5": "5.5",
    },
    "GPT": {
        "gpt-5-2025-08-07": "5",
        "gpt-5.6-sol": "5.6 Sol",
        "gpt-6.1-sol": "6.1 Sol",
    },
    "Kimi": {
        "kimi-k2-0905": "K2",
        "kimi-k2.5": "K2.5",
        "kimi-k3.1-pro": "K3.1 Pro",
    },
}
