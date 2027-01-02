"""Model-family exploration and scorer counterfactuals for Psyco Mini v2."""

from analysis.hypothesis_falsification.psyco import DATA
from analysis.hypothesis_falsification.psyco.prepare import CACHE

OUT = DATA / "exploration"
ANSWERS = CACHE.with_name("psyco_answers.jsonl")
CALLS = CACHE.with_name("psyco_steps.jsonl.gz")
