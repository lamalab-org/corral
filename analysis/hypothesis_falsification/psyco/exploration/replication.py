"""Use the scorer's omitted-item restoration for a same-variable BIC comparison."""

from functools import lru_cache

from analysis.hypothesis_falsification.trajectory import write_csv
from corral_psychometrics.score import _restore_items, observed_in_spec, validate_syntax

from . import OUT
from .counterfactual import fit, frames, trim
from .originals import params, submissions
from .panel import REP, bank


def main():
    task, choices = next((t, c) for t, c in bank().items() if t.startswith(REP))
    p = params(task)
    x, items = frames(task)["replication"]

    @lru_cache(None)
    def quality(spec):
        try:
            validated = validate_syntax(spec, items, p["max_factors"])
            omitted = sorted(set(p["items"]) - observed_in_spec(validated, items))
            if omitted:
                validated = _restore_items(validated, omitted, p["factor_items"])
            if observed_in_spec(validated, items) != set(items):
                return {"admissible": 0, "error": "different variables"}
            return fit(validated, x, items)[1]
        except (ValueError, TypeError, KeyError) as err:
            return {"admissible": 0, "error": type(err).__name__}

    rows = []
    for r in submissions():
        if (
            r["task_id"] != task
            or r["trace"] != "ordered"
            or r["passed"]
            or not isinstance(r["answer"], dict)
        ):
            continue
        obj = r["answer"]
        poor = obj["findings"].get("poor_items", [])
        for name, spec in [
            ("submitted", obj.get("model_syntax", "")),
            *[(n, trim(s, poor)) for n, (_, s, _) in choices.items()],
        ]:
            rows.append(
                {"execution_id": r["execution_id"], "candidate": name, **quality(spec)}
            )
    write_csv(OUT / "replication_fits.csv", rows)


if __name__ == "__main__":
    main()
