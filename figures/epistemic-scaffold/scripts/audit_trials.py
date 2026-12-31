"""Audit every Mini v2 Epistemic trial used for the appendix, including empty traces.

Run python figures/epistemic-scaffold/scripts/audit_trials.py.
Uses the same pinned Hugging Face releases as agent_appendix.py.
The trial columns and the lists of missing indices use zero-based numbering.
"""

import logging
from collections import Counter, defaultdict

import sources as s
from agent_data import write_csv

KEY = ("environment", "level", "model", "task_id")


def key(row):
    return tuple(str(row[col]) for col in KEY)


def audit():
    from report_timing import read

    timing = read()
    groups = defaultdict(list)
    for row in s.release.epistemic_trials():
        groups[key(row)].append(row)
    result = []
    for group, rows in sorted(groups.items()):
        record = dict(zip(KEY, group, strict=True))
        missing = []
        submitted = 0
        if sorted(r["trial"] for r in rows) != list(range(5)):
            raise ValueError(f"Missing repeats {group}")
        for row in rows:
            i = row["trial"]
            event = timing[row["source_trial_id"]]
            record[f"trial_{i}"] = event["status"]
            submitted += event["status"].startswith("submitted_")
            if not row["annotation_available"]:
                if event["starts"] or not row["content_filter_before_first_turn"]:
                    raise ValueError(f"Unexpected missing annotation {group}")
                missing.append(str(i))
        record.update(
            submissions=submitted,
            reviewed=5 - len(missing),
            no_assistant_turn=" ".join(missing),
            unannotated=" ".join(missing),
        )
        result.append(record)
    return result


if __name__ == "__main__":
    results = audit()
    s.DATA_DIR.mkdir(exist_ok=True)
    path = s.DATA_DIR / "agent_trial_audit.csv"
    write_csv(path, results)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger = logging.getLogger(__name__)
    logger.info(
        f"{len(results)} model-task combinations, {sum(r['submissions'] for r in results)} submitted answers, {sum(r['reviewed'] for r in results)} reviewed trials"
    )
    logger.info(Counter(r[f"trial_{i}"] for r in results for i in range(5)))
