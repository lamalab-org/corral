"""Timing information derived from the exact published reports."""

import orjson
import sources as s


def read():
    index = {
        r["execution_id"]: orjson.loads(r["timing_json"])
        for r in s.release.report_rows("feedback")
    }
    if len(index) != 1620 or set(index) != {
        r["source_trial_id"] for r in s.release.epistemic_trials()
    }:
        raise ValueError(
            "Timing supplement does not match the released Epistemic executions"
        )
    return index
