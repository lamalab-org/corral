"""Reconcile the plotted series with individual traces and shared tasks."""

from math import isnan

import numpy as np
import pandas as pd

from . import DATA
from .challenge import ID, reconstruct, wilson


def test_challenge_timing():
    trials = pd.read_csv(DATA / "trials.csv").set_index(ID)
    audit = pd.read_csv(DATA / "first_challenge.csv").set_index(
        ID, verify_integrity=True
    )
    pd.testing.assert_frame_equal(reconstruct(trials), audit)
    assert len(audit) == 542
    assert (audit.first_challenge >= 1).all()
    assert (audit.first_challenge <= audit.calls).all()
    assert (audit.subsequent_calls == audit.calls - audit.first_challenge).all()
    assert (audit.subsequent_batches == audit.subsequent_calls).all()
    assert audit.first_unique.isna().sum() == 220
    assert audit[audit.environment.eq("Psyco")].source.eq("matrix").all()
    estimates = pd.read_csv(DATA / "challenge_summary.csv").set_index("environment")
    assert estimates[
        ["conflict", "after_one", "after_three", "median_later"]
    ].to_numpy().tolist() == [[236, 228, 226, 14], [251, 234, 104, 2], [55, 54, 43, 5]]
    for env, group in audit.groupby("environment"):
        row = estimates.loc[env]
        assert row.conflict == len(group)
        assert row.after_one == group.subsequent_calls.gt(0).sum()
        assert row.after_three == group.subsequent_calls.ge(3).sum()
        assert row.median_later == group.subsequent_calls.median()


def test_intervals_and_sensitivity():
    assert wilson(0, 1)[0] == 0
    assert wilson(1, 1)[1] == 1
    assert isnan(wilson(0, 0)[0])
    assert np.allclose(wilson(27, 72), [0.27219178, 0.49047101])
    assert np.allclose(wilson(251, 251), [0.98492608, 1.0])
    ranges = pd.read_csv(DATA / "intervals.csv")
    assert len(ranges) == 15
    for r in ranges.itertuples():
        assert np.isclose(r.estimate, r.numerator / r.denominator)
        assert np.allclose(
            wilson(r.numerator, r.denominator), [r.wilson_low, r.wilson_high]
        )
    b = ranges.query('environment=="Psyco" and panel=="b"').iloc[0]
    assert np.allclose([b.omit_low, b.omit_high], [7 / 47, 21 / 26])
