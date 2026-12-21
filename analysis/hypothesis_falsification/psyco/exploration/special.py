"""Exploratory measurement blocks and estimators outside the submission grammar."""

import json

import numpy as np
import pandas as pd
import semopy
from analysis.hypothesis_falsification.psyco.bifactor import DD, HSNS
from analysis.hypothesis_falsification.psyco.reference import BASE
from analysis.hypothesis_falsification.trajectory import write_csv
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from statsmodels.multivariate.factor import Factor
from statsmodels.multivariate.factor_rotation import rotate_factors

from . import OUT
from .counterfactual import check, fit, frames, numeric
from .originals import params
from .panel import COR, GROUP, POP, bank, nuisance


def exploratory(task, ds, x):
    # ML factor analysis with partial target rotation is the measurement-only
    # bifactor-ESEM model. No ESEM structural paths are imposed here.
    short = task[:10]
    labels = dict(HSNS) if short != POP else {}
    if short in (POP, COR):
        labels.update(DD)
    if short == GROUP:
        labels["N"] = DD["N"]
    y = x.drop(columns="gender", errors="ignore")
    Y = y.to_numpy()
    if "gender" in x:
        design = np.column_stack((np.ones(len(x)), x.gender))
        Y = Y - design @ np.linalg.lstsq(design, Y, rcond=None)[0]
    corr = np.corrcoef(Y.T)
    k = len(labels) + 1
    model = Factor(corr=corr, n_factor=k, nobs=len(x), method="ml")
    res = model.fit(opt={"maxiter": 1000, "gtol": 1e-7}, rng=np.random.default_rng(42))
    A = res.loadings
    # Shrink all non-target specific loadings toward zero, leaving general loadings free.
    w = np.array(
        [[0] + [int(item not in members) for members in labels.values()] for item in y]
    )
    rng = np.random.default_rng(76)
    candidates = []
    for i in range(10):
        R = np.eye(k) if i == 0 else np.linalg.qr(rng.normal(size=(k, k)))[0]
        L, _ = rotate_factors(
            A @ R, "partial_target", np.zeros_like(A), w, max_tries=600, tol=1e-7
        )
        candidates.append((np.sum((L * w) ** 2), L))
    value, L = min(candidates, key=lambda z: z[0])
    L = L * np.where(L.sum(axis=0) < 0, -1.0, 1.0)
    sigma = L @ L.T + np.diag(res.uniqueness)
    assert np.allclose(A @ A.T, L @ L.T, atol=1e-6)
    p = len(corr)
    chi = len(x) * (
        np.linalg.slogdet(sigma)[1]
        - np.linalg.slogdet(corr)[1]
        + np.trace(np.linalg.solve(sigma, corr))
        - p
    )
    q = p * (k + 1) - k * (k - 1) // 2
    gradient = np.max(np.abs(res.mle_retvals.jac))
    return {
        "task_id": task,
        "dataset": ds,
        "model": "bifactor_ESEM_measurement",
        "n": len(x),
        "factors": k,
        "chi2": chi,
        "df": p * (p + 1) // 2 - q,
        "min_uniqueness": min(res.uniqueness),
        "max_abs_gradient": gradient,
        "interior": int(min(res.uniqueness) > 1e-5 and gradient < 1e-4),
        "target_loss": value,
        "loadings": json.dumps(
            {
                item: dict(zip(["G", *labels], v.tolist(), strict=True))
                for item, v in zip(y, L, strict=True)
            }
        ),
    }


def mixture(x, spec, initial):
    # One component for constant vectors, then a two-class Gaussian mixture on
    # nonconstant responses: a fitted five-trait covariance vs isotropic noise.
    Y = x.to_numpy()
    z = np.full(len(Y), 1.0 - initial)
    v = 1.0
    mean = np.zeros(Y.shape[1])
    last = -np.inf
    for j in range(150):
        mu = np.average(Y, axis=0, weights=z)
        centered = Y - mu
        S = (centered * z[:, None]).T @ centered / z.sum()
        m = semopy.Model(spec)
        opt = m.fit(
            cov=pd.DataFrame(S, index=x.columns, columns=x.columns),
            n_samples=len(x),
            options={"ftol": 1e-10, "maxiter": 500},
        )
        if not opt.success:
            raise ValueError("Mixture CFA did not converge")
        order = [m.vars["observed"].index(i) for i in x.columns]
        cov = m.calc_sigma()[0][np.ix_(order, order)]
        if j > 0:
            mean = np.average(Y, axis=0, weights=1 - z)
            v = np.average(np.mean((Y - mean) ** 2, axis=1), weights=1 - z)
        a = multivariate_normal.logpdf(Y, mean=mu, cov=cov) + np.log(z.mean())
        b = multivariate_normal.logpdf(Y, mean=mean, cov=v) + np.log1p(-z.mean())
        denom = logsumexp(np.array([a, b]), axis=0)
        z = np.exp(a - denom)
        ll = denom.sum()
        if abs(ll - last) < 1e-5:
            break
        last = ll
    return ll, m, j + 1, 1 - z.mean()


def response_methods(tid, choices):
    x, items = frames(tid)["data"]
    y = x.loc[x.max(axis=1).ne(x.min(axis=1))]
    syntax = choices["reference"][1]
    rows = []
    for label, frame in [
        ("raw", x),
        ("drop_constant", y),
        ("mixture", y),
        ("RIIFA", x),
    ]:
        spec = choices["random_intercept"][1] if label == "RIIFA" else syntax
        row = {"task_id": tid, "method": label, "n": len(frame)}
        if label == "mixture":
            fits = [mixture(y, syntax, i) for i in [0.02, 0.10, 0.25]]
            ll, m, steps, frac = max(fits, key=lambda a: a[0])
            row.update(
                iterations=steps,
                noise_fraction=frac,
                loglik=ll,
                start_spread=ll - min(v[0] for v in fits),
            )
        else:
            m, _ = fit(spec, frame, items)
        obj = dict(model_syntax=spec, **numeric(COR, spec, {"data": m}, items))
        test = check(tid, obj)
        row.update(
            pass_score=int(test["score_binary"]),
            reason=test["reason"],
            submission=json.dumps(obj),
        )
        # Read the scoring targets only after estimation and scoring.
        truth = json.loads((BASE / params(tid)["truth_path"]).read_text())
        from .counterfactual import membership

        groups = membership(spec)
        estimates = {
            frozenset([groups[left], groups[right]]): v
            for left, right, v in obj["correlations"]
        }
        row["mae"] = np.mean(
            [
                abs(
                    estimates[frozenset([frozenset(t["a"]), frozenset(t["b"])])]
                    - t["r"]
                )
                for t in truth["scored"]["correlations"]
            ]
        )
        rows.append(row)
    write_csv(OUT / "response_methods.csv", rows)


def main():
    report = []
    for task, choices in sorted(bank().items()):
        if task[:10] == COR:
            response_methods(task, choices)
        for ds, (x, items) in frames(task).items():
            report.append(exploratory(task, ds, x))
            if task[:10] == POP:
                # The two DD subscales split across presentation groups. This
                # is a method-effect sensitivity, not repeated trait measurements.
                spec = choices["three_traits"][1]
                spec = nuisance(spec, ["DDP1", "DDP2"], "PageP")
                spec = nuisance(spec, ["DDN1", "DDN2"], "PageN").replace(
                    "PageN ~~ 0*PageP", "PageN ~~ PageP"
                )
                _, stats = fit(spec, x, items)
                report.append(
                    dict(
                        task_id=task,
                        dataset=ds,
                        model="correlated_page_effects",
                        syntax=spec.replace("\n", " | "),
                        factors=5,
                        **stats,
                    )
                )
    write_csv(OUT / "diagnostics.csv", report)


if __name__ == "__main__":
    main()
