"""Mixed-effects models (statsmodels)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def mixed_logistic(df: pd.DataFrame, formula: str, re: dict[str, str], max_rows: int, seed: int) -> pd.DataFrame:
    """Bayesian (variational) mixed logistic regression with random intercepts.

    Example: mixed_logistic(d, "y ~ score * C(group)", {"spk": "0 + C(spk)", "sent": "0 + C(sentence_id)"}, ...)
    Returns a coefficient table (posterior mean, sd, approximate 95% interval).
    """
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    d = df.sample(n=min(max_rows, len(df)), random_state=seed) if len(df) > max_rows else df
    m = BinomialBayesMixedGLM.from_formula(formula, re, d)
    r = m.fit_vb()
    names = m.exog_names
    fe = pd.DataFrame({"term": names, "mean": r.fe_mean, "sd": r.fe_sd})
    fe["ci_lo"] = fe["mean"] - 1.96 * fe["sd"]
    fe["ci_hi"] = fe["mean"] + 1.96 * fe["sd"]
    fe["n_rows"] = len(d)
    return fe


def mixed_linear(df: pd.DataFrame, formula: str, group_col: str) -> pd.DataFrame:
    """Linear mixed model with a random intercept for `group_col` (e.g. speaker)."""
    """Also returns an OLS fit with speaker-clustered standard errors as a check that does not
    depend on the mixed-model optimizer (rows with method="ols_cluster"). The column `converged`
    says whether the mixed fit converged; if it did not, read the ols_cluster rows."""
    import warnings

    import statsmodels.formula.api as smf

    n_groups = int(df[group_col].nunique())
    out = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            r = smf.mixedlm(formula, df, groups=df[group_col]).fit(reml=True)
            ci = r.conf_int().loc[r.params.index]
            conv = bool(getattr(r, "converged", True)) and not any(
                "converge" in str(w.message).lower() for w in caught)
            out.append(pd.DataFrame({"method": "mixedlm", "term": r.params.index, "coef": r.params.values,
                                     "se": r.bse.values, "p": r.pvalues.values, "ci_lo": ci[0].values,
                                     "ci_hi": ci[1].values, "converged": conv, "n_rows": int(r.nobs),
                                     "n_groups": n_groups}))
        except Exception as e:  # noqa: BLE001
            print(f"mixedlm failed: {e}")
    codes = pd.factorize(df[group_col])[0]
    o = smf.ols(formula, df).fit(cov_type="cluster", cov_kwds={"groups": codes})
    ci = o.conf_int()
    out.append(pd.DataFrame({"method": "ols_cluster", "term": o.params.index, "coef": o.params.values,
                             "se": o.bse.values, "p": o.pvalues.values, "ci_lo": ci[0].values,
                             "ci_hi": ci[1].values, "converged": True, "n_rows": int(o.nobs),
                             "n_groups": n_groups}))
    return pd.concat(out, ignore_index=True)
