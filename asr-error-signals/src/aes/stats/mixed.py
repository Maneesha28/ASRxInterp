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
    import statsmodels.formula.api as smf

    r = smf.mixedlm(formula, df, groups=df[group_col]).fit(reml=True)
    ci = r.conf_int()
    return pd.DataFrame({"term": r.params.index, "coef": r.params.values, "se": r.bse.values,
                         "p": r.pvalues.values, "ci_lo": ci[0].values, "ci_hi": ci[1].values,
                         "n_rows": int(r.nobs), "n_groups": int(df[group_col].nunique())})
