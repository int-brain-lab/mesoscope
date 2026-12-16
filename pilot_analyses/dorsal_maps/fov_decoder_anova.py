"""Fixed-effects three-way ANOVA for the repeated SP058 mesoscope FOVs."""

import numpy as np
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

from decode_v2 import BINARY, OUT_V2
from fov_decoder_summary import N_SESSIONS, SUBJECT, load_repeated_scores


FACTORS = ("target", "fov", "session")


def fit_anova(scores):
    """Fit main effects and two-way interactions, leaving the three-way residual."""
    data = scores.loc[scores.target.isin((*BINARY, "wheel_trial"))].copy()
    expected_levels = (4, 8, N_SESSIONS)
    if (tuple(data[factor].nunique() for factor in FACTORS) != expected_levels
            or len(data) != np.prod(expected_levels) or data.duplicated(list(FACTORS)).any()):
        raise ValueError("Expected one score in each of the 4 target × 8 FOV × 19 session cells.")
    if not np.isfinite(data.score).all():
        raise ValueError("The ANOVA requires a finite decoder score in every cell.")

    data["skill"] = np.where(data.target.isin(BINARY), 2 * (data.score - 0.5), data.score)
    terms = [f"C({factor}, Sum)" for factor in FACTORS]
    formula = f"skill ~ ({' + '.join(terms)}) ** 2"
    fit = ols(formula, data=data).fit()
    fitted = data.assign(fitted=fit.fittedvalues)
    for factor in FACTORS:
        means = fitted.groupby(factor)[["skill", "fitted"]].mean()
        np.testing.assert_allclose(means["skill"], means["fitted"], atol=1e-12, rtol=0)

    table = anova_lm(fit, typ=2).rename(columns={"sum_sq": "ss", "F": "f", "PR(>F)": "p"})
    for factor, term in zip(FACTORS, terms):
        table.index = table.index.str.replace(term, factor, regex=False)
    table.index.name = "effect"
    table["df"] = table.df.astype(int)
    table["ms"] = table.ss / table.df
    residual_ss = table.at["Residual", "ss"]
    table["partial_eta_squared"] = table.ss / (table.ss + residual_ss)
    table.loc["Residual", "partial_eta_squared"] = np.nan
    return table[["df", "ss", "ms", "f", "p", "partial_eta_squared"]]


def main():
    cache = OUT_V2 / "fov_decoder_maps" / SUBJECT
    scores, _, _ = load_repeated_scores(cache)
    table = fit_anova(scores)
    table.to_csv(cache / "repeated_fov_decoder_anova.csv")
    print(table.to_string())


if __name__ == "__main__":
    main()
