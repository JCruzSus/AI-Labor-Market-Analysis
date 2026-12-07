
"""
Revised national occupation fixed-effects analysis.

Run after national preparation:
    py -3.11 inferential_models.py

This version fixes the rank-deficient STEM interaction in the first model.
With year fixed effects, the three STEM-group x post interactions sum to the
post-period indicator and are collinear with the year effects. Therefore,
Non-STEM is explicitly the reference group and only STEM and STEM-related
interactions are included.

Three specifications are estimated for both strict YOY outcomes:
  1. AI-only: standardized AI exposure x post-ChatGPT
  2. STEM-only: STEM and STEM-related x post-ChatGPT (Non-STEM reference)
  3. Combined: both sets of interactions

All models include occupation and year fixed effects and standard errors
clustered by occupation. These are conditional associations, not causal
effects. ACS margins of error are not fully propagated.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

PANEL_FILE = Path("data/processed/national_occupation_panel.csv")
RESULTS = Path("results")

OUTCOMES = [
    "employment_growth_yoy_pct",
    "real_earnings_growth_yoy_pct",
]


def build_sample():
    if not PANEL_FILE.exists():
        raise FileNotFoundError(
            "Run py -3.11 scripts/04_prepare_national_analysis.py first."
        )

    df = pd.read_csv(
        PANEL_FILE,
        dtype={"census_occ_code": "string"},
        low_memory=False,
    )

    for col in [
        "year", "ai_exposure_score", "interval_years",
        *OUTCOMES,
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[
        df["year"].between(2016, 2025)
        & df["stem_category"].isin(["STEM", "STEM-related", "Non-STEM"])
        & df["ai_exposure_score"].notna()
        & df["interval_years"].eq(1)
    ].copy()

    # Strict one-year changes only. 2021 is excluded because it spans 2019-2021.
    df["post_chatgpt"] = (df["year"] >= 2023).astype(int)

    # Scale AI exposure to one standard deviation for a readable coefficient.
    score_mean = df["ai_exposure_score"].mean()
    score_sd = df["ai_exposure_score"].std(ddof=0)
    if not np.isfinite(score_sd) or score_sd == 0:
        raise RuntimeError("AI exposure score has no usable variation.")
    df["ai_exposure_z"] = (df["ai_exposure_score"] - score_mean) / score_sd

    # Explicit binary interactions with Non-STEM as the omitted/reference group.
    df["is_stem"] = df["stem_category"].eq("STEM").astype(int)
    df["is_stem_related"] = df["stem_category"].eq("STEM-related").astype(int)

    if df["census_occ_code"].nunique() < 30:
        raise RuntimeError("Too few occupations remain for fixed-effects analysis.")

    return df, score_mean, score_sd


def fit_one(sample, outcome, specification, formula, score_mean, score_sd):
    data = sample.dropna(subset=[outcome]).copy()
    if len(data) < 100:
        raise RuntimeError(f"Insufficient observations for {outcome}: {len(data)}")

    fitted = smf.ols(formula, data=data).fit(
        cov_type="cluster",
        cov_kwds={"groups": data["census_occ_code"]},
    )

    # Do not emit inference from a rank-deficient design.
    design = fitted.model.exog
    rank = int(np.linalg.matrix_rank(design))
    columns = int(design.shape[1])
    if rank < columns:
        raise RuntimeError(
            f"{specification} / {outcome} design matrix is rank deficient "
            f"(rank={rank}, columns={columns}). No coefficient table was saved."
        )

    condition_number = float(np.linalg.cond(design))
    if condition_number > 1e10:
        warnings.warn(
            f"High condition number ({condition_number:.3g}) for "
            f"{specification}/{outcome}; inspect scaling and collinearity."
        )

    return fitted, data, rank, columns, condition_number


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    df, score_mean, score_sd = build_sample()

    base = "C(census_occ_code) + C(year)"
    specifications = {
        "AI exposure only": (
            f"{base} + ai_exposure_z:post_chatgpt",
            ["ai_exposure_z:post_chatgpt"],
        ),
        "STEM categories only": (
            f"{base} + is_stem:post_chatgpt + is_stem_related:post_chatgpt",
            ["is_stem:post_chatgpt", "is_stem_related:post_chatgpt"],
        ),
        "Combined": (
            f"{base} + ai_exposure_z:post_chatgpt "
            "+ is_stem:post_chatgpt + is_stem_related:post_chatgpt",
            [
                "ai_exposure_z:post_chatgpt",
                "is_stem:post_chatgpt",
                "is_stem_related:post_chatgpt",
            ],
        ),
    }

    coefficient_rows = []
    diagnostic_rows = []
    report_parts = [
        "REVISED NATIONAL OCCUPATION FIXED-EFFECTS ANALYSIS",
        "=" * 65,
        "Geography: United States national ACS observations only.",
        "Outcomes: strict one-year employment and real earnings growth (%).",
        "Years used: 2016-2019 and 2022-2025; 2021 is excluded because it spans 2019-2021.",
        "Pre period: 2016-2022; post period: 2023-2025.",
        "Occupation and year fixed effects included.",
        "Standard errors clustered by occupation code.",
        "Non-STEM is the reference group for STEM category interactions.",
        f"AI exposure score standardized using mean={score_mean:.4f}, SD={score_sd:.4f}.",
        "AI exposure coefficient is the post-period change associated with a one-SD higher exposure score.",
        "STEM coefficients are post-period growth differences relative to Non-STEM.",
        "All coefficients are conditional associations, not causal effects.",
        "ACS margins of error are not fully propagated into these regressions.",
        "",
    ]

    for outcome in OUTCOMES:
        for specification, (rhs, key_terms) in specifications.items():
            formula = f"{outcome} ~ {rhs}"
            fitted, data, rank, columns, condition = fit_one(
                df, outcome, specification, formula, score_mean, score_sd
            )

            years = sorted(data["year"].dropna().astype(int).unique().tolist())
            occupations = data["census_occ_code"].nunique()

            report_parts.append(
                f"\n\n===== {outcome} | {specification} =====\n"
                f"N={int(fitted.nobs):,}; occupations={occupations:,}; "
                f"years={years}\n"
                f"Design matrix rank={rank}/{columns}; condition number={condition:.4g}\n\n"
                f"{fitted.summary()}"
            )

            diagnostic_rows.append({
                "outcome": outcome,
                "specification": specification,
                "observations": int(fitted.nobs),
                "occupations": occupations,
                "years": ",".join(map(str, years)),
                "design_rank": rank,
                "design_columns": columns,
                "condition_number": condition,
                "r_squared": fitted.rsquared,
                "adjusted_r_squared": fitted.rsquared_adj,
            })

            ci = fitted.conf_int()
            for term in key_terms:
                coefficient_rows.append({
                    "outcome": outcome,
                    "specification": specification,
                    "term": term,
                    "coefficient": fitted.params[term],
                    "standard_error": fitted.bse[term],
                    "p_value": fitted.pvalues[term],
                    "confidence_interval_low": ci.loc[term, 0],
                    "confidence_interval_high": ci.loc[term, 1],
                    "n_observations": int(fitted.nobs),
                    "n_occupations": occupations,
                    "design_rank": rank,
                    "design_columns": columns,
                    "condition_number": condition,
                })

    report_path = RESULTS / "national_fixed_effects_regressions_REVISED.txt"
    coef_path = RESULTS / "national_fixed_effects_key_coefficients_REVISED.csv"
    diagnostics_path = RESULTS / "national_fixed_effects_diagnostics_REVISED.csv"

    report_path.write_text("\n".join(report_parts), encoding="utf-8")
    pd.DataFrame(coefficient_rows).to_csv(coef_path, index=False)
    pd.DataFrame(diagnostic_rows).to_csv(diagnostics_path, index=False)

    print("Revised fixed-effects models completed.")
    print("\nKey interaction estimates:")
    print(pd.DataFrame(coefficient_rows).to_string(index=False))
    print("\nDesign diagnostics:")
    print(pd.DataFrame(diagnostic_rows).to_string(index=False))
    print("\nSaved:")
    print(report_path)
    print(coef_path)
    print(diagnostics_path)


if __name__ == "__main__":
    main()
