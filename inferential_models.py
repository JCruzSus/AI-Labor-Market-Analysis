
"""
Exploratory national occupation fixed-effects regressions.

Run after scripts/04_prepare_national_analysis.py:
    py -3.11 inferential_models.py

Outcomes:
- Annualized full-time, year-round employment growth (%)
- Annualized real median earnings growth (%)

Main terms:
- AI exposure score × post-ChatGPT period (2023-2025)
- STEM category × post-ChatGPT period

Controls:
- Occupation fixed effects
- Year fixed effects

Standard errors are clustered by occupation. The analysis is observational,
not a causal difference-in-differences design.
"""

from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf

PANEL_FILE = Path("data/processed/national_occupation_panel.csv")
RESULTS = Path("results")


def main():
    if not PANEL_FILE.exists():
        raise FileNotFoundError(
            "Run py -3.11 scripts/04_prepare_national_analysis.py first."
        )

    df = pd.read_csv(
        PANEL_FILE,
        dtype={"census_occ_code": "string"},
        low_memory=False,
    )

    numeric = [
        "year", "ai_exposure_score",
        "employment_growth_annualized_pct",
        "real_earnings_growth_annualized_pct",
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[
        df["year"].between(2016, 2025)
        & df["stem_category"].notna()
        & df["ai_exposure_score"].notna()
    ].copy()
    df["post_chatgpt"] = (df["year"] >= 2023).astype(int)

    # To avoid treating the 2019-2021 two-year CAGR as a one-year observation,
    # this primary fixed-effects analysis uses strict consecutive-year growth.
    # The 2021 interval is excluded; other years must have interval_years=1.
    df["interval_years"] = pd.to_numeric(df["interval_years"], errors="coerce")
    df = df[df["interval_years"].eq(1)].copy()

    fixed_effects = (
        "C(census_occ_code) + C(year) "
        "+ ai_exposure_score:post_chatgpt "
        "+ C(stem_category):post_chatgpt"
    )

    outputs = [
        "NATIONAL OCCUPATION FIXED-EFFECTS ANALYSIS",
        "=" * 55,
        "Geography: United States national ACS observations only.",
        "Outcomes: strict one-year employment and real earnings growth (%).",
        "2021 is excluded because its prior available ACS year is 2019.",
        "Pre period: 2016-2022; post period: 2023-2025.",
        "Occupation and year fixed effects included.",
        "Standard errors clustered by occupation code.",
        "Interpretation: conditional associations, not causal effects.",
        "ACS margins of error are not fully propagated into these regressions.",
    ]

    model_summaries = []
    for outcome in [
        "employment_growth_yoy_pct",
        "real_earnings_growth_yoy_pct",
    ]:
        sample = df.dropna(subset=[outcome]).copy()
        if len(sample) < 100:
            outputs.append(f"\n\n{outcome}: insufficient observations ({len(sample)}).")
            continue

        formula = f"{outcome} ~ {fixed_effects}"
        fit = smf.ols(formula, data=sample).fit(
            cov_type="cluster",
            cov_kwds={"groups": sample["census_occ_code"]},
        )

        outputs.append(
            f"\n\n===== {outcome} =====\n"
            f"N={int(fit.nobs):,}; occupations={sample['census_occ_code'].nunique():,}; "
            f"years={sorted(sample['year'].unique().tolist())}\n\n{fit.summary()}"
        )

        for term in fit.params.index:
            if "post_chatgpt" in term:
                model_summaries.append({
                    "outcome": outcome,
                    "term": term,
                    "coefficient": fit.params[term],
                    "standard_error": fit.bse[term],
                    "p_value": fit.pvalues[term],
                    "confidence_interval_low": fit.conf_int().loc[term, 0],
                    "confidence_interval_high": fit.conf_int().loc[term, 1],
                    "n_observations": int(fit.nobs),
                    "n_occupations": sample["census_occ_code"].nunique(),
                })

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "national_fixed_effects_regressions.txt").write_text(
        "\n".join(outputs), encoding="utf-8"
    )
    pd.DataFrame(model_summaries).to_csv(
        RESULTS / "national_fixed_effects_key_coefficients.csv",
        index=False,
    )

    print("Fixed-effects models finished.")
    print(f"Saved: {RESULTS / 'national_fixed_effects_regressions.txt'}")
    print(f"Saved: {RESULTS / 'national_fixed_effects_key_coefficients.csv'}")
    print(
        "Use coefficient p-values and confidence intervals to discuss "
        "statistical evidence. Permutation/SHAP importance is not significance."
    )


if __name__ == "__main__":
    main()
