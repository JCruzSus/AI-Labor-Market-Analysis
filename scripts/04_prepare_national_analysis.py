
"""
Prepare a national-only occupational panel and validate growth outcomes.

Input:
    data/processed/acs_occupation_growth_panel.csv

Outputs:
    data/processed/national_occupation_panel.csv
    data/processed/national_occupation_outcomes.csv
    data/processed/group_employment_index.csv
    data/processed/group_real_earnings_index.csv
    data/processed/pre_post_growth.csv
    data/processed/national_data_quality_report.csv
    data/processed/national_data_quality_summary.txt

Run from the project root:
    py -3.11 scripts/04_prepare_national_analysis.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

INPUT = Path("data/processed/acs_occupation_growth_panel.csv")
OUT = Path("data/processed")

EXPECTED_YEARS = [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]
EXPOSURE_ORDER = [
    "Lowest exposure", "Lower-middle", "Upper-middle", "Highest exposure"
]
STEM_ORDER = ["STEM", "STEM-related", "Non-STEM"]


def safe_cagr(start, end, years):
    """Compound annual growth rate in percent, requiring positive endpoints."""
    if pd.isna(start) or pd.isna(end) or pd.isna(years):
        return np.nan
    if start <= 0 or end <= 0 or years <= 0:
        return np.nan
    return ((end / start) ** (1 / years) - 1) * 100


def load_national_panel():
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Missing {INPUT}. Run scripts/02_build_growth_panel.py first."
        )

    df = pd.read_csv(
        INPUT,
        dtype={"census_occ_code": "string"},
        low_memory=False,
    )

    required = [
        "year", "geo_type", "geo_id", "census_occ_code",
        "canonical_occupation_title", "employment",
        "median_earnings_year_dollars", "real_median_earnings_2025",
        "stem_category", "ai_exposure_score",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise RuntimeError(f"Input panel is missing columns: {missing}")

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    for col in [
        "employment", "median_earnings_year_dollars",
        "real_median_earnings_2025", "ai_exposure_score",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # The previous panel contains national and state rows. The audit showed
    # the detailed ACS outcomes are populated in the national rows. Do not
    # fill suppressed state observations or combine unlike geographies.
    national = df[
        df["geo_type"].astype(str).str.strip().str.lower().eq("national")
        | df["geo_id"].astype(str).str.strip().str.upper().eq("US")
    ].copy()

    if national.empty:
        raise RuntimeError(
            "No national rows identified. Expected geo_type='national' or geo_id='US'."
        )

    national["geo_id"] = "US"
    national = national[national["year"].isin(EXPECTED_YEARS)].copy()
    national["year"] = national["year"].astype(int)
    national["census_occ_code"] = national["census_occ_code"].astype("string").str.strip()

    key = ["year", "census_occ_code"]
    duplicates = national.duplicated(key, keep=False)
    if duplicates.any():
        example = national.loc[duplicates, key].head(10).to_dict("records")
        raise RuntimeError(
            "National panel has duplicate year/occupation keys. "
            f"Examples: {example}"
        )

    national = national.sort_values(["census_occ_code", "year"]).reset_index(drop=True)
    return national


def add_exposure_groups(df):
    """Create four occupation-level exposure groups without changing STEM labels."""
    occ_scores = (
        df[["census_occ_code", "ai_exposure_score"]]
        .dropna(subset=["ai_exposure_score"])
        .drop_duplicates("census_occ_code")
        .sort_values(["ai_exposure_score", "census_occ_code"])
        .copy()
    )

    if occ_scores["census_occ_code"].duplicated().any():
        raise RuntimeError("An occupation has multiple AI exposure scores.")

    # Rank first so tied values can still be assigned reproducibly to quantiles.
    occ_scores["exposure_group"] = pd.qcut(
        occ_scores["ai_exposure_score"].rank(method="first"),
        q=4,
        labels=EXPOSURE_ORDER,
    )

    df = df.drop(columns=["exposure_group", "ai_exposure_group"], errors="ignore")
    df = df.merge(
        occ_scores[["census_occ_code", "exposure_group"]],
        on="census_occ_code",
        how="left",
        validate="many_to_one",
    )
    df["ai_exposure_group"] = df["exposure_group"]
    return df


def add_growth_outcomes(df):
    """Recalculate national-only annualized and baseline growth measures."""
    df = df.sort_values(["census_occ_code", "year"]).copy()
    by_occ = df.groupby("census_occ_code", sort=False)

    df["previous_year"] = by_occ["year"].shift(1)
    df["interval_years"] = df["year"] - df["previous_year"]
    df["employment_lag"] = by_occ["employment"].shift(1)
    df["real_earnings_lag"] = by_occ["real_median_earnings_2025"].shift(1)

    df["employment_growth_annualized_pct"] = [
        safe_cagr(start, end, gap)
        for start, end, gap in zip(
            df["employment_lag"], df["employment"], df["interval_years"]
        )
    ]
    df["real_earnings_growth_annualized_pct"] = [
        safe_cagr(start, end, gap)
        for start, end, gap in zip(
            df["real_earnings_lag"],
            df["real_median_earnings_2025"],
            df["interval_years"],
        )
    ]

    df["employment_growth_yoy_pct"] = df[
        "employment_growth_annualized_pct"
    ].where(df["interval_years"].eq(1))
    df["real_earnings_growth_yoy_pct"] = df[
        "real_earnings_growth_annualized_pct"
    ].where(df["interval_years"].eq(1))

    # Add endpoint values for each occupation.
    endpoints = {}
    for year in EXPECTED_YEARS:
        suffix = str(year)
        snapshot = df.loc[
            df["year"].eq(year),
            [
                "census_occ_code", "employment",
                "real_median_earnings_2025",
            ],
        ].drop_duplicates("census_occ_code")
        snapshot = snapshot.rename(
            columns={
                "employment": f"employment_{suffix}",
                "real_median_earnings_2025": f"real_earnings_{suffix}",
            }
        )
        endpoints[year] = snapshot

    outcomes = (
        df[
            [
                "census_occ_code", "canonical_occupation_title",
                "stem_category", "ai_exposure_score", "exposure_group",
            ]
        ]
        .drop_duplicates("census_occ_code")
        .copy()
    )
    for snapshot in endpoints.values():
        outcomes = outcomes.merge(
            snapshot, on="census_occ_code", how="left", validate="one_to_one"
        )

    outcomes["employment_growth_2015_2025_pct"] = [
        (end / start - 1) * 100 if pd.notna(start) and pd.notna(end) and start > 0 else np.nan
        for start, end in zip(outcomes["employment_2015"], outcomes["employment_2025"])
    ]
    outcomes["real_earnings_growth_2015_2025_pct"] = [
        (end / start - 1) * 100 if pd.notna(start) and pd.notna(end) and start > 0 else np.nan
        for start, end in zip(outcomes["real_earnings_2015"], outcomes["real_earnings_2025"])
    ]

    outcomes["employment_cagr_2019_2022_pct"] = [
        safe_cagr(start, end, 3)
        for start, end in zip(outcomes["employment_2019"], outcomes["employment_2022"])
    ]
    outcomes["employment_cagr_2022_2025_pct"] = [
        safe_cagr(start, end, 3)
        for start, end in zip(outcomes["employment_2022"], outcomes["employment_2025"])
    ]
    outcomes["real_earnings_cagr_2019_2022_pct"] = [
        safe_cagr(start, end, 3)
        for start, end in zip(outcomes["real_earnings_2019"], outcomes["real_earnings_2022"])
    ]
    outcomes["real_earnings_cagr_2022_2025_pct"] = [
        safe_cagr(start, end, 3)
        for start, end in zip(outcomes["real_earnings_2022"], outcomes["real_earnings_2025"])
    ]

    return df, outcomes


def build_balanced_group_indices(df):
    """Build consistent-composition employment and earnings indices by STEM × AI exposure."""
    complete_years = set(EXPECTED_YEARS)
    employment_complete = (
        df.loc[df["employment"].notna()]
        .groupby("census_occ_code")["year"]
        .agg(lambda values: set(values.astype(int)))
    )
    earnings_complete = (
        df.loc[df["real_median_earnings_2025"].notna()]
        .groupby("census_occ_code")["year"]
        .agg(lambda values: set(values.astype(int)))
    )

    employment_codes = {
        code for code, years in employment_complete.items()
        if complete_years.issubset(years)
    }
    earnings_codes = {
        code for code, years in earnings_complete.items()
        if complete_years.issubset(years)
    }

    # Employment index: group employment totals from a fixed occupation cohort.
    e = df[
        df["census_occ_code"].isin(employment_codes)
        & df["employment"].notna()
        & df["stem_category"].notna()
        & df["exposure_group"].notna()
    ].copy()

    e_group = (
        e.groupby(
            ["year", "stem_category", "exposure_group"],
            observed=True,
            as_index=False,
        )
        .agg(
            employment_total=("employment", "sum"),
            occupation_count=("census_occ_code", "nunique"),
        )
    )
    e_base = (
        e_group[e_group["year"].eq(2015)][
            ["stem_category", "exposure_group", "employment_total"]
        ]
        .rename(columns={"employment_total": "employment_2015_group"})
    )
    e_group = e_group.merge(
        e_base,
        on=["stem_category", "exposure_group"],
        how="left",
        validate="many_to_one",
    )
    e_group["employment_index_2015_100"] = (
        e_group["employment_total"] / e_group["employment_2015_group"] * 100
    )

    # Also create a true all-occupation aggregate for the default dashboard view.
    # Sum employment and baseline totals across STEM classes before indexing.
    e_all = (
        e_group.groupby(
            ["year", "exposure_group"],
            observed=True,
            as_index=False,
        )
        .agg(
            employment_total=("employment_total", "sum"),
            employment_2015_group=("employment_2015_group", "sum"),
            occupation_count=("occupation_count", "sum"),
        )
    )
    e_all["stem_category"] = "All occupations"
    e_all["employment_index_2015_100"] = (
        e_all["employment_total"] / e_all["employment_2015_group"] * 100
    )
    e_group = pd.concat([e_group, e_all], ignore_index=True)

    # Earnings index: take each occupation's own real median-earnings index,
    # then use the median across occupations. Do not sum occupation medians.
    w = df[
        df["census_occ_code"].isin(earnings_codes)
        & df["real_median_earnings_2025"].notna()
        & df["stem_category"].notna()
        & df["exposure_group"].notna()
    ].copy()

    w_base = (
        w[w["year"].eq(2015)][
            ["census_occ_code", "real_median_earnings_2025"]
        ]
        .rename(columns={"real_median_earnings_2025": "real_earnings_2015"})
    )
    w = w.merge(
        w_base,
        on="census_occ_code",
        how="inner",
        validate="many_to_one",
    )
    w = w[w["real_earnings_2015"].gt(0)].copy()
    w["real_earnings_index_2015_100"] = (
        w["real_median_earnings_2025"] / w["real_earnings_2015"] * 100
    )

    w_group = (
        w.groupby(
            ["year", "stem_category", "exposure_group"],
            observed=True,
            as_index=False,
        )
        .agg(
            median_occupation_earnings_index=("real_earnings_index_2015_100", "median"),
            occupation_count=("census_occ_code", "nunique"),
        )
    )

    # Median the occupation-level earnings indices across all STEM classes
    # for a proper "All occupations" view (not an average of class medians).
    w_all = (
        w.groupby(
            ["year", "exposure_group"],
            observed=True,
            as_index=False,
        )
        .agg(
            median_occupation_earnings_index=("real_earnings_index_2015_100", "median"),
            occupation_count=("census_occ_code", "nunique"),
        )
    )
    w_all["stem_category"] = "All occupations"
    w_group = pd.concat([w_group, w_all], ignore_index=True)

    return e_group, w_group, employment_codes, earnings_codes


def make_quality_reports(df, outcomes, employment_codes, earnings_codes):
    rows = []
    for year in EXPECTED_YEARS:
        sample = df[df["year"].eq(year)]
        rows.append({
            "year": year,
            "national_occupation_rows": len(sample),
            "distinct_occupations": sample["census_occ_code"].nunique(),
            "employment_nonmissing": sample["employment"].notna().sum(),
            "real_earnings_nonmissing": sample["real_median_earnings_2025"].notna().sum(),
            "with_stem_classification": sample["stem_category"].notna().sum(),
            "with_ai_exposure": sample["ai_exposure_score"].notna().sum(),
            "with_exposure_group": sample["exposure_group"].notna().sum(),
        })

    report = pd.DataFrame(rows)
    report.to_csv(OUT / "national_data_quality_report.csv", index=False)

    # Check for occupation coverage in STEM/AI groups, not just row counts.
    group_coverage = (
        df.drop_duplicates(["year", "census_occ_code"])
        .groupby(["year", "stem_category", "exposure_group"], observed=False)
        .agg(
            occupations=("census_occ_code", "nunique"),
            occupations_with_employment=("employment", lambda s: int(s.notna().sum())),
            occupations_with_real_earnings=("real_median_earnings_2025", lambda s: int(s.notna().sum())),
        )
        .reset_index()
    )
    group_coverage.to_csv(OUT / "national_group_coverage.csv", index=False)

    lines = [
        "NATIONAL-ONLY ACS DATA QUALITY REPORT",
        "=" * 50,
        f"National observations: {len(df):,}",
        f"Unique occupations: {df['census_occ_code'].nunique():,}",
        f"Balanced employment cohort (all 10 ACS years): {len(employment_codes):,}",
        f"Balanced earnings cohort (all 10 ACS years): {len(earnings_codes):,}",
        f"Occupations with 2015 baseline: {outcomes['employment_2015'].notna().sum():,}",
        f"Occupations with 2025 employment: {outcomes['employment_2025'].notna().sum():,}",
        f"Occupations with 2015-2025 employment growth: {outcomes['employment_growth_2015_2025_pct'].notna().sum():,}",
        f"Occupations with 2015-2025 real earnings growth: {outcomes['real_earnings_growth_2015_2025_pct'].notna().sum():,}",
        "",
        "YEAR COVERAGE",
        report.to_string(index=False),
        "",
        "NOTE: 2020 is unavailable in standard ACS 1-Year estimates. The 2019-2021 change is an annualized two-year rate, not strict YOY growth.",
        "NOTE: Employment is full-time, year-round employment by occupation (B24124), not all employed persons.",
        "NOTE: Wage measure is median earnings for full-time, year-round workers, restated to 2025 dollars.",
        "NOTE: Balanced group indices use the same occupations in every observed year to reduce composition effects.",
    ]
    (OUT / "national_data_quality_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading and filtering national ACS observations...")
    df = load_national_panel()
    print(f"National rows: {len(df):,}")
    print(f"Occupations: {df['census_occ_code'].nunique():,}")

    df = add_exposure_groups(df)
    df, outcomes = add_growth_outcomes(df)
    employment_index, earnings_index, employment_codes, earnings_codes = (
        build_balanced_group_indices(df)
    )

    df.to_csv(OUT / "national_occupation_panel.csv", index=False)
    outcomes.to_csv(OUT / "national_occupation_outcomes.csv", index=False)
    employment_index.to_csv(OUT / "group_employment_index.csv", index=False)
    earnings_index.to_csv(OUT / "group_real_earnings_index.csv", index=False)

    # Long-format before/after table, using equal three-year endpoint windows.
    prepost = outcomes[
        [
            "census_occ_code", "canonical_occupation_title",
            "stem_category", "ai_exposure_score", "exposure_group",
            "employment_cagr_2019_2022_pct",
            "employment_cagr_2022_2025_pct",
            "real_earnings_cagr_2019_2022_pct",
            "real_earnings_cagr_2022_2025_pct",
        ]
    ].copy()

    prepost.to_csv(OUT / "pre_post_growth.csv", index=False)

    make_quality_reports(
        df, outcomes, employment_codes, earnings_codes
    )

    print("\nNational analysis panel prepared.")
    print(f"Balanced employment occupations: {len(employment_codes):,}")
    print(f"Balanced earnings occupations: {len(earnings_codes):,}")
    print(
        "2015-2025 employment growth occupations:",
        int(outcomes["employment_growth_2015_2025_pct"].notna().sum()),
    )
    print(
        "2015-2025 real earnings growth occupations:",
        int(outcomes["real_earnings_growth_2015_2025_pct"].notna().sum()),
    )
    print("\nGenerated files in data/processed:")
    for filename in [
        "national_occupation_panel.csv",
        "national_occupation_outcomes.csv",
        "group_employment_index.csv",
        "group_real_earnings_index.csv",
        "pre_post_growth.csv",
        "national_data_quality_report.csv",
        "national_group_coverage.csv",
        "national_data_quality_summary.txt",
    ]:
        print(f"  {filename}")


if __name__ == "__main__":
    main()
