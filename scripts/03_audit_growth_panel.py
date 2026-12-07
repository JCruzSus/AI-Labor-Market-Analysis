
"""
Audit the harmonized ACS occupation growth panel before analysis.

Run from the project root:
    py -3.11 scripts/03_audit_growth_panel.py

Reads:
    data/processed/acs_occupation_growth_panel.csv

Writes:
    data/processed/audit_by_year.csv
    data/processed/audit_stem_exposure_by_year.csv
    data/processed/key_stem_occupation_audit.csv
    data/processed/audit_summary.txt

This script does not alter the panel or recalculate outcomes.
"""

from pathlib import Path
import re
import pandas as pd

PANEL_FILE = Path("data/processed/acs_occupation_growth_panel.csv")
OUT = Path("data/processed")

KEY_OCCUPATION_PATTERNS = {
    "Computer and information research scientists": r"computer and information research scientists",
    "Computer systems analysts": r"computer systems analysts",
    "Information security analysts": r"information security analysts",
    "Computer programmers": r"computer programmers",
    "Software developers": r"software developers",
    "Data scientists": r"data scientists",
    "Mathematicians": r"mathematicians",
    "Statisticians": r"statisticians",
    "Computer network architects": r"computer network architects",
    "Computer occupations, all other": r"computer occupations, all other",
    "Database administrators": r"database administrators",
    "Computer support specialists": r"computer support specialists",
    "Computer hardware engineers": r"computer hardware engineers",
    "Electrical engineers": r"electrical engineers",
    "Mechanical engineers": r"mechanical engineers",
    "Civil engineers": r"civil engineers",
    "Aerospace engineers": r"aerospace engineers",
}


def main():
    if not PANEL_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {PANEL_FILE}. Run scripts/02_build_growth_panel.py first."
        )

    df = pd.read_csv(PANEL_FILE, low_memory=False)
    OUT.mkdir(parents=True, exist_ok=True)

    required = [
        "year", "geo_type", "geo_id", "census_occ_code",
        "canonical_occupation_title", "employment",
        "median_earnings_year_dollars", "real_median_earnings_2025",
        "stem_category", "ai_exposure_score", "ai_exposure_group",
        "employment_2015", "employment_2019",
        "employment_growth_annualized_pct",
        "real_earnings_growth_annualized_pct",
        "employment_growth_yoy_pct",
        "real_earnings_growth_yoy_pct",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise RuntimeError(f"Panel is missing expected columns: {missing}")

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    numeric_columns = [
        "employment", "median_earnings_year_dollars",
        "real_median_earnings_2025", "ai_exposure_score",
        "employment_2015", "employment_2019",
        "employment_growth_annualized_pct",
        "real_earnings_growth_annualized_pct",
        "employment_growth_yoy_pct",
        "real_earnings_growth_yoy_pct",
        "growth_interval_years",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    years = sorted(df["year"].dropna().astype(int).unique())
    print(f"Panel rows: {len(df):,}")
    print(f"Years: {years}")
    print(f"Unique harmonized occupation codes: {df['census_occ_code'].nunique():,}")
    print(f"Geographies: {df['geo_id'].nunique():,}")

    # Detailed year-level data quality, including distinct occupation counts.
    year_rows = []
    for year, group in df.groupby("year", dropna=True):
        year_rows.append({
            "year": int(year),
            "rows": len(group),
            "distinct_occupations": group["census_occ_code"].nunique(),
            "states_and_national_geographies": group["geo_id"].nunique(),
            "valid_employment_rows": group["employment"].notna().sum(),
            "valid_nominal_earnings_rows": group["median_earnings_year_dollars"].notna().sum(),
            "valid_real_earnings_rows": group["real_median_earnings_2025"].notna().sum(),
            "rows_with_stem_classification": group["stem_category"].notna().sum(),
            "distinct_occupations_with_stem_classification":
                group.loc[group["stem_category"].notna(), "census_occ_code"].nunique(),
            "rows_with_ai_exposure": group["ai_exposure_score"].notna().sum(),
            "distinct_occupations_with_ai_exposure":
                group.loc[group["ai_exposure_score"].notna(), "census_occ_code"].nunique(),
            "distinct_STEM_occupations":
                group.loc[group["stem_category"].eq("STEM"), "census_occ_code"].nunique(),
            "distinct_STEM_related_occupations":
                group.loc[group["stem_category"].eq("STEM-related"), "census_occ_code"].nunique(),
            "distinct_non_STEM_occupations":
                group.loc[group["stem_category"].eq("Non-STEM"), "census_occ_code"].nunique(),
            "rows_with_2015_baseline": group["employment_2015"].notna().sum(),
            "rows_with_2019_baseline": group["employment_2019"].notna().sum(),
            "rows_with_annualized_employment_growth":
                group["employment_growth_annualized_pct"].notna().sum(),
            "rows_with_strict_yoy_employment_growth":
                group["employment_growth_yoy_pct"].notna().sum(),
        })

    by_year = pd.DataFrame(year_rows).sort_values("year")
    by_year.to_csv(OUT / "audit_by_year.csv", index=False)

    # Occupation group coverage by year. This shows whether AI exposure is
    # disproportionately missing for STEM occupations.
    group_rows = []
    for (year, stem_group), group in df.groupby(
        ["year", "stem_category"], dropna=False
    ):
        group_rows.append({
            "year": int(year),
            "stem_category": stem_group if pd.notna(stem_group) else "Missing STEM category",
            "rows": len(group),
            "distinct_occupations": group["census_occ_code"].nunique(),
            "distinct_occupations_with_ai_exposure":
                group.loc[group["ai_exposure_score"].notna(), "census_occ_code"].nunique(),
            "rows_with_ai_exposure": group["ai_exposure_score"].notna().sum(),
            "distinct_occupations_without_ai_exposure":
                group.loc[group["ai_exposure_score"].isna(), "census_occ_code"].nunique(),
        })

    by_group = pd.DataFrame(group_rows).sort_values(["year", "stem_category"])
    by_group.to_csv(OUT / "audit_stem_exposure_by_year.csv", index=False)

    # Check the actual 2015 and 2019 baselines, including 2015 observed data.
    baseline_rows = []
    for year in [2015, 2019, 2021, 2025]:
        sample = df[df["year"].eq(year)]
        baseline_rows.append({
            "year": year,
            "rows": len(sample),
            "employment_nonmissing": sample["employment"].notna().sum(),
            "employment_2015_nonmissing": sample["employment_2015"].notna().sum(),
            "employment_2019_nonmissing": sample["employment_2019"].notna().sum(),
            "real_earnings_nonmissing": sample["real_median_earnings_2025"].notna().sum(),
            "distinct_occupation_codes": sample["census_occ_code"].nunique(),
            "distinct_geographies": sample["geo_id"].nunique(),
        })
    pd.DataFrame(baseline_rows).to_csv(
        OUT / "audit_baseline_coverage.csv", index=False
    )

    # Make sure one row represents exactly one geo-year-occupation.
    key_columns = ["year", "geo_type", "geo_id", "census_occ_code"]
    duplicated_keys = df.duplicated(key_columns, keep=False)
    duplicate_summary = {
        "duplicate_rows_on_geo_year_occupation_key": int(duplicated_keys.sum()),
        "duplicate_key_groups": int(
            df.loc[duplicated_keys, key_columns].drop_duplicates().shape[0]
        ),
    }

    # Confirm selected STEM occupations and whether they have exposure scores.
    occupation_audit = []
    title_series = df["canonical_occupation_title"].fillna("").astype(str)
    for label, pattern in KEY_OCCUPATION_PATTERNS.items():
        mask = title_series.str.contains(pattern, case=False, regex=True, na=False)
        subset = df.loc[mask].copy()
        if subset.empty:
            occupation_audit.append({
                "occupation_search": label,
                "found": False,
                "canonical_title": "",
                "occupation_code": "",
                "stem_category": "",
                "ai_exposure_score": None,
                "years_present": "",
                "geographies_present": 0,
                "employment_nonmissing_rows": 0,
            })
            continue

        unique_occ = subset[
            [
                "canonical_occupation_title", "census_occ_code",
                "stem_category", "ai_exposure_score",
            ]
        ].drop_duplicates()

        for row in unique_occ.itertuples(index=False):
            occ_rows = subset[
                subset["census_occ_code"].astype(str) == str(row.census_occ_code)
            ]
            occupation_audit.append({
                "occupation_search": label,
                "found": True,
                "canonical_title": row.canonical_occupation_title,
                "occupation_code": row.census_occ_code,
                "stem_category": row.stem_category,
                "ai_exposure_score": row.ai_exposure_score,
                "years_present": ",".join(
                    map(str, sorted(occ_rows["year"].dropna().astype(int).unique()))
                ),
                "geographies_present": occ_rows["geo_id"].nunique(),
                "employment_nonmissing_rows": occ_rows["employment"].notna().sum(),
            })

    occupation_audit_df = pd.DataFrame(occupation_audit)
    occupation_audit_df.to_csv(
        OUT / "key_stem_occupation_audit.csv", index=False
    )

    # Compact plain-text summary to share in chat.
    lines = [
        "AI LABOR MARKET PANEL QUALITY AUDIT",
        "=" * 45,
        f"Total rows: {len(df):,}",
        f"Years: {years}",
        f"Unique occupations: {df['census_occ_code'].nunique():,}",
        f"Geographies: {df['geo_id'].nunique():,}",
        "",
        "BASELINE CHECKS:",
    ]
    for row in baseline_rows:
        lines.append(
            f"{row['year']}: employment available {row['employment_nonmissing']:,}/"
            f"{row['rows']:,}; 2015 baseline {row['employment_2015_nonmissing']:,}; "
            f"2019 baseline {row['employment_2019_nonmissing']:,}"
        )
    lines.extend([
        "",
        "DUPLICATE CHECK:",
        f"Duplicate panel rows on geo-year-occupation key: "
        f"{duplicate_summary['duplicate_rows_on_geo_year_occupation_key']:,}",
        f"Duplicate key groups: {duplicate_summary['duplicate_key_groups']:,}",
        "",
        "KEY STEM OCCUPATIONS:",
    ])
    for row in occupation_audit:
        lines.append(
            f"{row['occupation_search']}: found={row['found']}, "
            f"title={row['canonical_title']}, STEM={row['stem_category']}, "
            f"AI exposure={row['ai_exposure_score']}, years={row['years_present']}"
        )

    summary_path = OUT / "audit_summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    print("\nAUDIT COMPLETE")
    print(by_year.to_string(index=False))
    print("\nKey STEM occupation checks:")
    print(occupation_audit_df.to_string(index=False))
    print("\nGenerated:")
    for name in [
        "audit_by_year.csv",
        "audit_stem_exposure_by_year.csv",
        "audit_baseline_coverage.csv",
        "key_stem_occupation_audit.csv",
        "audit_summary.txt",
    ]:
        print(f"  {OUT / name}")


if __name__ == "__main__":
    main()
