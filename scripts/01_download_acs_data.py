
"""
Download annual ACS 1-Year full-time, year-round occupation employment and earnings estimates.

Years: 2015-2019 and 2021-2025.
2020 is intentionally omitted because the Census Bureau did not release
standard 2020 ACS 1-Year estimates.

Requires a free Census API key:
https://api.census.gov/data/key_signup.html

Set it in the terminal before running:
  Windows PowerShell: $env:CENSUS_API_KEY="YOUR_KEY"
  macOS/Linux:        export CENSUS_API_KEY="YOUR_KEY"

Run from the project root:
  python scripts/01_download_acs_data.py
"""

from pathlib import Path
import os
import re
import time

import pandas as pd
import requests

YEARS = [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]
TABLES = ["B24124", "B24121"]
API_ROOT = "https://api.census.gov/data"
OUTPUT = Path("data/raw/acs_occupation_long.csv")
API_KEY = os.getenv("CENSUS_API_KEY", "").strip()

FIPS_TO_ABBR = {
    "01":"AL","02":"AK","04":"AZ","05":"AR","06":"CA","08":"CO","09":"CT",
    "10":"DE","11":"DC","12":"FL","13":"GA","15":"HI","16":"ID","17":"IL",
    "18":"IN","19":"IA","20":"KS","21":"KY","22":"LA","23":"ME","24":"MD",
    "25":"MA","26":"MI","27":"MN","28":"MS","29":"MO","30":"MT","31":"NE",
    "32":"NV","33":"NH","34":"NJ","35":"NM","36":"NY","37":"NC","38":"ND",
    "39":"OH","40":"OK","41":"OR","42":"PA","44":"RI","45":"SC","46":"SD",
    "47":"TN","48":"TX","49":"UT","50":"VT","51":"VA","53":"WA","54":"WV",
    "55":"WI","56":"WY",
}

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "AI-Labor-Market-Student-Research/2.0"})


def census_payload_to_frame(payload, source_label):
    """
    Convert a Census API [header, rows...] response to a DataFrame.

    Census group() responses can contain repeated header names (notably NAME
    when NAME is also requested explicitly). Pandas returns a DataFrame with
    duplicate column labels in that case. Selecting a duplicated label returns
    a 2-D DataFrame, which causes DataFrame.melt() to fail with:
    "Per-column arrays must each be 1-dimensional".

    Keep the first copy of each column and report the duplicate headers.
    """
    if not isinstance(payload, list) or len(payload) < 2:
        raise RuntimeError(
            f"Unexpected Census API response for {source_label}: "
            f"{str(payload)[:500]}"
        )

    headers = list(payload[0])
    frame = pd.DataFrame(payload[1:], columns=headers)

    duplicated = frame.columns[frame.columns.duplicated(keep="first")].unique().tolist()
    if duplicated:
        print(
            f"  Note: removed duplicate Census response headers in "
            f"{source_label}: {duplicated}"
        )
        frame = frame.loc[:, ~frame.columns.duplicated(keep="first")].copy()

    return frame


def get_json(url, params=None, attempts=4):
    """Call the Census API with retry handling."""
    params = dict(params or {})
    params["key"] = API_KEY

    last_error = None
    for attempt in range(attempts):
        try:
            response = SESSION.get(url, params=params, timeout=180)
            if response.status_code == 400:
                raise RuntimeError(
                    f"Census API rejected the request: {response.text[:1000]}"
                )
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_error = exc
            if attempt < attempts - 1:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Request failed: {url}\n{last_error}")


def occupation_variables(metadata, table):
    """Find estimate columns and their detailed occupation labels."""
    variables = metadata["variables"]
    pattern = re.compile(rf"^{table}_(\d{{3}})E$")
    found = []

    for variable, details in variables.items():
        match = pattern.match(variable)
        if not match:
            continue
        index = match.group(1)
        if index == "001":
            continue  # total employment / table total
        label = details.get("label", "")
        # Census table labels are hierarchical; the final segment is the occupation.
        title = label.split("!!")[-1].strip().rstrip(":")
        if title:
            found.append((index, variable, title))

    return found


def fetch_wide_table(year, table, geography):
    """Fetch one detailed ACS table for one geography selection."""
    url = f"{API_ROOT}/{year}/acs/acs1"
    payload = get_json(
        url,
        params={"get": f"NAME,group({table})", "for": geography},
    )
    return census_payload_to_frame(payload, f"{year} {table} {geography}")


def tidy_one_table(year, table, geography, geo_type, metadata):
    """Convert a wide Census table to occupation-level rows."""
    wide = fetch_wide_table(year, table, geography)
    geo_col = "state" if geo_type == "state" else "us"

    if geo_col not in wide.columns:
        raise RuntimeError(
            f"Expected geography column {geo_col!r} for {year} {table}. "
            f"Returned columns: {list(wide.columns[-5:])}"
        )

    variables = occupation_variables(metadata, table)
    if not variables:
        raise RuntimeError(f"No occupation estimates found in {year} {table}.")

    # Guard against duplicate labels before any column selection or melt.
    if wide.columns.duplicated().any():
        raise RuntimeError(
            f"Duplicate column labels remain in {year} {table}: "
            f"{wide.columns[wide.columns.duplicated()].tolist()}"
        )

    id_vars = ["NAME", geo_col]
    estimate_cols = list(dict.fromkeys(var for _, var, _ in variables))
    moe_cols = list(dict.fromkeys(var[:-1] + "M" for var in estimate_cols))

    missing_moe_cols = [c for c in moe_cols if c not in wide.columns]
    if missing_moe_cols:
        raise RuntimeError(
            f"Missing margins-of-error fields in {year} {table}: "
            f"{missing_moe_cols[:10]}"
        )

    estimates = wide.melt(
        id_vars=id_vars,
        value_vars=estimate_cols,
        var_name="variable",
        value_name="estimate",
    )
    estimates["occupation_index"] = estimates["variable"].str.extract(r"_(\d{3})E$")
    estimates["moe_variable"] = estimates["variable"].str.replace(r"E$", "M", regex=True)

    errors = wide[id_vars + moe_cols].melt(
        id_vars=id_vars,
        var_name="moe_variable",
        value_name="moe",
    )

    result = estimates.merge(
        errors,
        on=id_vars + ["moe_variable"],
        how="left",
        validate="one_to_one",
    )

    title_map = {index: title for index, _, title in variables}
    result["occupation_title"] = result["occupation_index"].map(title_map)
    result["year"] = year
    result["table"] = table
    result["geo_name"] = result["NAME"]

    if geo_type == "state":
        result["geo_id"] = result[geo_col].map(FIPS_TO_ABBR)
        result = result[result["geo_id"].notna()].copy()
    else:
        result["geo_id"] = "US"

    result["geo_type"] = geo_type
    result["estimate"] = pd.to_numeric(result["estimate"], errors="coerce")
    result["moe"] = pd.to_numeric(result["moe"], errors="coerce")

    return result[
        [
            "year", "table", "geo_type", "geo_id", "geo_name",
            "occupation_index", "occupation_title", "estimate", "moe",
        ]
    ]


def fetch_total_ftyr_employment(year, geography, geo_type):
    """Fetch B24124's total full-time, year-round employed population for denominator/QA purposes."""
    url = f"{API_ROOT}/{year}/acs/acs1"
    payload = get_json(
        url,
        params={
            "get": "NAME,B24124_001E,B24124_001M",
            "for": geography,
        },
    )
    wide = census_payload_to_frame(payload, f"{year} B24124 total {geography}")
    geo_col = "state" if geo_type == "state" else "us"

    out = wide[["NAME", geo_col, "B24124_001E", "B24124_001M"]].copy()
    out["year"] = year
    out["geo_type"] = geo_type
    out["geo_id"] = (
        out[geo_col].map(FIPS_TO_ABBR) if geo_type == "state" else "US"
    )
    out = out[out["geo_id"].notna()].copy()
    out["total_ftyr_employment"] = pd.to_numeric(out["B24124_001E"], errors="coerce")
    out["total_ftyr_employment_moe"] = pd.to_numeric(out["B24124_001M"], errors="coerce")
    return out[
        ["year", "geo_type", "geo_id", "total_ftyr_employment", "total_ftyr_employment_moe"]
    ]


def main():
    if not API_KEY:
        raise SystemExit(
            "CENSUS_API_KEY is not set. Request a free key at "
            "https://api.census.gov/data/key_signup.html, then set the "
            "CENSUS_API_KEY environment variable and rerun."
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    all_years = []

    for year in YEARS:
        print(f"\nDownloading ACS 1-Year {year}...")
        year_parts = {}

        for table in TABLES:
            metadata = get_json(
                f"{API_ROOT}/{year}/acs/acs1/groups/{table}.json"
            )
            for geography, geo_type in [
                ("us:1", "national"),
                ("state:*", "state"),
            ]:
                print(f"  {table} — {geo_type}")
                part = tidy_one_table(
                    year, table, geography, geo_type, metadata
                )
                year_parts[(table, geo_type)] = part
                time.sleep(0.2)

        for geo_type in ["national", "state"]:
            employment = year_parts[("B24124", geo_type)].copy()
            earnings = year_parts[("B24121", geo_type)].copy()

            # Table indexes are expected to identify the same detailed
            # occupation in the paired full-time/year-round employment and earnings tables.
            paired = employment.merge(
                earnings[
                    [
                        "year", "geo_type", "geo_id", "occupation_index",
                        "occupation_title", "estimate", "moe",
                    ]
                ].rename(
                    columns={
                        "occupation_title": "earnings_occupation_title",
                        "estimate": "median_earnings_year_dollars",
                        "moe": "earnings_moe",
                    }
                ),
                on=["year", "geo_type", "geo_id", "occupation_index"],
                how="left",
                validate="one_to_one",
            )

            def normalize_title(value):
                value = str(value or "").strip().lower().replace("&", " and ")
                return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value)).strip()

            paired["earnings_title_match"] = (
                paired["occupation_title"].map(normalize_title)
                == paired["earnings_occupation_title"].fillna("").map(normalize_title)
            )
            mismatch_rows = paired.loc[~paired["earnings_title_match"]]
            if not mismatch_rows.empty:
                mismatch_file = OUTPUT.parent / "employment_earnings_title_mismatches.csv"
                mismatch_rows.to_csv(mismatch_file, index=False)
                raise RuntimeError(
                    f"B24124 and B24121 occupation titles did not align for {year} {geo_type}. "
                    f"Wrote mismatches to {mismatch_file}. Do not use mismatched earnings rows."
                )
            paired = paired.rename(
                columns={"estimate": "employment", "moe": "employment_moe"}
            )

            if geo_type == "national":
                totals = fetch_total_ftyr_employment(year, "us:1", "national")
            else:
                totals = fetch_total_ftyr_employment(year, "state:*", "state")

            paired = paired.merge(
                totals,
                on=["year", "geo_type", "geo_id"],
                how="left",
                validate="many_to_one",
            )
            paired = paired.drop(columns=["earnings_occupation_title"])
            all_years.append(paired)
            print(f"  {geo_type}: {len(paired):,} rows")

    final = pd.concat(all_years, ignore_index=True)
    final.to_csv(OUTPUT, index=False)

    print("\nACS download complete.")
    print(f"Saved: {OUTPUT}")
    print(f"Years included: {sorted(final.year.unique().tolist())}")
    print("2020 is intentionally absent from standard ACS 1-Year data.")
    print(f"Rows: {len(final):,}")
    print(f"Occupation labels: {final.occupation_title.nunique():,}")
    mismatches = int((~final.earnings_title_match).sum())
    print(f"Employment/earnings title mismatches: {mismatches:,}")
    if mismatches:
        print("Review rows where earnings_title_match is False before proceeding.")


if __name__ == "__main__":
    main()
