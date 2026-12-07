
"""
Harmonize 2015-2017 Census occupation codes to the 2018 Census system,
then attach STEM classes (read from the official workbook's cell fill colors) and AI exposure scores.

Why the crosswalk matters:
- ACS 2015-2017 used the 2010 Census Occupation Code List.
- ACS 2018 onward uses the 2018 Census Occupation Code List.
- This script uses Census Technical Paper 78 Table F1 direct matches.
- Older occupations without an official direct match are not guessed; they
  remain unmatched and are listed in an audit CSV.

Run from the project root:
    python scripts/02_build_growth_panel.py
"""

from pathlib import Path
import re
import requests
import numpy as np
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed")
RAW_FILE = RAW / "acs_occupation_long.csv"
CROSSWALK_2018_FILE = RAW / "2018_occupation_code_crosswalk.xlsx"
STEM_2018_FILE = RAW / "2018_stem_classification.xlsx"
OCC_2010_FILE = RAW / "2010_occupation_code_crosswalk.xls"
DIRECT_MATCH_FILE = RAW / "2010_to_2018_direct_match.xlsx"
JEI_FILE = RAW / "job_exposure_index.csv"

PANEL_FILE = OUT / "acs_occupation_growth_panel.csv"

URLS = {
    "crosswalk_2018": (
        "https://www2.census.gov/programs-surveys/demo/guidance/"
        "industry-occupation/2018-occupation-code-list-and-crosswalk.xlsx"
    ),
    "stem_2018": (
        "https://www2.census.gov/programs-surveys/demo/guidance/"
        "industry-occupation/2018-census-stem-related-and-non-stem-occupation-code-list.xlsx"
    ),
    "occupation_2010": (
        "https://www2.census.gov/programs-surveys/demo/guidance/"
        "industry-occupation/2010-occ-codes-with-crosswalk-from-2002-2011.xls"
    ),
    "direct_match": (
        "https://www2.census.gov/programs-surveys/demo/tables/"
        "industry-occupation/time-series/tp78/table-f1.xlsx"
    ),
    "jei": "https://www.jobexposureindex.com/downloads/job-exposure-index.csv",
}

# Annual-average U.S. CPI-U, U.S. city average, 1982-84=100.
# Source: BLS annual CPI table. Earnings are restated to constant 2025 dollars.
CPI_U = {
    2015: 237.017, 2016: 240.007, 2017: 245.120, 2018: 251.107,
    2019: 255.657, 2021: 270.970, 2022: 292.655, 2023: 304.702,
    2024: 313.689, 2025: 321.943,
}
CPI_BASE_YEAR = 2025


def normalize_text(value):
    if pd.isna(value):
        return ""
    value = str(value).strip().lower().replace("&", " and ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value)).strip()


def normalize_code(value):
    if pd.isna(value):
        return None
    value = str(value).strip()
    if value.endswith(".0"):
        value = value[:-2]
    digits = re.sub(r"\D", "", value)
    return digits.zfill(4) if digits else None


def normalize_soc(value):
    if pd.isna(value):
        return None
    match = re.search(r"(\d{2}-\d{4})(?:\.\d{2})?", str(value))
    return match.group(1) if match else None


def find_col(columns, required_words, exclude_words=None):
    """Find a column whose normalized header contains all requested words."""
    exclude_words = exclude_words or []
    for column in columns:
        normalized = normalize_text(column)
        if all(word in normalized for word in required_words):
            if not any(word in normalized for word in exclude_words):
                return column
    return None


def download_once(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 1000:
        return path
    print(f"Downloading {url}")
    response = requests.get(
        url, timeout=180, headers={"User-Agent": "AI-Labor-Market-Student-Research/2.0"}
    )
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def workbook_frames(path, max_header=14):
    """Yield each sheet/header candidate; Census workbooks vary in layout."""
    excel = pd.ExcelFile(path)
    for sheet in excel.sheet_names:
        for header in range(max_header + 1):
            try:
                frame = pd.read_excel(
                    excel, sheet_name=sheet, header=header, dtype=str
                )
            except Exception:
                continue
            if not frame.empty:
                yield sheet, header, frame


# ------------------------------------------------------------
# 1. 2018 Census occupation code list and SOC crosswalk
# ------------------------------------------------------------


def parse_2018_crosswalk(frame):
    """
    Parse the 2018 Census Occ Code List sheet.

    The actual Census workbook headings (confirmed from the workbook inspection)
    are:
      - 2018 Census Title
      - 2018 Census Code
      - 2018 SOC Code

    Some introductory rows precede the real header. workbook_frames() tests
    header rows and this function accepts the candidate with these fields.
    """
    columns = list(frame.columns)
    code_col = find_col(columns, ["2018", "census", "code"])
    title_col = find_col(columns, ["2018", "census", "title"])
    soc_col = find_col(columns, ["2018", "soc", "code"])

    if not (code_col and title_col and soc_col):
        return None

    out = frame[[code_col, title_col, soc_col]].copy()
    out.columns = ["raw_census_code", "census_occ_title", "raw_soc_code"]

    # Keep detailed 4-digit Census occupation codes only. The workbook also
    # contains section headers/ranges, which are not individual occupations.
    raw_code = out["raw_census_code"].astype(str).str.strip()
    out = out[raw_code.str.fullmatch(r"\d{4}", na=False)].copy()

    out["census_occ_code"] = out["raw_census_code"].map(normalize_code)
    out["census_occ_title"] = out["census_occ_title"].astype(str).str.strip()
    out["title_norm"] = out["census_occ_title"].map(normalize_text)
    out["soc2018"] = out["raw_soc_code"].map(normalize_soc)

    # Exclude major/minor SOC group totals (for example 15-0000), retaining
    # detailed SOC occupations that can be linked to O*NET occupation scores.
    out = out[
        out["soc2018"].str.fullmatch(r"\d{2}-(?!0000)\d{4}", na=False)
    ].copy()

    out = out.dropna(subset=["census_occ_code", "title_norm", "soc2018"])
    out = out[out["title_norm"].ne("")]
    return out[
        ["census_occ_code", "census_occ_title", "title_norm", "soc2018"]
    ].drop_duplicates()


def load_2018_crosswalk():
    download_once(URLS["crosswalk_2018"], CROSSWALK_2018_FILE)
    for sheet, header, frame in workbook_frames(CROSSWALK_2018_FILE, max_header=12):
        parsed = parse_2018_crosswalk(frame)
        if parsed is not None and len(parsed) > 100:
            print(f"2018 occupation/SOC crosswalk loaded: {sheet}, header={header}, rows={len(parsed)}")
            return parsed
    raise RuntimeError(
        "Could not identify the 2018 Census occupation code, title, and SOC columns "
        "in the official workbook. Inspect data/raw/2018_occupation_code_crosswalk.xlsx."
    )


# ------------------------------------------------------------
# 2. 2010 list and the official 2010-to-2018 direct-match table
# ------------------------------------------------------------


def load_2010_occupation_titles():
    """
    Read 2010 Census titles from the '2010 to 2018 Crosswalk' sheet in the
    same 2018 Census workbook.

    This avoids depending on a second older workbook whose header names differ.
    """
    download_once(URLS["crosswalk_2018"], CROSSWALK_2018_FILE)

    for sheet, header, frame in workbook_frames(CROSSWALK_2018_FILE, max_header=14):
        if "2010 to 2018 crosswalk" not in normalize_text(sheet):
            continue

        columns = list(frame.columns)
        code_col = find_col(columns, ["2010", "census", "code"])
        title_col = find_col(columns, ["2010", "census", "title"])

        if not (code_col and title_col):
            continue

        out = frame[[code_col, title_col]].copy()
        out.columns = ["raw_code_2010", "occupation_title_2010"]

        raw_code = out["raw_code_2010"].astype(str).str.strip()
        out = out[raw_code.str.fullmatch(r"\d{4}", na=False)].copy()

        out["census_occ_code_2010"] = out["raw_code_2010"].map(normalize_code)
        out["occupation_title_2010"] = out["occupation_title_2010"].astype(str).str.strip()
        out["title_norm"] = out["occupation_title_2010"].map(normalize_text)
        out = out.dropna(subset=["census_occ_code_2010", "title_norm"])
        out = out[out["title_norm"].ne("")]

        # A title should identify one old code. Do not guess if it is ambiguous.
        counts = out.groupby("title_norm")["census_occ_code_2010"].nunique()
        ambiguous = set(counts[counts > 1].index)
        out = out[~out["title_norm"].isin(ambiguous)]
        out = out.drop_duplicates("title_norm")

        if len(out) > 100:
            print(
                f"2010 occupation title lookup loaded from {sheet}, "
                f"header row {header}, rows={len(out)}"
            )
            return out[
                ["title_norm", "census_occ_code_2010", "occupation_title_2010"]
            ]

    raise RuntimeError(
        "Could not parse the 2010 Census code/title columns from the "
        "'2010 to 2018 Crosswalk' sheet. Expected headings '2010 Census Code' "
        "and '2010 Census Title'."
    )



def load_2010_to_2018_direct_match():
    """
    Read the official '2010 to 2018 Crosswalk' sheet from the same Census
    workbook and retain only one-to-one direct matches.

    The actual workbook headers include:
      - 2010 Census Code
      - 2018 Census Code

    One-to-many splits and many-to-one consolidations are excluded rather
    than allocating an arbitrary historical occupation code.
    """
    download_once(URLS["crosswalk_2018"], CROSSWALK_2018_FILE)

    for sheet, header, frame in workbook_frames(CROSSWALK_2018_FILE, max_header=14):
        if "2010 to 2018 crosswalk" not in normalize_text(sheet):
            continue

        columns = list(frame.columns)
        old_col = find_col(columns, ["2010", "census", "code"])
        new_col = find_col(columns, ["2018", "census", "code"])

        if not (old_col and new_col):
            continue

        out = frame[[old_col, new_col]].copy()
        out.columns = ["raw_code_2010", "raw_code_2018"]

        old_raw = out["raw_code_2010"].astype(str).str.strip()
        new_raw = out["raw_code_2018"].astype(str).str.strip()
        out = out[
            old_raw.str.fullmatch(r"\d{4}", na=False)
            & new_raw.str.fullmatch(r"\d{4}", na=False)
        ].copy()

        out["census_occ_code_2010"] = out["raw_code_2010"].map(normalize_code)
        out["census_occ_code_2018"] = out["raw_code_2018"].map(normalize_code)
        out = out[
            ["census_occ_code_2010", "census_occ_code_2018"]
        ].dropna().drop_duplicates()

        old_counts = out.groupby("census_occ_code_2010")[
            "census_occ_code_2018"
        ].nunique()
        new_counts = out.groupby("census_occ_code_2018")[
            "census_occ_code_2010"
        ].nunique()

        ambiguous_old = set(old_counts[old_counts > 1].index)
        ambiguous_new = set(new_counts[new_counts > 1].index)

        direct = out[
            ~out["census_occ_code_2010"].isin(ambiguous_old)
            & ~out["census_occ_code_2018"].isin(ambiguous_new)
        ].drop_duplicates("census_occ_code_2010")

        if len(direct) > 50:
            print(
                f"2010-to-2018 direct matches loaded from {sheet}, "
                f"header row {header}: {len(direct)} direct matches; "
                f"{len(ambiguous_old)} split old codes and "
                f"{len(ambiguous_new)} consolidated new codes excluded."
            )
            return direct

    raise RuntimeError(
        "Could not parse the '2010 to 2018 Crosswalk' sheet. Expected "
        "'2010 Census Code' and '2018 Census Code' columns."
    )


# ------------------------------------------------------------
# 3. Official 2018 STEM category and AI-exposure data
# ------------------------------------------------------------

def normalize_stem(value):
    normalized = normalize_text(value)
    if "non stem" in normalized:
        return "Non-STEM"
    if "stem related" in normalized:
        return "STEM-related"
    if normalized == "stem" or normalized.startswith("stem "):
        return "STEM"
    return None



def load_stem_classification():
    """
    Read Census STEM classifications from the fill colors in the official
    2018 Census STEM workbook.

    The workbook does not contain a STEM-category text column. Instead:
      - Green fill (#92D050) = STEM
      - Yellow fill (#FFFF00) = STEM-related
      - Default/no category fill = Non-STEM

    The Census workbook's actual layout is:
      Column B: 2018 Census Title
      Column C: 2018 Census Code
      Column D: 2018 SOC Code

    Only rows with a four-digit occupation code are treated as occupations.
    Section headings and code ranges are ignored.
    """
    from openpyxl import load_workbook

    download_once(URLS["stem_2018"], STEM_2018_FILE)

    workbook = load_workbook(
        STEM_2018_FILE,
        read_only=False,
        data_only=True,
    )
    worksheet = workbook["Sheet1"] if "Sheet1" in workbook.sheetnames else workbook.active

    rows = []
    color_counts = {
        "STEM": 0,
        "STEM-related": 0,
        "Non-STEM": 0,
        "unrecognized": 0,
    }

    # The workbook's title row is row 8; occupation entries start below it.
    for row_number in range(9, worksheet.max_row + 1):
        title = worksheet.cell(row_number, 2).value
        raw_code = worksheet.cell(row_number, 3).value
        soc_code = worksheet.cell(row_number, 4).value

        if raw_code is None:
            continue

        code_text = str(raw_code).strip()
        if not re.fullmatch(r"\d{4}", code_text):
            # Exclude section headers, ranges, footnotes, and blank rows.
            continue

        classification_cell = worksheet.cell(row_number, 3)
        fill = classification_cell.fill
        fg = fill.fgColor

        color_rgb = None
        if fg.type == "rgb" and fg.rgb:
            color_rgb = str(fg.rgb).upper()

        if color_rgb in {"FF92D050", "0092D050"}:
            category = "STEM"
        elif color_rgb in {"FFFFFF00", "00FFFF00"}:
            category = "STEM-related"
        elif fill.fill_type == "solid" and fg.type == "theme" and fg.theme == 0:
            category = "Non-STEM"
        else:
            # Be strict: do not silently classify an unknown fill style.
            color_counts["unrecognized"] += 1
            continue

        code = normalize_code(code_text)
        rows.append({
            "census_occ_code": code,
            "stem_category": category,
            "census_stem_title": str(title).strip() if title is not None else "",
            "census_stem_soc": normalize_soc(soc_code),
            "classification_fill": color_rgb or f"{fg.type}:{getattr(fg, 'theme', '')}",
            "classification_source_row": row_number,
        })
        color_counts[category] += 1

    workbook.close()

    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError(
            "No occupation rows were extracted from the STEM workbook. "
            "Check the workbook columns and fill-color definitions."
        )

    # Each Census occupation code should appear once. Keep ambiguous codes
    # out and write them to an audit file rather than choose a class arbitrarily.
    conflict_counts = result.groupby("census_occ_code")["stem_category"].nunique()
    conflicting_codes = set(conflict_counts[conflict_counts > 1].index)
    if conflicting_codes:
        conflict_file = OUT / "stem_classification_conflicts.csv"
        result[result["census_occ_code"].isin(conflicting_codes)].to_csv(
            conflict_file, index=False
        )
        result = result[~result["census_occ_code"].isin(conflicting_codes)]

    result = result.drop_duplicates("census_occ_code")

    audit_file = OUT / "stem_classification_audit.csv"
    result.to_csv(audit_file, index=False)

    print("Census STEM workbook read using cell fill colors.")
    print("Classification counts:", color_counts)
    print(f"Unique classified occupation codes: {len(result):,}")
    print(f"STEM classification audit saved: {audit_file}")

    return result[
        ["census_occ_code", "stem_category"]
    ]


def load_job_exposure_index():
    if not JEI_FILE.exists() or JEI_FILE.stat().st_size < 1000:
        download_once(URLS["jei"], JEI_FILE)

    jei = pd.read_csv(JEI_FILE)
    required = {"onet_soc_code", "exposure_score"}
    missing = required - set(jei.columns)
    if missing:
        raise RuntimeError(
            f"Job Exposure Index is missing fields {sorted(missing)}. "
            "Inspect the downloaded CSV before proceeding."
        )

    jei["soc2018"] = jei["onet_soc_code"].map(normalize_soc)
    jei["exposure_score"] = pd.to_numeric(jei["exposure_score"], errors="coerce")
    jei["weight"] = (
        pd.to_numeric(jei["us_employment"], errors="coerce")
        .fillna(0).clip(lower=0)
        if "us_employment" in jei.columns else 0
    )
    jei = jei.dropna(subset=["soc2018", "exposure_score"])

    def weighted_average(group):
        weights = group["weight"].to_numpy(dtype=float)
        values = group["exposure_score"].to_numpy(dtype=float)
        score = np.average(values, weights=weights) if weights.sum() > 0 else values.mean()
        return pd.Series({
            "ai_exposure_score": score,
            "matched_onet_rows": len(group),
            "exposure_weight_total": float(weights.sum()),
        })

    scores = jei.groupby("soc2018").apply(weighted_average).reset_index()
    print(f"Job Exposure Index SOC groups: {len(scores):,}")
    return scores


# ------------------------------------------------------------
# 4. Build a year-aware occupation-code harmonization table
# ------------------------------------------------------------

def build_year_occupation_map(raw, crosswalk_2018, titles_2010, direct_2010_2018):
    """Map each ACS year/index/title to the common 2018 Census occupation code."""
    new_titles = (
        crosswalk_2018[["census_occ_code", "census_occ_title", "title_norm"]]
        .drop_duplicates()
    )
    new_counts = new_titles.groupby("title_norm")["census_occ_code"].nunique()
    new_ambiguous = set(new_counts[new_counts > 1].index)
    new_titles = new_titles[~new_titles["title_norm"].isin(new_ambiguous)]
    new_titles = new_titles.drop_duplicates("title_norm")

    old_lookup = titles_2010.set_index("title_norm")["census_occ_code_2010"].to_dict()
    new_lookup = new_titles.set_index("title_norm")["census_occ_code"].to_dict()
    direct_lookup = direct_2010_2018.set_index("census_occ_code_2010")[
        "census_occ_code_2018"
    ].to_dict()

    raw_occ = (
        raw[["year", "occupation_index", "occupation_title"]]
        .drop_duplicates()
        .copy()
    )
    raw_occ["year"] = pd.to_numeric(raw_occ["year"], errors="coerce").astype(int)
    raw_occ["title_norm"] = raw_occ["occupation_title"].map(normalize_text)

    mapped_old = []
    canonical_titles = crosswalk_2018.drop_duplicates("census_occ_code").set_index(
        "census_occ_code"
    )["census_occ_title"].to_dict()

    for row in raw_occ.itertuples(index=False):
        year = int(row.year)
        title_norm = row.title_norm
        old_code = None
        canonical_code = None
        method = ""

        if year <= 2017:
            old_code = old_lookup.get(title_norm)
            if old_code is not None:
                canonical_code = direct_lookup.get(old_code)
                method = "2010_to_2018_direct_match" if canonical_code else "2010_not_directly_comparable"
            else:
                method = "2010_title_unmatched"
        else:
            canonical_code = new_lookup.get(title_norm)
            method = "2018_title_match" if canonical_code else "2018_title_unmatched"

        mapped_old.append({
            "year": year,
            "occupation_index": str(row.occupation_index),
            "occupation_title": row.occupation_title,
            "title_norm": title_norm,
            "source_code_system": "2010" if year <= 2017 else "2018",
            "source_census_occ_code_2010": old_code,
            "census_occ_code": canonical_code,
            "canonical_occupation_title": canonical_titles.get(canonical_code),
            "occupation_match_method": method,
        })

    result = pd.DataFrame(mapped_old)
    return result


# ------------------------------------------------------------
# 5. Main merge and growth calculations
# ------------------------------------------------------------

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not RAW_FILE.exists():
        raise FileNotFoundError("Run python scripts/01_download_acs_data.py first.")

    raw = pd.read_csv(RAW_FILE)
    raw["year"] = pd.to_numeric(raw["year"], errors="coerce").astype(int)
    raw["occupation_index"] = raw["occupation_index"].astype(str)
    raw["title_norm"] = raw["occupation_title"].map(normalize_text)

    print("Loading official occupational classification files...")
    crosswalk_2018 = load_2018_crosswalk()
    titles_2010 = load_2010_occupation_titles()
    direct_2010_2018 = load_2010_to_2018_direct_match()
    stem = load_stem_classification()
    jei = load_job_exposure_index()

    occupation_map = build_year_occupation_map(
        raw, crosswalk_2018, titles_2010, direct_2010_2018
    )

    occupation_map = occupation_map.merge(
        stem, on="census_occ_code", how="left", validate="many_to_one"
    )

    # Attach AI exposure via SOC 2018. A Census 2018 code can correspond
    # to multiple SOC detail codes, so aggregate using available U.S. employment
    # weights. If weights are unavailable, use an unweighted mean and audit it.
    crosswalk_soc = crosswalk_2018.merge(jei, on="soc2018", how="left")

    def aggregate_exposure(group):
        valid = group.dropna(subset=["ai_exposure_score"])
        if valid.empty:
            return pd.Series({
                "ai_exposure_score": np.nan,
                "matched_soc_codes": 0,
                "exposure_weight_total": 0.0,
            })
        weights = pd.to_numeric(
            valid.get("exposure_weight_total", pd.Series(0, index=valid.index)),
            errors="coerce",
        ).fillna(0).to_numpy(float)
        values = valid["ai_exposure_score"].to_numpy(float)
        score = np.average(values, weights=weights) if weights.sum() > 0 else values.mean()
        return pd.Series({
            "ai_exposure_score": score,
            "matched_soc_codes": len(valid),
            "exposure_weight_total": float(weights.sum()),
        })

    exposure_by_census = (
        crosswalk_soc.groupby("census_occ_code")
        .apply(aggregate_exposure)
        .reset_index()
    )

    occupation_map = occupation_map.merge(
        exposure_by_census,
        on="census_occ_code",
        how="left",
        validate="many_to_one",
    )

    # Audit every published ACS occupation title before looking at outcomes.
    occupation_map.to_csv(OUT / "occupation_match_audit.csv", index=False)
    unmatched = occupation_map[occupation_map["census_occ_code"].isna()].copy()
    unmatched.to_csv(OUT / "unmatched_acs_occupation_titles.csv", index=False)

    # Keep only occupation observations that can be harmonized to the common
    # 2018 Census code system. Do not invent scores for unmatched categories.
    panel = raw.merge(
        occupation_map[
            [
                "year", "occupation_index", "census_occ_code",
                "canonical_occupation_title", "source_code_system",
                "source_census_occ_code_2010", "occupation_match_method",
                "stem_category", "ai_exposure_score",
                "matched_soc_codes", "exposure_weight_total",
            ]
        ],
        on=["year", "occupation_index"],
        how="left",
        validate="many_to_one",
    )

    panel = panel.dropna(subset=["census_occ_code"]).copy()
    panel["census_occ_code"] = panel["census_occ_code"].astype(str)

    # The current downloader uses B24124, which measures full-time,
    # year-round employment. Its total fields are named
    # total_ftyr_employment and total_ftyr_employment_moe.
    # Older intermediate CSVs may use the earlier total_employment names.
    numeric_columns = [
        "employment",
        "employment_moe",
        "median_earnings_year_dollars",
        "earnings_moe",
        "total_ftyr_employment",
        "total_ftyr_employment_moe",
        "total_employment",
        "total_employment_moe",
    ]
    for column in numeric_columns:
        if column in panel.columns:
            panel[column] = pd.to_numeric(panel[column], errors="coerce")

    # Normalize the denominator field name for downstream reporting while
    # retaining the explicit full-time/year-round definition.
    if "total_ftyr_employment" in panel.columns:
        panel["total_employment"] = panel["total_ftyr_employment"]
        panel["total_employment_moe"] = panel["total_ftyr_employment_moe"]

    panel["cpi_u_annual"] = panel["year"].map(CPI_U)
    panel["real_median_earnings_2025"] = (
        panel["median_earnings_year_dollars"]
        * CPI_U[CPI_BASE_YEAR]
        / panel["cpi_u_annual"]
    )

    # The occupation code is stable because all observations have been
    # harmonized to the 2018 Census occupation code system.
    keys = ["geo_type", "geo_id", "census_occ_code"]
    panel = panel.sort_values(keys + ["year"]).copy()

    panel["previous_observed_year"] = panel.groupby(keys)["year"].shift(1)
    panel["growth_interval_years"] = panel["year"] - panel["previous_observed_year"]
    panel["employment_lag1"] = panel.groupby(keys)["employment"].shift(1)
    panel["real_earnings_lag1"] = panel.groupby(keys)["real_median_earnings_2025"].shift(1)

    # Annualized change between consecutive ACS releases. 2019 -> 2021 is
    # a 2-year interval because standard 2020 ACS 1-Year data were not released.
    def annualized_pct(current, previous, interval):
        if pd.isna(previous) or pd.isna(current) or pd.isna(interval):
            return np.nan
        if previous <= 0 or current <= 0 or interval <= 0:
            return np.nan
        return ((current / previous) ** (1 / interval) - 1) * 100

    panel["employment_growth_annualized_pct"] = [
        annualized_pct(cur, prev, gap)
        for cur, prev, gap in zip(
            panel["employment"], panel["employment_lag1"], panel["growth_interval_years"]
        )
    ]
    panel["real_earnings_growth_annualized_pct"] = [
        annualized_pct(cur, prev, gap)
        for cur, prev, gap in zip(
            panel["real_median_earnings_2025"],
            panel["real_earnings_lag1"],
            panel["growth_interval_years"],
        )
    ]

    # Strict year-over-year measures: leave 2021 missing because 2019->2021
    # spans two years. This avoids mislabeling a two-year movement as YOY.
    panel["employment_growth_yoy_pct"] = panel["employment_growth_annualized_pct"].where(
        panel["growth_interval_years"].eq(1)
    )
    panel["real_earnings_growth_yoy_pct"] = panel["real_earnings_growth_annualized_pct"].where(
        panel["growth_interval_years"].eq(1)
    )

    # Baseline/cumulative comparisons. Occupations introduced after the
    # 2018 code revision may not have a 2015 direct-match baseline; keep them
    # for post-2018 annual analysis but leave 2015 cumulative change missing.
    base_2015 = (
        panel.loc[panel.year.eq(2015), keys + ["employment", "real_median_earnings_2025"]]
        .rename(columns={
            "employment": "employment_2015",
            "real_median_earnings_2025": "real_earnings_2015",
        })
    )
    panel = panel.merge(base_2015, on=keys, how="left", validate="many_to_one")
    panel["employment_growth_from_2015_pct"] = (
        panel["employment"] / panel["employment_2015"] - 1
    ) * 100
    panel["real_earnings_growth_from_2015_pct"] = (
        panel["real_median_earnings_2025"] / panel["real_earnings_2015"] - 1
    ) * 100

    # Pre-generative-AI reference baseline, immediately before the ChatGPT launch.
    base_2019 = (
        panel.loc[panel.year.eq(2019), keys + ["employment", "real_median_earnings_2025"]]
        .rename(columns={
            "employment": "employment_2019",
            "real_median_earnings_2025": "real_earnings_2019",
        })
    )
    panel = panel.merge(base_2019, on=keys, how="left", validate="many_to_one")
    panel["employment_growth_from_2019_pct"] = (
        panel["employment"] / panel["employment_2019"] - 1
    ) * 100
    panel["real_earnings_growth_from_2019_pct"] = (
        panel["real_median_earnings_2025"] / panel["real_earnings_2019"] - 1
    ) * 100

    panel["post_chatgpt"] = (panel["year"] >= 2023).astype(int)
    panel["acs_interval_label"] = panel.apply(
        lambda r: (
            f"{int(r['previous_observed_year'])}-{int(r['year'])}"
            if pd.notna(r["previous_observed_year"]) else "baseline"
        ),
        axis=1,
    )

    # AI exposure is a fixed occupation-level snapshot. It is not a historical
    # annual exposure series. Apply it as a way to compare occupations, and
    # state this limitation in all reports.
    scores = (
        panel[["census_occ_code", "ai_exposure_score"]]
        .dropna()
        .drop_duplicates("census_occ_code")
        .copy()
    )
    if len(scores) >= 4:
        scores["ai_exposure_group"] = pd.qcut(
            scores["ai_exposure_score"],
            4,
            labels=[
                "Lowest exposure", "Lower-middle",
                "Upper-middle", "Highest exposure",
            ],
            duplicates="drop",
        )
        panel = panel.merge(
            scores[["census_occ_code", "ai_exposure_group"]],
            on="census_occ_code",
            how="left",
            validate="many_to_one",
        )
    else:
        panel["ai_exposure_group"] = np.nan

    panel.to_csv(PANEL_FILE, index=False)

    occupation_metadata = (
        panel[
            [
                "census_occ_code", "canonical_occupation_title",
                "stem_category", "ai_exposure_score", "ai_exposure_group",
            ]
        ]
        .drop_duplicates()
        .sort_values("canonical_occupation_title")
    )
    occupation_metadata.to_csv(OUT / "occupation_metadata.csv", index=False)

    by_year = (
        panel.groupby("year", as_index=False)
        .agg(
            rows=("employment", "size"),
            matched_occupations=("census_occ_code", "nunique"),
            occupations_with_stem=("stem_category", "count"),
            occupations_with_ai_exposure=("ai_exposure_score", "count"),
            states=("geo_id", "nunique"),
        )
    )
    by_year.to_csv(OUT / "coverage_by_year.csv", index=False)

    coverage_summary = pd.DataFrame(
        [
            ("ACS years requested", "2015-2019, 2021-2025"),
            ("2020 standard ACS 1-Year", "Not released; omitted"),
            ("Raw ACS rows", len(raw)),
            ("Harmonized panel rows", len(panel)),
            ("Raw unique occupation labels", raw["occupation_title"].nunique()),
            ("Harmonized 2018 Census occupation codes", panel["census_occ_code"].nunique()),
            ("Occupation labels unmatched to common code", unmatched["occupation_title"].nunique()),
            ("Rows with STEM classification", int(panel["stem_category"].notna().sum())),
            ("Rows with AI exposure score", int(panel["ai_exposure_score"].notna().sum())),
            ("Rows with 2015 employment baseline", int(panel["employment_2015"].notna().sum())),
            ("Rows with 2019 employment baseline", int(panel["employment_2019"].notna().sum())),
            ("Rows with annualized growth", int(panel["employment_growth_annualized_pct"].notna().sum())),
            ("Rows with strict YOY growth", int(panel["employment_growth_yoy_pct"].notna().sum())),
        ],
        columns=["measure", "value"],
    )
    coverage_summary.to_csv(OUT / "coverage_report.csv", index=False)

    print("\nHarmonized ACS growth panel created.")
    print(coverage_summary.to_string(index=False))
    print("\nCoverage by year:")
    print(by_year.to_string(index=False))
    print(f"\nSaved: {PANEL_FILE}")
    print("Review occupation_match_audit.csv, unmatched_acs_occupation_titles.csv, and coverage_by_year.csv.")
    print("Do not present the 2015-2025 occupation-level trend until STEM coverage is verified.")


if __name__ == "__main__":
    main()
