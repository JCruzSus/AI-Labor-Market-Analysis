# AI Exposure and the U.S. Occupational Labor Market (2015–2025)

An interactive data-analysis project examining how full-time, year-round employment and inflation-adjusted median earnings changed across U.S. occupations from 2015 through 2025. The project compares occupation-level trends across AI-exposure groups and STEM classifications using Census ACS data, descriptive visualizations, fixed-effects regressions, and predictive models.

## Research question

How did full-time, year-round employment and inflation-adjusted median earnings change across U.S. occupations from 2015 through 2025, and did those changes differ across occupations with different levels of AI exposure and STEM classifications?

## Dashboard: six visualizations

1. **Employment index by AI-exposure group** — national full-time, year-round employment index (2015 = 100).
2. **Real earnings index by AI-exposure group** — median occupation-level inflation-adjusted earnings index (2015 = 100), expressed in 2025 dollars.
3. **STEM occupation employment changes** — occupations with the largest employment increases and decreases between 2015 and 2025 among STEM and STEM-related occupations with both endpoint estimates.
4. **Annualized employment growth** — median annualized employment growth by year and AI-exposure group.
5. **Annualized real earnings growth** — median annualized real-earnings growth by year and AI-exposure group.
6. **Employment versus real earnings growth** — one point per occupation with comparable 2015 and 2025 estimates for both outcomes. Zero lines distinguish occupations where both outcomes improved, both declined, or moved in opposite directions.

The occupation-category filter applies to all six charts. AI-exposure groups use distinct high-contrast colors and marker shapes.

## Predictive modeling section

Below the six headline visualizations, the dashboard includes a supporting predictive-modeling section. It compares Ridge Regression, Random Forest, and Gradient Boosting against a training-mean benchmark for employment and real-earnings growth. Test-set R² and mean absolute error are reported, alongside permutation-importance summaries. The models did not outperform the benchmark, so these results are presented as a limitation of predictive performance rather than evidence that AI has no labor-market effect.

The section also includes two compact charts: side-by-side employment and real-earnings comparisons of test-set MAE (lower is better) and test-set R² (higher is better). Employment and earnings use separate panels so their MAE scales are not conflated. Detailed values remain available in the accompanying tables.

## Main data sources

- **U.S. Census Bureau ACS 1-Year estimates:** B24124 (full-time, year-round occupation employment) and B24121 (median earnings for full-time, year-round workers).
- **Census occupation crosswalks:** harmonize 2010 and 2018 Census occupation coding using official direct matches.
- **Census STEM classification:** 2018 STEM, STEM-related, and Non-STEM occupation classifications.
- **Job Exposure Index (JEI):** contemporary occupation-level AI-exposure measure.
- **BLS CPI-U:** annual-average CPI-U used to express earnings in constant 2025 dollars.

The standard 2020 ACS 1-Year detailed-occupation estimate is unavailable. No 2020 value is imputed. The 2021 growth observation annualizes the 2019–2021 change over two years and is not described as strict year-over-year growth.

## Key analytical choices

- **National analysis:** state-by-occupation outcome cells are largely unavailable or suppressed, so the main panel uses national observations rather than imputing state data.
- **Comparable occupations:** official direct-match crosswalks are used; occupations without direct matches are not fabricated.
- **Balanced indices:** group index charts use consistent occupation cohorts where required to avoid changes in group composition driving the trend.
- **Retrospective AI exposure:** the current JEI score is held fixed across historical years. It groups occupations by current exposure, not by actual annual AI adoption.
- **Descriptive, not causal:** charts, regression interactions, and predictive models do not establish that AI caused observed labor-market changes.

See [the detailed methodology](docs/NATIONAL_METHODOLOGY.md) for definitions, calculations, and limitations.

## Project structure

```text
.
├── app.py
├── train_models.py
├── inferential_models.py
├── requirements.txt
├── scripts/
│   ├── 01_download_acs_data.py
│   ├── 02_build_growth_panel.py
│   ├── 03_audit_growth_panel.py
│   └── 04_prepare_national_analysis.py
├── data/
│   ├── raw/          # generated/downloaded inputs; not committed
│   └── processed/    # generated panels and dashboard CSVs; not committed
├── docs/
│   └── NATIONAL_METHODOLOGY.md
└── results/          # selected model and data-quality outputs
```

## Setup and run (Windows / PowerShell)

Use Python 3.11. Run all commands from the project root.

### 1. Create an environment and install packages

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -3.11 -m pip install -r requirements.txt
```

### 2. Set a Census API key

Request a free key at https://api.census.gov/data/key_signup.html. Set it only in your terminal session; never commit it to GitHub:

```powershell
$env:CENSUS_API_KEY="YOUR_KEY"
```

### 3. Download ACS data and create the harmonized panel

```powershell
py -3.11 scripts/01_download_acs_data.py
py -3.11 scripts/02_build_growth_panel.py
py -3.11 scripts/03_audit_growth_panel.py
py -3.11 scripts/04_prepare_national_analysis.py
```

The scripts download the supporting Census crosswalks, STEM workbook, and JEI input where needed, and write intermediate and final datasets under `data/`.

### 4. Run statistical analyses

```powershell
py -3.11 train_models.py
py -3.11 inferential_models.py
```

### 5. Launch the dashboard

```powershell
py -3.11 app.py
```

Open http://127.0.0.1:8050 in your browser.

## Results and interpretation

Selected model comparisons, permutation-importance results, fixed-effects outputs, and data-quality summaries are included in `results/`. The analysis found that AI exposure alone did not provide a strong explanation or prediction of occupational growth in this specification: the reported AI-exposure and STEM interaction terms were not statistically significant at the 5% level, and the tested machine-learning models did not outperform the training-mean benchmark on the held-out period. These results do not prove that AI has no labor-market effect; they indicate that this analysis did not identify a reliable relationship with the available measures and models.

## Limitations

- Outcomes cover full-time, year-round civilian employed workers, not every worker in an occupation.
- Median earnings are not hourly wages.
- The standard ACS 2020 1-Year detailed-occupation estimate is unavailable.
- AI exposure is a contemporary occupation-level snapshot used retrospectively.
- Occupation crosswalks exclude non-direct matches rather than inventing mappings.
- ACS margins of error are not fully propagated through all inferential models.
- Fixed-effects estimates are conditional associations, not causal effects; predictive importance is not statistical significance.

## Reproducibility and data policy

Raw data and generated processed panels are excluded from this repository to keep it compact and avoid committing credentials or bulky intermediate files. Follow the setup steps above to recreate the data locally. Selected analytical outputs are retained under `results/` for review.
