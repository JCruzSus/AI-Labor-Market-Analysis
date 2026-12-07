# National analysis methodology

## Research scope

The project studies national U.S. occupation outcomes for the ACS 1-Year releases available in 2015–2019 and 2021–2025. The standard 2020 ACS 1-Year estimate is unavailable and is not imputed. The analysis is national because state-by-detailed-occupation outcome cells are largely unavailable or suppressed in the merged panel.

## Outcome definitions

- **Employment:** ACS table B24124, full-time, year-round civilian employed people age 16 and over, by detailed occupation.
- **Earnings:** ACS table B24121, median earnings for full-time, year-round civilian employed people age 16 and over.
- **Real earnings:** nominal median earnings restated in constant 2025 dollars using annual-average CPI-U.

These outcomes describe the full-time, year-round population, not all workers or hourly wages.

## Occupation harmonization and STEM classification

The 2015–2017 ACS occupation coding is harmonized to the 2018 Census occupation coding using official Census crosswalks. Only direct matches are retained; unmapped occupations are not guessed. STEM, STEM-related, and Non-STEM status is read from the official 2018 Census STEM workbook.

## AI exposure

The Job Exposure Index (JEI) supplies a contemporary occupation-level AI-exposure score. That score is assigned retrospectively to harmonized occupation observations as a fixed grouping variable. It is not an annual historical measure of AI adoption, use, or exposure, and it is not a probability of job loss.

## Growth and index calculations

For positive outcomes, annualized changes across available observations are calculated as a compound annual growth rate using the actual elapsed calendar years. Because 2020 is unavailable, the 2019–2021 change is annualized over two years. Strict one-year growth measures include only intervals with exactly one elapsed year. Employment and real-earnings index series use 2015 = 100 baselines.

Balanced occupation cohorts are used where needed so the group employment and earnings indices compare a consistent set of occupations across observed years. Earnings indices first index each occupation to its own 2015 level and then report the median across occupations; occupation-level medians are not summed.

## Statistical analysis

The fixed-effects models use occupation and year indicators, occupation-clustered standard errors, and strict one-year growth outcomes. The 2019–2021 interval is excluded from strict year-over-year regressions. Later-period interactions are observational comparisons, not a causal treatment design. The combined STEM specification uses Non-STEM as the omitted reference group to avoid collinearity with year fixed effects.

The predictive analysis compares Ridge Regression, Random Forest, and Gradient Boosting with a training-mean benchmark. Models are trained on earlier growth observations and evaluated on the later test period. Negative out-of-sample R-squared values indicate performance worse than predicting the test-set mean benchmark as defined by the model comparison. Feature importance is a measure of predictive contribution, not statistical significance or causation.

## Limitations

- ACS 2020 1-Year detailed-occupation estimates are unavailable.
- Occupation-code changes require crosswalk-based harmonization; unmatched occupations are excluded from direct-match comparisons.
- State-by-occupation outcome availability is insufficient for the main panel, so the core analysis is national.
- The JEI score is current and occupation-level, then applied retrospectively; it does not measure historical annual AI adoption.
- ACS estimates have margins of error; these are not fully propagated through every model.
- Results are observational and descriptive. They do not establish that AI caused employment or earnings changes.
