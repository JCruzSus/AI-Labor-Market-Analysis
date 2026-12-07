
"""
Train predictive models for NATIONAL annualized employment and real-earnings growth.

Run after scripts/04_prepare_national_analysis.py:
    py -3.11 train_models.py

Training: available intervals ending 2016-2022.
Testing: available intervals ending 2023-2025.

Models: Ridge regression, Random Forest, Gradient Boosting.
Includes a mean-prediction benchmark and permutation importance for Random Forest.

The outcomes are growth rates, not employment or wage levels.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PANEL_FILE = Path("data/processed/national_occupation_panel.csv")
RESULTS = Path("results")
NUMERIC_FEATURES = [
    "ai_exposure_score",
    "year",
    "log_employment_lag",
    "log_real_earnings_lag",
    "interval_years",
]
CATEGORICAL_FEATURES = ["stem_category", "exposure_group"]
TARGETS = [
    "employment_growth_annualized_pct",
    "real_earnings_growth_annualized_pct",
]


def metric_row(target, model_name, y_true, prediction, train_n, test_n):
    return {
        "outcome": target,
        "model": model_name,
        "train_end_years": "2016-2022",
        "test_end_years": "2023-2025",
        "n_train": train_n,
        "n_test": test_n,
        "R2": r2_score(y_true, prediction),
        "RMSE": mean_squared_error(y_true, prediction) ** 0.5,
        "MAE": mean_absolute_error(y_true, prediction),
    }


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
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    for col in [
        "ai_exposure_score", "employment_lag", "real_earnings_lag",
        "interval_years",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["log_employment_lag"] = np.log1p(
        df["employment_lag"].clip(lower=0)
    )
    df["log_real_earnings_lag"] = np.log1p(
        df["real_earnings_lag"].clip(lower=0)
    )

    # Growth is observed beginning with the second ACS year per occupation.
    # 2021's 2019-2021 interval is included as a CAGR over two years, not YOY.
    train = df[
        df["year"].between(2016, 2022)
    ].copy()
    test = df[
        df["year"].between(2023, 2025)
    ].copy()

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    models = {
        "Ridge Regression": Ridge(alpha=2.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=4,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=180,
            learning_rate=0.04,
            max_depth=2,
            min_samples_leaf=4,
            random_state=42,
        ),
    }

    metrics = []
    importance_rows = []
    sample_rows = []

    for target in TARGETS:
        train_sample = train.dropna(
            subset=[target, "ai_exposure_score", "stem_category"]
        ).copy()
        test_sample = test.dropna(
            subset=[target, "ai_exposure_score", "stem_category"]
        ).copy()

        if train_sample.empty or test_sample.empty:
            raise RuntimeError(
                f"Insufficient training or test rows for {target}. "
                "Review national_group_coverage.csv and AI-exposure match rates."
            )

        X_train = train_sample[features]
        X_test = test_sample[features]
        y_train = train_sample[target]
        y_test = test_sample[target]

        sample_rows.append({
            "outcome": target,
            "n_train": len(train_sample),
            "n_test": len(test_sample),
            "train_years": ",".join(map(str, sorted(train_sample["year"].unique()))),
            "test_years": ",".join(map(str, sorted(test_sample["year"].unique()))),
            "train_occupations": train_sample["census_occ_code"].nunique(),
            "test_occupations": test_sample["census_occ_code"].nunique(),
        })

        # Benchmark: predict the training-sample mean for every test observation.
        mean_prediction = np.repeat(y_train.mean(), len(y_test))
        metrics.append(
            metric_row(
                target, "Training mean benchmark",
                y_test, mean_prediction, len(train_sample), len(test_sample)
            )
        )

        best_pipeline = None
        best_model_name = None
        best_r2 = -np.inf

        for model_name, model in models.items():
            preprocess = ColumnTransformer(
                transformers=[
                    (
                        "numeric",
                        make_pipeline(
                            SimpleImputer(strategy="median"),
                            StandardScaler(),
                        ),
                        NUMERIC_FEATURES,
                    ),
                    (
                        "categorical",
                        make_pipeline(
                            SimpleImputer(strategy="most_frequent"),
                            OneHotEncoder(handle_unknown="ignore"),
                        ),
                        CATEGORICAL_FEATURES,
                    ),
                ],
                remainder="drop",
            )

            pipeline = make_pipeline(preprocess, model)
            pipeline.fit(X_train, y_train)
            prediction = pipeline.predict(X_test)

            row = metric_row(
                target, model_name, y_test, prediction,
                len(train_sample), len(test_sample)
            )
            metrics.append(row)

            if row["R2"] > best_r2:
                best_r2 = row["R2"]
                best_pipeline = pipeline
                best_model_name = model_name

        # Permutation importance: test-set predictive contribution, not p-values.
        perm = permutation_importance(
            best_pipeline,
            X_test,
            y_test,
            scoring="r2",
            n_repeats=8,
            random_state=42,
            n_jobs=-1,
        )
        for feature, mean_imp, std_imp in zip(
            features, perm.importances_mean, perm.importances_std
        ):
            importance_rows.append({
                "outcome": target,
                "best_model": best_model_name,
                "feature": feature,
                "permutation_importance_mean": mean_imp,
                "permutation_importance_std": std_imp,
            })

    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(RESULTS / "national_growth_model_comparison.csv", index=False)
    pd.DataFrame(importance_rows).to_csv(
        RESULTS / "national_growth_permutation_importance.csv",
        index=False,
    )
    pd.DataFrame(sample_rows).to_csv(
        RESULTS / "national_growth_model_samples.csv",
        index=False,
    )

    print("\nNATIONAL GROWTH MODEL RESULTS")
    print(metrics_df.to_string(index=False))
    print("\nModel sample sizes")
    print(pd.DataFrame(sample_rows).to_string(index=False))
    print("\nPermutation importance saved. Importance is not statistical significance.")
    print("Results written to results/")


if __name__ == "__main__":
    main()
