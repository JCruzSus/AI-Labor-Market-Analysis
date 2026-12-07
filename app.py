
"""
National AI Labor Market Dashboard — 2015–2025.

The dashboard emphasizes year-by-year changes throughout the full period.
It does not display pre/post-2022 comparisons or a 2022 event marker.

Run after:
    py -3.11 scripts/04_prepare_national_analysis.py

Launch:
    py -3.11 app.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output

DATA = Path("data/processed")
PANEL_FILE = DATA / "national_occupation_panel.csv"
OUTCOMES_FILE = DATA / "national_occupation_outcomes.csv"
EMPLOYMENT_INDEX_FILE = DATA / "group_employment_index.csv"
EARNINGS_INDEX_FILE = DATA / "group_real_earnings_index.csv"
MODEL_COMPARISON_FILE = Path("results/national_growth_model_comparison.csv")
MODEL_IMPORTANCE_FILE = Path("results/national_growth_permutation_importance.csv")

EXPOSURE_ORDER = [
    "Lowest exposure", "Lower-middle", "Upper-middle", "Highest exposure"
]
STEM_OPTIONS = ["All occupations", "STEM", "STEM-related", "Non-STEM"]
STEM_ORDER = ["STEM", "STEM-related", "Non-STEM"]

# High-contrast, color-blind-friendly colors used consistently across all
# AI-exposure line charts. Distinct marker shapes provide an additional cue.
EXPOSURE_COLOR_MAP = {
    "Lowest exposure": "#0072B2",       # blue
    "Lower-middle": "#D55E00",          # vermillion
    "Upper-middle": "#009E73",          # green
    "Highest exposure": "#CC79A7",       # reddish purple
}
EXPOSURE_SYMBOL_MAP = {
    "Lowest exposure": "circle",
    "Lower-middle": "square",
    "Upper-middle": "diamond",
    "Highest exposure": "triangle-up",
}


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run scripts/04_prepare_national_analysis.py first."
        )
    return pd.read_csv(path, low_memory=False)


def add_2020_gap(fig):
    """
    Keep the timeline visually clean. The unavailable 2020 ACS observation
    is disclosed in the dashboard notes rather than marked with a shaded band.
    """
    return fig


def insert_2020_nan(data, group_columns, y_column):
    """
    Do not add a synthetic 2020 row. Plotly connects the 2019 and 2021
    observations across the two-year horizontal interval. The dashboard footer
    explains that 2020 ACS 1-Year data were unavailable.
    """
    return data.sort_values("year").copy()


def filter_index_by_stem(data, selected_stem):
    if selected_stem == "All occupations":
        return data[data["stem_category"].eq("All occupations")].copy()
    return data[data["stem_category"].eq(selected_stem)].copy()


# VISUAL 1: fixed-cohort employment index by AI exposure group.
def chart_employment_index(employment_index, selected_stem):
    data = filter_index_by_stem(employment_index, selected_stem)
    data = insert_2020_nan(
        data, ["stem_category", "exposure_group"],
        "employment_index_2015_100",
    )

    fig = px.line(
        data,
        x="year",
        y="employment_index_2015_100",
        color="exposure_group",
        symbol="exposure_group",
        markers=True,
        category_orders={"exposure_group": EXPOSURE_ORDER},
        color_discrete_map=EXPOSURE_COLOR_MAP,
        symbol_map=EXPOSURE_SYMBOL_MAP,
        hover_data={
            "employment_total": ":,.0f",
            "employment_2015_group": ":,.0f",
            "occupation_count": True,
        },
        title="1. U.S. Full-Time Employment Index by AI Exposure Group",
        labels={
            "year": "Year",
            "employment_index_2015_100": "Employment index (2015 = 100)",
            "exposure_group": "AI exposure group",
        },
    )
    fig.update_traces(line=dict(width=3), marker=dict(size=8))
    fig.add_hline(
        y=100,
        line_dash="dash",
        line_color="#666",
        annotation_text="2015 baseline",
    )
    add_2020_gap(fig)
    fig.update_layout(
        template="plotly_white",
        height=540,
        title_x=0.02,
        legend_title="AI exposure",
        xaxis=dict(dtick=1, range=[2015, 2025]),
        margin=dict(l=70, r=35, t=90, b=60),
    )
    return fig


# VISUAL 2: occupation-level real median earnings index.
def chart_real_earnings_index(earnings_index, selected_stem):
    data = filter_index_by_stem(earnings_index, selected_stem)
    data = insert_2020_nan(
        data, ["stem_category", "exposure_group"],
        "median_occupation_earnings_index",
    )

    fig = px.line(
        data,
        x="year",
        y="median_occupation_earnings_index",
        color="exposure_group",
        symbol="exposure_group",
        markers=True,
        category_orders={"exposure_group": EXPOSURE_ORDER},
        color_discrete_map=EXPOSURE_COLOR_MAP,
        symbol_map=EXPOSURE_SYMBOL_MAP,
        hover_data={"occupation_count": True},
        title="2. Inflation-Adjusted Median Earnings Index by AI Exposure Group",
        labels={
            "year": "Year",
            "median_occupation_earnings_index":
                "Median occupation earnings index (2015 = 100)",
            "exposure_group": "AI exposure group",
        },
    )
    fig.update_traces(line=dict(width=3), marker=dict(size=8))
    fig.add_hline(
        y=100,
        line_dash="dash",
        line_color="#666",
        annotation_text="2015 baseline",
    )
    add_2020_gap(fig)
    fig.update_layout(
        template="plotly_white",
        height=540,
        title_x=0.02,
        legend_title="AI exposure",
        xaxis=dict(dtick=1, range=[2015, 2025]),
        margin=dict(l=75, r=35, t=90, b=60),
    )
    return fig


# VISUAL 3: employment index by STEM classification, using the balanced cohort.
def chart_stem_employment_index(outcomes, selected_stem):
    """
    STEM occupation comparison: cumulative 2015-2025 employment change.

    The default All occupations view focuses on STEM and STEM-related jobs.
    Selecting a specific category filters the comparison to that category.
    Only occupations with valid 2015 and 2025 employment endpoints are shown.
    """
    data = outcomes.copy()

    if selected_stem == "All occupations":
        data = data[data["stem_category"].isin(["STEM", "STEM-related"])].copy()
    else:
        data = data[data["stem_category"].eq(selected_stem)].copy()

    required = [
        "canonical_occupation_title",
        "census_occ_code",
        "stem_category",
        "employment_2015",
        "employment_2025",
    ]
    missing = [column for column in required if column not in data.columns]
    if missing:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Occupation comparison data are missing: {', '.join(missing)}",
            x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
        )
        fig.update_layout(
            title="3. STEM Occupation Employment Comparisons",
            template="plotly_white",
            height=650,
        )
        return fig

    for column in ["employment_2015", "employment_2025", "ai_exposure_score"]:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(
        subset=["employment_2015", "employment_2025"]
    ).copy()
    data = data[
        (data["employment_2015"] > 0)
        & (data["employment_2025"] > 0)
    ].drop_duplicates("census_occ_code")

    if data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No occupations have comparable 2015 and 2025 employment estimates in this category.",
            x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
        )
        fig.update_layout(
            title="3. STEM Occupation Employment Comparisons",
            template="plotly_white",
            height=650,
        )
        return fig

    data["employment_growth_pct"] = (
        data["employment_2025"] / data["employment_2015"] - 1
    ) * 100

    # Show the 12 largest increases and 12 largest decreases, avoiding a
    # crowded chart while retaining both directions of change.
    selected = pd.concat(
        [
            data.nlargest(12, "employment_growth_pct"),
            data.nsmallest(12, "employment_growth_pct"),
        ],
        ignore_index=True,
    ).drop_duplicates("census_occ_code")

    selected = selected.sort_values("employment_growth_pct")
    if selected_stem == "All occupations":
        chart_title = (
            "3. STEM and STEM-Related Occupations: "
            "Largest Employment Changes, 2015–2025"
        )
    else:
        chart_title = (
            f"3. {selected_stem} Occupations: "
            "Largest Employment Changes, 2015–2025"
        )

    hover_fields = {
        "census_occ_code": True,
        "employment_2015": ":,.0f",
        "employment_2025": ":,.0f",
        "employment_growth_pct": ":.1f",
    }
    if "ai_exposure_score" in selected.columns:
        hover_fields["ai_exposure_score"] = ":.1f"

    fig = px.bar(
        selected,
        x="employment_growth_pct",
        y="canonical_occupation_title",
        orientation="h",
        color="stem_category",
        color_discrete_map={
            "STEM": "#2563EB",
            "STEM-related": "#D97706",
            "Non-STEM": "#64748B",
        },
        hover_data=hover_fields,
        title=chart_title,
        labels={
            "employment_growth_pct": "Cumulative employment change (%)",
            "canonical_occupation_title": "Occupation",
            "stem_category": "Census classification",
        },
    )
    fig.add_vline(x=0, line_dash="dash", line_color="#555")
    fig.update_layout(
        template="plotly_white",
        height=max(650, 34 * len(selected) + 180),
        title_x=0.02,
        yaxis={"automargin": True, "title": None},
        xaxis={"zeroline": False},
        legend_title="Occupation type",
        margin=dict(l=35, r=35, t=80, b=60),
    )
    return fig

def summarize_annual_growth(panel, selected_stem, growth_column):
    data = panel.copy()
    if selected_stem != "All occupations":
        data = data[data["stem_category"].eq(selected_stem)].copy()

    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data[growth_column] = pd.to_numeric(data[growth_column], errors="coerce")
    data["interval_years"] = pd.to_numeric(
        data["interval_years"], errors="coerce"
    )
    data = data[
        data["year"].between(2016, 2025)
        & data["exposure_group"].notna()
        & data[growth_column].notna()
    ].copy()

    summary = (
        data.groupby(
            ["year", "exposure_group"],
            observed=True,
            as_index=False,
        )
        .agg(
            median_growth_pct=(growth_column, "median"),
            occupation_count=("census_occ_code", "nunique"),
            interval_years=("interval_years", "max"),
        )
    )

    # Explicit gap in 2020; 2021 is retained but identified as a two-year
    # annualized 2019-2021 interval because the 2020 ACS 1-Year estimate is absent.
    summary = insert_2020_nan(
        summary, ["exposure_group"], "median_growth_pct"
    )
    return summary


# VISUAL 4: annualized employment growth by year.
def chart_annual_employment_growth(panel, selected_stem):
    summary = summarize_annual_growth(
        panel, selected_stem, "employment_growth_annualized_pct"
    )
    fig = px.line(
        summary,
        x="year",
        y="median_growth_pct",
        color="exposure_group",
        symbol="exposure_group",
        markers=True,
        category_orders={"exposure_group": EXPOSURE_ORDER},
        color_discrete_map=EXPOSURE_COLOR_MAP,
        symbol_map=EXPOSURE_SYMBOL_MAP,
        hover_data={
            "occupation_count": True,
            "interval_years": True,
            "median_growth_pct": ":.2f",
        },
        title="4. Annualized Employment Growth by Year",
        labels={
            "year": "Observation year",
            "median_growth_pct": "Median annualized employment growth (%)",
            "exposure_group": "AI exposure group",
            "interval_years": "Years in change interval",
        },
    )
    fig.update_traces(line=dict(width=3), marker=dict(size=8))
    fig.add_hline(y=0, line_dash="dash", line_color="#666")
    add_2020_gap(fig)
    fig.add_annotation(
        x=2021, y=1.02, xref="x", yref="paper",
        text="2021 point annualizes the 2019–2021 interval",
        showarrow=False, xanchor="left", font=dict(size=10, color="#64748B"),
    )
    fig.update_layout(
        template="plotly_white",
        height=560,
        title_x=0.02,
        legend_title="AI exposure",
        xaxis=dict(dtick=1, range=[2015, 2025]),
        margin=dict(l=75, r=35, t=90, b=60),
    )
    return fig


# VISUAL 5: annualized real earnings growth by year.
def chart_annual_real_earnings_growth(panel, selected_stem):
    summary = summarize_annual_growth(
        panel, selected_stem, "real_earnings_growth_annualized_pct"
    )
    fig = px.line(
        summary,
        x="year",
        y="median_growth_pct",
        color="exposure_group",
        symbol="exposure_group",
        markers=True,
        category_orders={"exposure_group": EXPOSURE_ORDER},
        color_discrete_map=EXPOSURE_COLOR_MAP,
        symbol_map=EXPOSURE_SYMBOL_MAP,
        hover_data={
            "occupation_count": True,
            "interval_years": True,
            "median_growth_pct": ":.2f",
        },
        title="5. Annualized Inflation-Adjusted Earnings Growth by Year",
        labels={
            "year": "Observation year",
            "median_growth_pct": "Median annualized real earnings growth (%)",
            "exposure_group": "AI exposure group",
            "interval_years": "Years in change interval",
        },
    )
    fig.update_traces(line=dict(width=3), marker=dict(size=8))
    fig.add_hline(y=0, line_dash="dash", line_color="#666")
    add_2020_gap(fig)
    fig.add_annotation(
        x=2021, y=1.02, xref="x", yref="paper",
        text="2021 point annualizes the 2019–2021 interval",
        showarrow=False, xanchor="left", font=dict(size=10, color="#64748B"),
    )
    fig.update_layout(
        template="plotly_white",
        height=560,
        title_x=0.02,
        legend_title="AI exposure",
        xaxis=dict(dtick=1, range=[2015, 2025]),
        margin=dict(l=75, r=35, t=90, b=60),
    )
    return fig


# VISUAL 6: occupation-level employment versus real earnings growth.
def chart_employment_vs_earnings_growth(outcomes, selected_stem):
    """
    Scatter plot of cumulative 2015-2025 employment and real-earnings changes.
    Each point is an occupation with both endpoint-based growth measures.
    Quadrants distinguish occupations where both outcomes improved, both
    declined, or moved in opposite directions.
    """
    data = outcomes.copy()
    if selected_stem != "All occupations":
        data = data[data["stem_category"].eq(selected_stem)].copy()

    required = [
        "canonical_occupation_title",
        "census_occ_code",
        "stem_category",
        "employment_growth_2015_2025_pct",
        "real_earnings_growth_2015_2025_pct",
    ]
    missing = [column for column in required if column not in data.columns]
    if missing:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Employment-versus-earnings data are missing: {', '.join(missing)}",
            x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
        )
        fig.update_layout(
            title="6. Employment versus Real Earnings Growth by Occupation",
            template="plotly_white", height=650,
        )
        return fig

    numeric_columns = [
        "employment_growth_2015_2025_pct",
        "real_earnings_growth_2015_2025_pct",
        "ai_exposure_score",
        "employment_2015",
        "employment_2025",
        "real_earnings_2015",
        "real_earnings_2025",
    ]
    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(
        subset=[
            "employment_growth_2015_2025_pct",
            "real_earnings_growth_2015_2025_pct",
        ]
    ).drop_duplicates("census_occ_code").copy()

    if data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No occupations have both comparable 2015–2025 employment and real-earnings estimates in this category.",
            x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
        )
        fig.update_layout(
            title="6. Employment versus Real Earnings Growth by Occupation",
            template="plotly_white", height=650,
        )
        return fig

    data["exposure_group"] = data["exposure_group"].fillna("No exposure score")
    exposure_order = EXPOSURE_ORDER + ["No exposure score"]
    exposure_colors = {
        **EXPOSURE_COLOR_MAP,
        "No exposure score": "#7A8793",
    }
    stem_symbols = {
        "STEM": "circle",
        "STEM-related": "square",
        "Non-STEM": "diamond",
    }

    hover_fields = {
        "census_occ_code": True,
        "stem_category": True,
        "exposure_group": True,
        "employment_growth_2015_2025_pct": ":.1f",
        "real_earnings_growth_2015_2025_pct": ":.1f",
    }
    for column in [
        "employment_2015", "employment_2025",
        "real_earnings_2015", "real_earnings_2025",
        "ai_exposure_score",
    ]:
        if column in data.columns:
            hover_fields[column] = ":,.1f" if column == "ai_exposure_score" else ":,.0f"

    fig = px.scatter(
        data,
        x="employment_growth_2015_2025_pct",
        y="real_earnings_growth_2015_2025_pct",
        color="exposure_group",
        symbol="stem_category",
        hover_name="canonical_occupation_title",
        hover_data=hover_fields,
        category_orders={
            "exposure_group": exposure_order,
            "stem_category": STEM_ORDER,
        },
        color_discrete_map=exposure_colors,
        symbol_map=stem_symbols,
        opacity=0.72,
        title="6. Employment versus Real Earnings Growth by Occupation, 2015–2025",
        labels={
            "employment_growth_2015_2025_pct": "Cumulative employment change (%)",
            "real_earnings_growth_2015_2025_pct": "Cumulative real earnings change (%)",
            "exposure_group": "AI exposure group",
            "stem_category": "Census classification",
        },
    )
    fig.update_traces(marker=dict(size=9, line=dict(width=0.5, color="white")))
    fig.add_hline(y=0, line_dash="dash", line_color="#667085", line_width=1.4)
    fig.add_vline(x=0, line_dash="dash", line_color="#667085", line_width=1.4)

    # Quadrant captions use paper coordinates so they remain visible when
    # the data ranges vary with the selected occupation category.
    quadrant_style = dict(
        showarrow=False, font=dict(size=11, color="#526176"),
        bgcolor="rgba(255,255,255,0.75)", borderpad=3,
    )
    fig.add_annotation(x=0.98, y=0.98, xref="paper", yref="paper",
                       text="Both improved", xanchor="right", yanchor="top",
                       **quadrant_style)
    fig.add_annotation(x=0.02, y=0.02, xref="paper", yref="paper",
                       text="Both declined", xanchor="left", yanchor="bottom",
                       **quadrant_style)
    fig.add_annotation(x=0.98, y=0.02, xref="paper", yref="paper",
                       text="Employment up, earnings down", xanchor="right",
                       yanchor="bottom", **quadrant_style)
    fig.add_annotation(x=0.02, y=0.98, xref="paper", yref="paper",
                       text="Employment down, earnings up", xanchor="left",
                       yanchor="top", **quadrant_style)

    fig.update_layout(
        template="plotly_white",
        height=680,
        title_x=0.02,
        legend_title="AI exposure / STEM type",
        margin=dict(l=85, r=35, t=90, b=75),
        hovermode="closest",
    )
    return fig





def build_model_metric_charts(model_comparison):
    """
    Create two compact, side-by-side-panel comparisons:
    - MAE (lower is better)
    - Test R² (higher is better; zero is the reference line)

    Employment and earnings are separated into independent panels because
    their MAE scales differ. The tables remain below these charts for exact values.
    """
    outcomes = [
        ("employment_growth_annualized_pct", "Employment growth"),
        ("real_earnings_growth_annualized_pct", "Real earnings growth"),
    ]
    models = [
        "Training mean benchmark",
        "Ridge Regression",
        "Random Forest",
        "Gradient Boosting",
    ]
    model_colors = {
        "Training mean benchmark": "#6B7280",
        "Ridge Regression": "#0072B2",
        "Random Forest": "#D55E00",
        "Gradient Boosting": "#009E73",
    }

    def create_metric_figure(metric, title, axis_title, reference_zero=False):
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=[outcomes[0][1], outcomes[1][1]],
            horizontal_spacing=0.20,
        )

        for col, (outcome_key, outcome_title) in enumerate(outcomes, start=1):
            subset = model_comparison[
                model_comparison["outcome"].eq(outcome_key)
            ].copy()

            for model_name in models:
                row = subset[subset["model"].eq(model_name)]
                if row.empty:
                    continue
                value = pd.to_numeric(row.iloc[0][metric], errors="coerce")
                if pd.isna(value):
                    continue

                fig.add_trace(
                    go.Bar(
                        x=[float(value)],
                        y=[model_name],
                        orientation="h",
                        name=model_name,
                        legendgroup=model_name,
                        showlegend=(col == 1),
                        marker=dict(color=model_colors[model_name]),
                        hovertemplate=(
                            f"<b>{model_name}</b><br>"
                            f"{outcome_title}<br>"
                            f"{axis_title}: %{{x:.3f}}"
                            "<extra></extra>"
                        ),
                    ),
                    row=1,
                    col=col,
                )

            fig.update_yaxes(
                categoryorder="array",
                categoryarray=models,
                autorange="reversed",
                title_text=None,
                row=1,
                col=col,
            )
            fig.update_xaxes(
                title_text=axis_title,
                zeroline=reference_zero,
                zerolinecolor="#64748B",
                zerolinewidth=1.5,
                row=1,
                col=col,
            )

        fig.update_layout(
            title=dict(text=title, x=0.02),
            template="plotly_white",
            height=390,
            barmode="overlay",
            legend=dict(
                title="Model",
                orientation="h",
                yanchor="bottom",
                y=1.10,
                xanchor="left",
                x=0,
            ),
            margin=dict(l=35, r=25, t=105, b=65),
        )
        return fig

    mae_fig = create_metric_figure(
        "MAE",
        "Machine-learning model comparison: test MAE",
        "MAE (percentage points; lower is better)",
        reference_zero=False,
    )
    r2_fig = create_metric_figure(
        "R2",
        "Machine-learning model comparison: test R²",
        "Test R² (higher is better)",
        reference_zero=True,
    )
    return mae_fig, r2_fig


def build_modeling_section(model_comparison, permutation_importance):
    """
    Supporting model-results section. This is deliberately not a seventh
    headline visualization; it documents predictive performance and limits.
    """
    outcomes = [
        (
            "employment_growth_annualized_pct",
            "Employment growth prediction",
        ),
        (
            "real_earnings_growth_annualized_pct",
            "Real earnings growth prediction",
        ),
    ]
    model_order = [
        "Training mean benchmark",
        "Ridge Regression",
        "Random Forest",
        "Gradient Boosting",
    ]
    feature_labels = {
        "log_employment_lag": "Previous employment level",
        "log_real_earnings_lag": "Previous real earnings level",
        "ai_exposure_score": "AI exposure score",
        "stem_category": "STEM classification",
        "exposure_group": "AI-exposure group",
        "year": "Year",
        "interval_years": "Length of prior interval",
    }

    header_style = {
        "padding": "9px 11px",
        "textAlign": "left",
        "borderBottom": "2px solid #d7dee8",
        "backgroundColor": "#f1f5f9",
        "fontSize": "13px",
    }
    cell_style = {
        "padding": "8px 11px",
        "borderBottom": "1px solid #e5eaf0",
        "fontSize": "13px",
    }

    outcome_blocks = []
    for outcome, title in outcomes:
        subset = model_comparison[
            model_comparison["outcome"].eq(outcome)
        ].copy()
        subset["model"] = pd.Categorical(
            subset["model"], categories=model_order, ordered=True
        )
        subset = subset.sort_values("model")

        rows = []
        for row in subset.itertuples(index=False):
            model_name = str(row.model)
            is_benchmark = model_name == "Training mean benchmark"
            value_style = {
                **cell_style,
                **({"fontWeight": "bold", "backgroundColor": "#f8fafc"}
                   if is_benchmark else {}),
            }
            rows.append(
                html.Tr([
                    html.Td(model_name, style=value_style),
                    html.Td(f"{float(row.R2):.3f}", style=value_style),
                    html.Td(f"{float(row.MAE):.2f}", style=value_style),
                    html.Td(f"{int(row.n_test):,}", style=value_style),
                ])
            )

        outcome_blocks.append(
            html.Div([
                html.H3(title, style={"fontSize": "17px", "margin": "12px 0 8px"}),
                html.Div(
                    html.Table([
                        html.Thead(html.Tr([
                            html.Th("Model", style=header_style),
                            html.Th("Test R²", style=header_style),
                            html.Th("MAE (percentage points)", style=header_style),
                            html.Th("Test observations", style=header_style),
                        ])),
                        html.Tbody(rows),
                    ], style={
                        "width": "100%",
                        "borderCollapse": "collapse",
                    }),
                    style={"overflowX": "auto"},
                ),
            ])
        )

    # Report the highest permutation importance values for each outcome.
    importance_blocks = []
    for outcome, title in outcomes:
        subset = permutation_importance[
            permutation_importance["outcome"].eq(outcome)
        ].copy()
        subset["permutation_importance_mean"] = pd.to_numeric(
            subset["permutation_importance_mean"], errors="coerce"
        )
        subset = subset.sort_values(
            "permutation_importance_mean", ascending=False
        ).head(3)

        summaries = []
        for row in subset.itertuples(index=False):
            label = feature_labels.get(row.feature, str(row.feature))
            summaries.append(
                f"{label} ({float(row.permutation_importance_mean):.3f})"
            )
        if summaries:
            importance_blocks.append(
                html.P(
                    f"{title}: " + "; ".join(summaries) + ".",
                    style={"fontSize": "13px", "margin": "5px 0"},
                )
            )

    return html.Div(
        [
            html.H2(
                "Predictive Modeling Results",
                style={"color": "#203354", "marginTop": "4px"},
            ),
            html.P(
                "As a supporting analysis, we tested whether occupation characteristics "
                "and recent employment/earnings levels could predict later growth. "
                "Models were trained on observations ending in 2016–2022 and evaluated "
                "on observations ending in 2023–2025. The benchmark predicts the "
                "training-sample mean for every test observation.",
                style={"fontSize": "14px", "color": "#526176", "lineHeight": "1.55"},
            ),
            html.H3(
                "Predictive performance at a glance",
                style={"fontSize": "17px", "margin": "14px 0 4px"},
            ),
            dcc.Graph(
                figure=build_model_metric_charts(
                    model_comparison
                )[0],
                config={"displayModeBar": False},
            ),
            dcc.Graph(
                figure=build_model_metric_charts(
                    model_comparison
                )[1],
                config={"displayModeBar": False},
            ),
            *outcome_blocks,
            html.P(
                "How to read this: higher test R² and lower MAE indicate better "
                "predictions. MAE is in percentage points of annualized growth. "
                "All three machine-learning models had negative test R² and higher "
                "MAE than the training-mean benchmark for both outcomes. Gradient "
                "Boosting was the strongest of the three algorithms, but it did not "
                "beat the benchmark. This means the models did not generalize well "
                "to the held-out period; it does not mean AI has no labor-market effect.",
                style={
                    "fontSize": "13px",
                    "color": "#46566b",
                    "lineHeight": "1.55",
                    "marginTop": "14px",
                    "padding": "12px",
                    "backgroundColor": "#f8fafc",
                    "borderRadius": "8px",
                },
            ),
            html.H3(
                "Most useful predictive features",
                style={"fontSize": "17px", "margin": "18px 0 6px"},
            ),
            *importance_blocks,
            html.P(
                "Permutation importance reports how much test-set R² changes when "
                "one feature is shuffled. It describes predictive contribution "
                "within the selected model; it is not a p-value or a causal effect.",
                style={"fontSize": "12px", "color": "#64748b", "lineHeight": "1.5"},
            ),
            html.H3(
                "Why these algorithms?",
                style={"fontSize": "17px", "margin": "18px 0 6px"},
            ),
            html.Ul([
                html.Li(
                    "Ridge Regression provides a regularized linear baseline and "
                    "helps limit overfitting when predictors are correlated."
                ),
                html.Li(
                    "Random Forest captures nonlinear relationships and interactions "
                    "by averaging many decision trees."
                ),
                html.Li(
                    "Gradient Boosting builds trees sequentially to improve on "
                    "earlier prediction errors and can capture more complex patterns."
                ),
            ], style={
                "fontSize": "13px",
                "color": "#46566b",
                "lineHeight": "1.6",
            }),
        ],
        style={
            "backgroundColor": "white",
            "border": "1px solid #e3e8ef",
            "borderRadius": "12px",
            "padding": "22px",
            "marginBottom": "18px",
            "boxShadow": "0 1px 3px rgba(15, 23, 42, 0.05)",
        },
    )


def create_app():
    panel = load_csv(PANEL_FILE)
    outcomes = load_csv(OUTCOMES_FILE)
    employment_index = load_csv(EMPLOYMENT_INDEX_FILE)
    earnings_index = load_csv(EARNINGS_INDEX_FILE)
    model_comparison = load_csv(MODEL_COMPARISON_FILE)
    permutation_importance = load_csv(MODEL_IMPORTANCE_FILE)

    app = Dash(__name__)
    app.title = "U.S. Labor-Market Trends, 2015–2025"

    stem_options = [
        {"label": value, "value": value} for value in STEM_OPTIONS
    ]

    card_style = {
        "backgroundColor": "white",
        "border": "1px solid #e3e8ef",
        "borderRadius": "12px",
        "padding": "12px",
        "marginBottom": "18px",
        "boxShadow": "0 1px 3px rgba(15, 23, 42, 0.05)",
    }

    app.layout = html.Div(
        style={
            "maxWidth": "1450px",
            "margin": "0 auto",
            "padding": "24px",
            "fontFamily": "Arial, sans-serif",
            "backgroundColor": "#f4f6fa",
            "color": "#26364b",
        },
        children=[
            html.H1(
                "U.S. Occupational Employment and Earnings, 2015–2025",
                style={"color": "#203354", "marginBottom": "8px"},
            ),
            html.P(
                "Explore how full-time, year-round employment and inflation-adjusted "
                "median earnings changed across U.S. occupations over time. The charts "
                "show the full annual sequence of available ACS observations.",
                style={"fontSize": "15px", "color": "#526176"},
            ),
            html.Div(
                style={
                    **card_style,
                    "display": "flex",
                    "gap": "22px",
                    "flexWrap": "wrap",
                    "alignItems": "end",
                },
                children=[
                    html.Div(
                        [
                            html.Label(
                                "Occupation category",
                                style={"fontWeight": "bold"},
                            ),
                            dcc.Dropdown(
                                id="stem-filter",
                                options=stem_options,
                                value="All occupations",
                                clearable=False,
                            ),
                        ],
                        style={"width": "280px"},
                    ),
                    html.Div(
                        "All figures use U.S. national observations. "
                        "The timeline is shown continuously; the note below explains "
                        "the unavailable 2020 ACS 1-Year estimate.",
                        style={
                            "color": "#59677a",
                            "fontSize": "13px",
                            "maxWidth": "650px",
                        },
                    ),
                ],
            ),
            html.Div(dcc.Graph(id="employment-index"), style=card_style),
            html.Div(dcc.Graph(id="earnings-index"), style=card_style),
            html.Div(
                html.P(
                    "This comparison ranks STEM and STEM-related occupations by "
                    "their cumulative change in full-time, year-round employment "
                    "between 2015 and 2025. The chart displays the largest increases "
                    "and decreases among occupations with both endpoint estimates.",
                    style={"fontSize": "13px", "color": "#59677a", "margin": "0 0 8px 4px"},
                ),
                style={"marginBottom": "6px"},
            ),
            html.Div(dcc.Graph(id="stem-employment-index"), style=card_style),
            html.Div(dcc.Graph(id="annual-employment-growth"), style=card_style),
            html.Div(dcc.Graph(id="annual-earnings-growth"), style=card_style),
            html.Div(
                html.P(
                    "Each point represents an occupation with comparable 2015 and 2025 "
                    "estimates for both outcomes. The dashed zero lines separate "
                    "occupations where employment and real earnings both improved, "
                    "both declined, or moved in opposite directions. Color represents "
                    "AI-exposure group and marker shape represents Census STEM category.",
                    style={"fontSize": "13px", "color": "#59677a", "margin": "0 0 8px 4px"},
                ),
                style={"marginBottom": "6px"},
            ),
            html.Div(dcc.Graph(id="employment-earnings-growth"), style=card_style),
            build_modeling_section(model_comparison, permutation_importance),
            html.Footer(
                "Sources: U.S. Census Bureau ACS 1-Year Estimates (B24124 and B24121); "
                "2010-to-2018 Census occupation crosswalk; 2018 Census STEM classification; "
                "Job Exposure Index; annual-average CPI-U. Employment measures full-time, "
                "year-round employment by occupation. Earnings are median earnings for "
                "full-time, year-round workers, expressed in 2025 dollars. The 2020 ACS "
                "1-Year estimate is unavailable; therefore, the 2021 growth observation "
                "is annualized over the two-year 2019–2021 interval. AI exposure is an "
                "occupation-level index held fixed across historical years. These "
                "descriptive patterns do not establish causation.",
                style={
                    "fontSize": "12px",
                    "lineHeight": "1.55",
                    "color": "#64748b",
                    "padding": "8px 2px 24px",
                },
            ),
        ],
    )

    @app.callback(
        Output("employment-index", "figure"),
        Output("earnings-index", "figure"),
        Output("stem-employment-index", "figure"),
        Output("annual-employment-growth", "figure"),
        Output("annual-earnings-growth", "figure"),
        Output("employment-earnings-growth", "figure"),
        Input("stem-filter", "value"),
    )
    def update(stem_group):
        return (
            chart_employment_index(employment_index, stem_group),
            chart_real_earnings_index(earnings_index, stem_group),
            chart_stem_employment_index(outcomes, stem_group),
            chart_annual_employment_growth(panel, stem_group),
            chart_annual_real_earnings_growth(panel, stem_group),
            chart_employment_vs_earnings_growth(outcomes, stem_group),
        )

    return app


def main():
    app = create_app()
    print("National AI Labor Market dashboard: http://127.0.0.1:8050")
    app.run(debug=False)


if __name__ == "__main__":
    main()
