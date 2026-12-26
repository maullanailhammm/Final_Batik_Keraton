"""Interactive Plotly visualizations styled for the BatikLens heritage theme."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.graph_objects as go

PALETTE = {
    "sogan": "#6B4423",
    "sogan_dark": "#4E3018",
    "gold": "#9C7A3C",
    "indigo": "#2B3A4A",
    "sand_bar": "#BFA98A",
    "ivory": "#F8F4EC",
    "paper": "#FFFDF9",
    "grid": "#E5DAC7",
    "ink": "#231F1A",
    "muted": "#5C5347",
}

_BASE_LAYOUT = dict(
    paper_bgcolor=PALETTE["paper"],
    plot_bgcolor=PALETTE["paper"],
    font=dict(family="Segoe UI, Arial, sans-serif", color=PALETTE["ink"], size=12),
    margin=dict(l=16, r=24, t=42, b=36),
)


def plot_probability_distribution(
    probabilities: Dict[str, float],
    predicted_label: str,
) -> go.Figure:
    """Horizontal bar chart displaying softmax probability for all four classes."""
    ordered = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=False)
    labels = [item[0] for item in ordered]
    values = [item[1] * 100.0 for item in ordered]
    colors = [
        PALETTE["sogan"] if lbl == predicted_label else PALETTE["sand_bar"]
        for lbl in labels
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker=dict(color=colors, line=dict(color=PALETTE["sogan_dark"], width=0.6)),
                text=[f"{v:.2f}%" for v in values],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Probability: %{x:.4f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(
            text="Class Probability Distribution",
            font=dict(family="Georgia, serif", size=15, color=PALETTE["ink"]),
            x=0.0,
        ),
        height=280,
        xaxis=dict(
            title="Softmax Probability (%)",
            range=[0, 114],
            gridcolor=PALETTE["grid"],
            zerolinecolor=PALETTE["grid"],
        ),
        yaxis=dict(title=""),
        showlegend=False,
    )
    return fig


def plot_per_class_metrics(per_class_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing precision, recall, F1, and specificity per motif."""
    fig = go.Figure()
    series = [
        ("precision", "Precision", PALETTE["sogan"]),
        ("recall", "Recall", PALETTE["gold"]),
        ("f1", "F1-score", PALETTE["indigo"]),
        ("specificity", "Specificity", PALETTE["sand_bar"]),
    ]
    for col, label, color in series:
        fig.add_trace(
            go.Bar(
                name=label,
                x=per_class_df["label"],
                y=per_class_df[col] * 100.0,
                marker_color=color,
                hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y:.2f}}%<extra></extra>",
            )
        )
    fig.update_layout(
        **_BASE_LAYOUT,
        barmode="group",
        height=360,
        title=dict(
            text="Per-Class Performance on Holdout Test Set (n = 187)",
            font=dict(family="Georgia, serif", size=15, color=PALETTE["ink"]),
            x=0.0,
        ),
        yaxis=dict(title="Score (%)", range=[70, 102], gridcolor=PALETTE["grid"]),
        xaxis=dict(title="Motif Class"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_experiment_comparison(exp_df: pd.DataFrame, metric_col: str = "accuracy") -> go.Figure:
    """Grouped bar chart comparing CNN, MobileNetV2, and VGG16 across Scenarios 1–3."""
    metric_titles = {
        "accuracy": "Test Accuracy (%)",
        "macro_f1": "Macro F1-score (%)",
        "macro_auc": "Macro ROC-AUC (%)",
        "validation_accuracy": "Validation Accuracy (%)",
    }
    scenario_labels = {
        1: "Scenario 1: Original",
        2: "Scenario 2: Augmentation",
        3: "Scenario 3: CLAHE + Aug",
    }
    model_colors = {
        "CNN dasar": PALETTE["sand_bar"],
        "VGG16": PALETTE["indigo"],
        "MobileNetV2": PALETTE["sogan"],
    }

    fig = go.Figure()
    for model_name in ["CNN dasar", "VGG16", "MobileNetV2"]:
        sub = exp_df.loc[exp_df["model"] == model_name].sort_values("scenario")
        if sub.empty:
            continue
        fig.add_trace(
            go.Bar(
                name=model_name,
                x=[scenario_labels.get(int(s), f"Scenario {s}") for s in sub["scenario"]],
                y=sub[metric_col] * 100.0,
                marker_color=model_colors.get(model_name, PALETTE["gold"]),
                text=[f"{v * 100:.2f}%" for v in sub[metric_col]],
                textposition="outside",
                hovertemplate=(
                    f"<b>{model_name}</b><br>%{{x}}<br>"
                    f"{metric_titles.get(metric_col, metric_col)}: %{{y:.2f}}%<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        **_BASE_LAYOUT,
        barmode="group",
        height=390,
        title=dict(
            text=f"Architecture Comparison Across Experimental Scenarios — {metric_titles.get(metric_col, metric_col)}",
            font=dict(family="Georgia, serif", size=15, color=PALETTE["ink"]),
            x=0.0,
        ),
        yaxis=dict(
            title=metric_titles.get(metric_col, metric_col),
            range=[65, 105],
            gridcolor=PALETTE["grid"],
        ),
        xaxis=dict(title=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_split_distribution(split_dist_df: pd.DataFrame) -> go.Figure:
    """Stacked bar chart showing training, validation, and testing counts per class."""
    fig = go.Figure()
    for col, label, color in [
        ("training", "Training", PALETTE["indigo"]),
        ("validation", "Validation", PALETTE["gold"]),
        ("testing", "Testing", PALETTE["sogan"]),
    ]:
        fig.add_trace(
            go.Bar(
                name=label,
                x=split_dist_df["label"],
                y=split_dist_df[col],
                marker_color=color,
                text=split_dist_df[col],
                textposition="inside",
                hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y}} images<extra></extra>",
            )
        )
    fig.update_layout(
        **_BASE_LAYOUT,
        barmode="stack",
        height=340,
        title=dict(
            text="Dataset Partition Distribution (Total = 1,799 Images)",
            font=dict(family="Georgia, serif", size=15, color=PALETTE["ink"]),
            x=0.0,
        ),
        yaxis=dict(title="Image Count", gridcolor=PALETTE["grid"]),
        xaxis=dict(title="Motif Class"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig
