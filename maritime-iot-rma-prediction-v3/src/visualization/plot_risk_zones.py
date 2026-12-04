"""
ISO 13374 Condition-Based Monitoring Risk Zone Visualization (Count-Based Edition).
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def build_interactive_risk_chart(
    df: pd.DataFrame,
    device_id: str = "DEV-CONTAINER-01",
    threshold_low: float = 0.30,
    threshold_high: float = 0.75,
) -> go.Figure:
    """Creates an interactive Plotly risk trajectory chart from count-based AFT predictions."""
    fig = go.Figure()
    x_col = "date" if "date" in df.columns else "time"
    x_min, x_max = df[x_col].min(), df[x_col].max()

    fig.add_shape(
        type="rect", x0=x_min, x1=x_max, y0=0.0, y1=threshold_low,
        fillcolor="rgba(76, 175, 80, 0.15)", line_width=0, layer="below",
    )
    fig.add_shape(
        type="rect", x0=x_min, x1=x_max, y0=threshold_low, y1=threshold_high,
        fillcolor="rgba(255, 193, 7, 0.15)", line_width=0, layer="below",
    )
    fig.add_shape(
        type="rect", x0=x_min, x1=x_max, y0=threshold_high, y1=1.0,
        fillcolor="rgba(244, 67, 54, 0.15)", line_width=0, layer="below",
    )

    fig.add_hline(
        y=threshold_low, line_dash="dash", line_color="#795548", line_width=1.5,
        annotation_text=f"Threshold 1: Normal -> Monitoring ({threshold_low:.2f})",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=threshold_high, line_dash="dash", line_color="#b71c1c", line_width=1.5,
        annotation_text=f"Threshold 2: Monitoring -> RMA ({threshold_high:.2f})",
        annotation_position="top right",
    )

    custom_cols = np.stack(
        (
            df["predicted_rul_days"],
            df["cnt_batt_30d"],
            df["cnt_temp_30d"],
            df["cnt_accel_30d"],
        ),
        axis=-1,
    )

    fig.add_trace(
        go.Scatter(
            x=df[x_col],
            y=df["risk_score_30d"],
            mode="lines",
            name="30-Day Failure Risk (EWMA Smoothed)",
            line=dict(color="#0277bd", width=2.5),
            customdata=custom_cols,
            hovertemplate=(
                "<b>Date:</b> %{x}<br>"
                "<b>30-Day Failure Risk:</b> %{y:.1%}<br>"
                "<b>Predicted RUL:</b> %{customdata[0]:.1f} Days<br>"
                "<extra>"
                "<b>Actual Faults (Trailing 30d):</b><br>"
                "• Battery Faults: %{customdata[1]:.0f}<br>"
                "• Temp Faults: %{customdata[2]:.0f}<br>"
                "• Accel Faults: %{customdata[3]:.0f}"
                "</extra>"
            ),
        )
    )

    for name, color in [
        ("Normal Zone", "rgba(76, 175, 80, 0.5)"),
        ("Monitoring Zone", "rgba(255, 193, 7, 0.5)"),
        ("RMA Zone", "rgba(244, 67, 54, 0.5)"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=[None], y=[None], mode="markers",
                marker=dict(size=12, color=color, shape="square"),
                name=name,
            )
        )

    fig.update_layout(
        title=dict(
            text=f"<b>Device Failure Probability vs. Time with Risk Zones</b><br><sup>Device ID: {device_id}</sup>",
            font=dict(size=16, family="Arial"),
            x=0.01,
            y=0.95,
        ),
        xaxis=dict(
            title="Time (Date / Cycles)",
            range=[x_min, x_max],
            showgrid=True,
            gridcolor="rgba(200, 200, 200, 0.3)",
        ),
        yaxis=dict(
            title="Probability",
            range=[0.0, 1.0],
            tickmode="array",
            tickvals=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            showgrid=True,
            gridcolor="rgba(200, 200, 200, 0.3)",
        ),
        hovermode="x unified",
        template="plotly_white",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255, 255, 255, 0.8)",
        ),
        margin=dict(l=50, r=50, t=90, b=50),
    )

    return fig
