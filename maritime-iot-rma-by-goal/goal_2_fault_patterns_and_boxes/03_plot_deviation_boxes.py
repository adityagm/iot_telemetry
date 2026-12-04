"""
Goal 2 - Step 3: Draw Bounding Boxes Where Sensor Signals Deviate from Healthy Baseline.

Purpose:
- Plots raw/vector-norm sensor telemetry alongside its healthy rolling baseline envelope (P05-P95).
- Merges contiguous anomalous pings into start/end bounding rectangles (`[t_start, t_end]`)
  annotated with the dominant fault pattern (`STUCK_AT`, `DRIFT_OR_SPIKE`, `OUT_OF_BOUNDS`).
"""

import pandas as pd
import plotly.graph_objects as go


def extract_anomaly_boxes(
    df: pd.DataFrame,
    time_col: str,
    signal_col: str,
    fault_flag_col: str,
    pattern_label_col: str,
    y_pad_fraction: float = 0.08,
) -> list[dict]:
    """Merges contiguous anomalous points into bounding-box coordinates (x0, x1, y0, y1)."""
    df_sorted = df.sort_values(time_col).reset_index(drop=True)
    is_fault = df_sorted[fault_flag_col].astype(bool)

    block_id = (is_fault != is_fault.shift(1)).cumsum()
    fault_blocks = df_sorted[is_fault].groupby(block_id)

    y_span = max(df_sorted[signal_col].max() - df_sorted[signal_col].min(), 1e-3)
    pad = y_span * y_pad_fraction

    boxes = []
    for _, grp in fault_blocks:
        dominant_pattern = grp[pattern_label_col].mode().iloc[0]
        boxes.append(
            {
                "x0": grp[time_col].iloc[0],
                "x1": grp[time_col].iloc[-1],
                "y0": float(grp[signal_col].min() - pad),
                "y1": float(grp[signal_col].max() + pad),
                "duration_pings": len(grp),
                "pattern": dominant_pattern,
            }
        )
    return boxes


def plot_signal_with_deviation_boxes(
    df: pd.DataFrame,
    device_id: str,
    time_col: str = "timestamp",
    signal_col: str = "temp_norm",
    healthy_low_col: str = "temp_p05",
    healthy_high_col: str = "temp_p95",
    fault_flag_col: str = "temp_is_fault",
    pattern_label_col: str = "temp_fault_pattern",
) -> go.Figure:
    """
    Renders an interactive Plotly chart with the healthy rolling envelope in green and
    red bounding boxes highlighting every interval where the sensor signal deviates.
    """
    fig = go.Figure()

    # 1. Healthy baseline envelope (P05 - P95)
    fig.add_trace(
        go.Scatter(
            x=pd.concat([df[time_col], df[time_col][::-1]]),
            y=pd.concat([df[healthy_high_col], df[healthy_low_col][::-1]]),
            fill="toself",
            fillcolor="rgba(46, 125, 50, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="Healthy Baseline Envelope (P05–P95)",
        )
    )

    # 2. Sensor signal trace
    fig.add_trace(
        go.Scatter(
            x=df[time_col],
            y=df[signal_col],
            mode="lines+markers",
            marker=dict(size=4, color="#1565c0"),
            line=dict(color="#1565c0", width=1.8),
            name=f"{signal_col} Telemetry",
        )
    )

    # 3. Red bounding boxes around contiguous fault intervals
    boxes = extract_anomaly_boxes(
        df, time_col, signal_col, fault_flag_col, pattern_label_col
    )

    for idx, box in enumerate(boxes, start=1):
        x0, x1 = box["x0"], box["x1"]
        if x0 == x1:
            x0 = x0 - pd.Timedelta(minutes=15)
            x1 = x1 + pd.Timedelta(minutes=15)

        fig.add_shape(
            type="rect",
            xref="x",
            yref="y",
            x0=x0,
            x1=x1,
            y0=box["y0"],
            y1=box["y1"],
            line=dict(color="#d32f2f", width=2, dash="solid"),
            fillcolor="rgba(211, 47, 47, 0.18)",
            layer="above",
        )

        fig.add_annotation(
            x=x0,
            y=box["y1"],
            text=f"<b>#{idx}: {box['pattern']}</b> ({box['duration_pings']} pings)",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font=dict(size=10, color="#b71c1c"),
            bgcolor="rgba(255, 235, 238, 0.85)",
            bordercolor="#d32f2f",
            borderwidth=1,
        )

    fig.update_layout(
        title=f"<b>{signal_col} Deviation Bounding Boxes</b> — Device: {device_id}",
        xaxis_title="Timestamp",
        yaxis_title=f"{signal_col} Signal Value",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
