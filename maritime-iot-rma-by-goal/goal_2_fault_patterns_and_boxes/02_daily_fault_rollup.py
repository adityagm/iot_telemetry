"""
Goal 2 - Step 2: Apply Calibrated Thresholds & Roll Up Daily Fault Counts.

Purpose:
- Classifies every incoming telemetry ping (`{ch}_is_fault`, `{ch}_fault_pattern`) so
  anomalous intervals can be drawn as bounding boxes in Step 3.
- Aggregates daily fault counts (`cnt_accel`, `cnt_temp`, `cnt_batt`, `daily_msg_count`)
  that feed directly into Goal 1 (`01_target_labeling.py`).
"""

from typing import Dict
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def classify_pings_and_rollup_daily(
    df_primitives: DataFrame,
    fault_rules: Dict[str, Dict[str, float]],
) -> tuple[DataFrame, DataFrame]:
    """
    Parameters
    ----------
    df_primitives : DataFrame
        Output of `extract_sensor_fault_primitives` in `01_pattern_profiler.py`.
    fault_rules : dict
        Example:
        {
            "accel": {"max_stuck_run": 5, "zero_norm_max": 0.02, "max_mod_z": 4.0},
            "temp":  {"max_stuck_run": 10, "max_mod_z": 3.5},
            "batt":  {"max_stuck_run": 12, "max_mod_z": 3.5, "min_norm": 3.1},
        }

    Returns
    -------
    tuple[DataFrame, DataFrame]
        (df_ping_classified, df_daily_counts)
    """
    df_flagged = df_primitives.withColumn("date", F.col("timestamp").cast("date"))
    daily_aggs = [F.count("*").cast("double").alias("daily_msg_count")]

    for ch_name, rules in fault_rules.items():
        run_col = f"{ch_name}_stuck_run"
        z_col = f"{ch_name}_mod_z"
        norm_col = f"{ch_name}_norm"

        max_run = rules.get("max_stuck_run", 10)
        max_z = rules.get("max_mod_z", 3.5)
        zero_max = rules.get("zero_norm_max", None)
        min_norm = rules.get("min_norm", None)
        max_norm = rules.get("max_norm", None)

        stuck_cond = F.col(run_col) >= F.lit(max_run)
        if zero_max is not None:
            stuck_cond = stuck_cond & (F.col(norm_col) <= F.lit(zero_max))

        spike_cond = F.abs(F.col(z_col)) > F.lit(max_z)
        bounds_cond = F.lit(False)
        if min_norm is not None:
            bounds_cond = bounds_cond | (F.col(norm_col) < F.lit(min_norm))
        if max_norm is not None:
            bounds_cond = bounds_cond | (F.col(norm_col) > F.lit(max_norm))

        flag_col = f"{ch_name}_is_fault"
        pat_col = f"{ch_name}_fault_pattern"

        df_flagged = df_flagged.withColumn(
            pat_col,
            F.when(stuck_cond, F.lit(f"{ch_name.upper()}_STUCK_AT"))
            .when(bounds_cond, F.lit(f"{ch_name.upper()}_OUT_OF_BOUNDS"))
            .when(spike_cond, F.lit(f"{ch_name.upper()}_DRIFT_OR_SPIKE"))
            .otherwise(F.lit("HEALTHY")),
        ).withColumn(
            flag_col,
            F.when(F.col(pat_col) != "HEALTHY", 1).otherwise(0),
        )

        daily_aggs.append(F.sum(F.col(flag_col)).cast("double").alias(f"cnt_{ch_name}"))

    df_daily_counts = df_flagged.groupBy("device_id", "date").agg(*daily_aggs)
    return df_flagged, df_daily_counts
