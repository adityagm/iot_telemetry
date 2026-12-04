"""
Goal 2 - Step 1: Sensor Fault Pattern Profiling & Rare-Event Threshold Calibration.

Purpose:
- Deduplicates incoming telemetry packets (`device_id`, `timestamp`).
- Computes consecutive stuck-at run lengths (`{ch}_stuck_run`), rolling volatility (`{ch}_roll_std`),
  and wall-clock bounded Modified Z-scores (`{ch}_mod_z`) across both multi-axis vector channels
  (e.g., accelerometer `[x, y, z]`) and scalar channels (`temp`, `batt`).
- Calibrates optimal consecutive run-length thresholds (`k*`) against your ~800 RMA vs.
  ~300,000 fleet prevalence so alert volumes match operational triage capacity.
"""

from typing import Dict, List, Optional
from pyspark.sql import DataFrame, Column
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def deduplicate_telemetry(
    df_telemetry: DataFrame,
    device_col: str = "device_id",
    ts_col: str = "timestamp",
) -> DataFrame:
    """Removes duplicate packet retries before computing consecutive run lengths."""
    return (
        df_telemetry.withColumn(ts_col, F.col(ts_col).cast("timestamp"))
        .filter(F.col(device_col).isNotNull() & F.col(ts_col).isNotNull())
        .dropDuplicates([device_col, ts_col])
    )


def _exact_array_median(arr_col: Column) -> Column:
    """Computes exact median of a Spark array column, ignoring nulls."""
    sorted_arr = F.sort_array(F.filter(arr_col, lambda x: x.isNotNull()))
    n = F.size(sorted_arr)
    idx_low = ((n - F.lit(1)) / F.lit(2)).cast("int") + F.lit(1)
    idx_high = (n / F.lit(2)).cast("int") + F.lit(1)
    return F.when(n == 0, F.lit(None).cast("double")).otherwise(
        (F.element_at(sorted_arr, idx_low) + F.element_at(sorted_arr, idx_high)) / F.lit(2.0)
    )


def extract_sensor_fault_primitives(
    df_telemetry: DataFrame,
    channel_spec: Dict[str, List[str]],
    window_seconds: int = 86400,
    epsilon_map: Optional[Dict[str, float]] = None,
    device_col: str = "device_id",
    ts_col: str = "timestamp",
) -> DataFrame:
    """
    Extracts null-safe consecutive stuck-value run lengths, rolling volatility, and
    wall-clock bounded Modified Z-scores for scalar and multi-axis vector sensors.
    """
    epsilon_map = epsilon_map or {ch: 1e-5 for ch in channel_spec}
    df_clean = deduplicate_telemetry(df_telemetry, device_col=device_col, ts_col=ts_col).withColumn(
        "_ts_epoch", F.col(ts_col).cast("long")
    )

    w_ordered = Window.partitionBy(device_col).orderBy("_ts_epoch")
    w_time_rolling = (
        Window.partitionBy(device_col)
        .orderBy("_ts_epoch")
        .rangeBetween(-int(window_seconds), 0)
    )

    df_out = df_clean

    for ch_name, cols in channel_spec.items():
        eps = float(epsilon_map.get(ch_name, 1e-5))
        norm_col = f"{ch_name}_norm"

        if len(cols) == 1:
            c0 = F.col(cols[0]).cast("double")
            df_out = df_out.withColumn(norm_col, c0)
            prev_c0 = F.lag(c0, 1).over(w_ordered)
            any_null = c0.isNull() | prev_c0.isNull()
            step_dist = F.abs(c0 - prev_c0)
        else:
            cast_cols = [F.col(c).cast("double") for c in cols]
            sum_sq = sum((c * c for c in cast_cols))
            df_out = df_out.withColumn(norm_col, F.sqrt(sum_sq))

            any_null = F.lit(False)
            diff_sq_terms = []
            for c in cast_cols:
                prev_c = F.lag(c, 1).over(w_ordered)
                any_null = any_null | c.isNull() | prev_c.isNull()
                diff = c - prev_c
                diff_sq_terms.append(diff * diff)
            step_dist = F.sqrt(sum(diff_sq_terms))

        is_reset = F.when(any_null | (step_dist > F.lit(eps)), 1).otherwise(0)
        island_id = F.sum(is_reset).over(w_ordered)
        w_island = Window.partitionBy(device_col, island_id).orderBy("_ts_epoch")

        run_col = f"{ch_name}_stuck_run"
        std_col = f"{ch_name}_roll_std"
        z_col = f"{ch_name}_mod_z"
        p05_col = f"{ch_name}_p05"
        p95_col = f"{ch_name}_p95"

        df_out = (
            df_out.withColumn(
                run_col,
                F.when(F.col(norm_col).isNull(), 0).otherwise(F.row_number().over(w_island)),
            )
            .withColumn(std_col, F.coalesce(F.stddev(F.col(norm_col)).over(w_time_rolling), F.lit(0.0)))
            .withColumn("_win_vals", F.collect_list(F.col(norm_col)).over(w_time_rolling))
            .withColumn("_med", _exact_array_median(F.col("_win_vals")))
            .withColumn(
                "_abs_devs",
                F.transform(F.col("_win_vals"), lambda x: F.abs(x - F.col("_med"))),
            )
            .withColumn("_mad", _exact_array_median(F.col("_abs_devs")))
            .withColumn(
                z_col,
                F.when(
                    F.col(norm_col).isNull() | F.col("_med").isNull(),
                    F.lit(0.0),
                ).otherwise(
                    (F.lit(0.6745) * (F.col(norm_col) - F.col("_med")))
                    / (F.coalesce(F.col("_mad"), F.lit(0.0)) + F.lit(1e-5))
                ),
            )
            .withColumn(p05_col, F.expr(f"percentile_approx({norm_col}, 0.05)").over(w_time_rolling))
            .withColumn(p95_col, F.expr(f"percentile_approx({norm_col}, 0.95)").over(w_time_rolling))
            .drop("_win_vals", "_med", "_abs_devs", "_mad")
        )

    return df_out.drop("_ts_epoch")


def calibrate_thresholds_for_rare_events(
    df_primitives: DataFrame,
    df_device_events: DataFrame,
    channel_name: str,
    fleet_size: int = 300_000,
    expected_rma_count: int = 800,
    dataset_cutoff_date: str = "2026-10-31",
    eval_window_days: int = 30,
    candidate_k: Optional[List[int]] = None,
    zero_only_norm_max: Optional[float] = None,
) -> DataFrame:
    """
    Evaluates candidate consecutive-ping thresholds `k` over equal 30-day windows and
    projects expected alert volume and precision across the 300,000-device fleet.
    """
    candidate_k = candidate_k or [3, 5, 8, 10, 15, 20, 30, 50]
    run_col = f"{channel_name}_stuck_run"
    norm_col = f"{channel_name}_norm"
    cutoff_lit = F.lit(dataset_cutoff_date).cast("date")

    df_ev = df_device_events.withColumn("rma_date", F.col("rma_date").cast("date"))
    df_joined = df_primitives.withColumn("date", F.col("timestamp").cast("date")).join(
        df_ev, on="device_id", how="left"
    )

    is_rma = F.col("rma_date").isNotNull() & (F.col("rma_date") <= cutoff_lit)
    anchor_date = F.when(is_rma, F.col("rma_date")).otherwise(cutoff_lit)

    df_equal_window = df_joined.filter(
        (F.col("date") >= F.date_sub(anchor_date, eval_window_days))
        & (F.col("date") < anchor_date)
    ).withColumn("cohort_label", F.when(is_rma, 1).otherwise(0))

    effective_run = (
        F.when(F.col(norm_col) <= F.lit(zero_only_norm_max), F.col(run_col)).otherwise(0)
        if zero_only_norm_max is not None
        else F.col(run_col)
    )

    df_device_max = df_equal_window.groupBy("device_id", "cohort_label").agg(
        F.max(effective_run).alias("max_run_in_window")
    )

    stats = []
    for k in candidate_k:
        rows = (
            df_device_max.withColumn(
                "triggered", F.when(F.col("max_run_in_window") >= k, 1.0).otherwise(0.0)
            )
            .groupBy("cohort_label")
            .agg(F.avg("triggered").alias("trigger_rate"))
            .collect()
        )
        rates = {int(r["cohort_label"]): float(r["trigger_rate"]) for r in rows}
        fpr = rates.get(0, 0.0)
        recall = rates.get(1, 0.0)

        tp_fleet = recall * expected_rma_count
        fp_fleet = fpr * (fleet_size - expected_rma_count)
        total_alerts = tp_fleet + fp_fleet
        precision_ppv = tp_fleet / max(total_alerts, 1e-6)

        stats.append(
            (
                channel_name,
                int(k),
                round(recall * 100.0, 2),
                round(precision_ppv * 100.0, 2),
                int(round(total_alerts)),
                int(round(tp_fleet)),
            )
        )

    return df_primitives.sparkSession.createDataFrame(
        stats,
        [
            "channel",
            "threshold_k",
            "rma_recall_pct",
            "expected_precision_pct",
            "est_30d_fleet_alerts",
            "est_true_rmas_caught",
        ],
    )
