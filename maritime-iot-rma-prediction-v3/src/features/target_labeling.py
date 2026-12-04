"""
Target Labeling Module for Right-Censored Survival Analysis (Count-Based).

Technical Purpose:
------------------
Constructs `observed_time` (labelCol) and `event_occurred` (censorCol) required by PySpark's
Accelerated Failure Time (AFT) model using actual observed sensor fault counts.

Key Engineering Controls:
1. Programmatic Separation of Physical LSD vs. Hardware/Battery Failure:
   ~60% of maritime IoT RMAs stem from non-reporting or Lost/Damaged/Removed (LSD) units.
   External physical shocks (crane crush, theft) exhibit zero pre-event sensor degradation.
   By checking whether an RMA device logged >= `min_pre_rma_faults` in the lookback window
   before `rma_date`, sudden physical losses are cleanly right-censored (`event_occurred = 0.0`)
   at their exit date rather than polluting the failure hazard function.
2. Strict Positivity & Leakage Guardrails:
   - Excludes post-failure telemetry (`date >= rma_date`) to prevent target leakage.
   - Enforces `observed_time > 0` because log-linear AFT solves log(Y) = B^T X + sigma*W.
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def calculate_aft_labels_from_actual_counts(
    df_daily_counts: DataFrame,
    df_device_events: DataFrame,
    dataset_cutoff_date: str = "2026-10-31",
    pre_rma_lookback_days: int = 30,
    min_pre_rma_faults: int = 1,
) -> DataFrame:
    """
    Infers predictable hardware/battery RMAs vs. sudden physical LSD directly from
    actual pre-RMA sensor fault counts without requiring an explicit event_type column.

    Parameters
    ----------
    df_daily_counts : DataFrame
        Daily fault counts per device: ['device_id', 'date', 'cnt_accel', 'cnt_temp', 'cnt_batt'].
    df_device_events : DataFrame
        Historical RMA table: ['device_id', 'rma_date'] (rma_date is NULL for active devices).
    dataset_cutoff_date : str
        Max observation date ('YYYY-MM-DD') for the training/evaluation snapshot.
    pre_rma_lookback_days : int
        Number of days prior to `rma_date` inspected for precursor fault counts.
    min_pre_rma_faults : int
        Minimum total fault events required in lookback window to classify as internal failure (1.0).

    Returns
    -------
    DataFrame
        Sanitized telemetry DataFrame with `observed_time` (double > 0) and `event_occurred` (0.0/1.0).
    """
    df_cnt = (
        df_daily_counts.withColumn("date", F.col("date").cast("date"))
        .na.fill({"cnt_accel": 0.0, "cnt_temp": 0.0, "cnt_batt": 0.0})
        .withColumn(
            "total_raw_faults",
            F.col("cnt_batt") + F.col("cnt_temp") + F.col("cnt_accel"),
        )
    )
    df_ev = df_device_events.withColumn("rma_date", F.col("rma_date").cast("date"))
    cutoff_lit = F.lit(dataset_cutoff_date).cast("date")

    df_pre_rma = (
        df_cnt.join(df_ev.filter(F.col("rma_date").isNotNull()), on="device_id", how="inner")
        .filter(
            (F.col("date") >= F.date_sub(F.col("rma_date"), pre_rma_lookback_days))
            & (F.col("date") < F.col("rma_date"))
        )
        .groupBy("device_id")
        .agg(F.sum("total_raw_faults").alias("pre_rma_fault_sum"))
        .withColumn(
            "is_predictable_failure",
            F.when(F.col("pre_rma_fault_sum") >= F.lit(min_pre_rma_faults), 1.0).otherwise(0.0),
        )
        .select("device_id", "is_predictable_failure")
    )

    df_joined = df_cnt.join(df_ev, on="device_id", how="left").join(
        df_pre_rma, on="device_id", how="left"
    )

    df_labeled = df_joined.withColumn(
        "event_occurred",
        F.when(
            (F.col("rma_date").isNotNull())
            & (F.col("is_predictable_failure") == 1.0)
            & (F.col("date") < F.col("rma_date"))
            & (F.col("rma_date") <= cutoff_lit),
            1.0,
        ).otherwise(0.0),
    )

    effective_end_date = F.when(
        (F.col("rma_date").isNotNull()) & (F.col("rma_date") <= cutoff_lit),
        F.col("rma_date"),
    ).otherwise(cutoff_lit)

    df_labeled = df_labeled.withColumn(
        "observed_time",
        F.datediff(effective_end_date, F.col("date")).cast("double"),
    )

    df_valid = df_labeled.filter(
        (F.col("observed_time") > 0.0)
        & (F.col("date") <= cutoff_lit)
        & (F.col("rma_date").isNull() | (F.col("date") < F.col("rma_date")))
    ).drop("is_predictable_failure", "total_raw_faults")

    return df_valid
