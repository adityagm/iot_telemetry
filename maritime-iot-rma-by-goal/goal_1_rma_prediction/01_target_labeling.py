"""
Goal 1 - Step 1: Right-Censored Target Labeling for RMA Survival Prediction.

Purpose:
- Separates predictable hardware/non-performance RMAs (`event_occurred = 1.0`) from sudden
  external physical losses (crane crush, theft, ocean loss) by checking whether an RMA unit
  exhibited precursor sensor faults or reporting drop-off in the 30 days prior to `rma_date`.
- Enforces strict temporal cutoff guardrails to prevent post-RMA data leakage.
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def build_rma_survival_labels(
    df_daily_counts: DataFrame,
    df_device_events: DataFrame,
    dataset_cutoff_date: str = "2026-10-31",
    pre_rma_lookback_days: int = 30,
    min_pre_rma_faults: int = 1,
) -> DataFrame:
    """
    Constructs `observed_time` (days to event/censoring) and `event_occurred` (1.0 = predictable RMA, 0.0 = censored).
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

    return df_labeled.filter(
        (F.col("observed_time") > 0.0)
        & (F.col("date") <= cutoff_lit)
        & (F.col("rma_date").isNull() | (F.col("date") < F.col("rma_date")))
    ).drop("is_predictable_failure", "total_raw_faults")
