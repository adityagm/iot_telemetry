"""
Survival Model Validation & Executive KPI Evaluation Module.
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def compute_c_index_30d_pyspark(
    df_preds: DataFrame,
    label_col: str = "observed_time",
    censor_col: str = "event_occurred",
    pred_col: str = "predicted_rul_days",
    window_days: int = 30,
    num_partitions: int = 200,
) -> float:
    """Computes Harrell's Concordance Index in PySpark bounded to a 30-day event horizon."""
    df_clean = df_preds.select(
        F.col(label_col).cast("double").alias("T"),
        F.col(censor_col).cast("double").alias("E"),
        F.col(pred_col).cast("double").alias("pred"),
    ).repartition(num_partitions)

    df_i = (
        df_clean.filter(F.col("E") == 1.0)
        .withColumnRenamed("T", "T_i")
        .withColumnRenamed("pred", "pred_i")
        .select("T_i", "pred_i")
    )

    df_j = (
        df_clean.withColumnRenamed("T", "T_j")
        .withColumnRenamed("pred", "pred_j")
        .select("T_j", "pred_j")
    )

    join_condition = (F.col("T_i") < F.col("T_j")) & (
        F.col("T_j") <= F.col("T_i") + window_days
    )
    pairs_df = df_i.join(df_j, join_condition)

    scored_pairs = pairs_df.withColumn(
        "score",
        F.when(F.col("pred_i") < F.col("pred_j"), 1.0)
        .when(F.col("pred_i") == F.col("pred_j"), 0.5)
        .otherwise(0.0),
    )

    metrics = scored_pairs.agg(
        F.sum("score").alias("concordant_sum"),
        F.count("score").alias("total_pairs"),
    ).collect()[0]

    concordant_sum = metrics["concordant_sum"]
    total_pairs = metrics["total_pairs"]

    if not total_pairs or total_pairs == 0:
        raise ValueError(f"No comparable pairs found within the {window_days}-day window.")

    c_index = float(concordant_sum) / float(total_pairs)
    print(f"Evaluation Horizon:           {window_days} Days")
    print(f"Total 30-Day Pairs Evaluated: {total_pairs:,}")
    print(f"30-Day Bounded C-Index:       {c_index:.4f}")
    return c_index


def evaluate_operational_buckets(
    df_preds: DataFrame,
    red_rul_cutoff: float = 14.0,
    amber_rul_cutoff: float = 30.0,
) -> DataFrame:
    """Summarizes device volume, true 30-day RMA precision, and median actual days-to-event."""
    df_buckets = df_preds.withColumn(
        "risk_tier",
        F.when(F.col("predicted_rul_days") <= red_rul_cutoff, f"1_RED_CRITICAL (<={int(red_rul_cutoff)}d)")
        .when(F.col("predicted_rul_days") <= amber_rul_cutoff, f"2_AMBER_MONITOR (<={int(amber_rul_cutoff)}d)")
        .otherwise(f"3_GREEN_HEALTHY (>{int(amber_rul_cutoff)}d)"),
    ).withColumn(
        "actual_rma_within_30d",
        F.when((F.col("event_occurred") == 1.0) & (F.col("observed_time") <= 30.0), 1.0).otherwise(0.0),
    )

    summary = (
        df_buckets.groupBy("risk_tier")
        .agg(
            F.count("*").alias("total_device_days"),
            F.countDistinct("device_id").alias("distinct_devices"),
            F.sum("actual_rma_within_30d").alias("true_30d_rmas"),
            F.round(F.avg("actual_rma_within_30d") * 100.0, 2).alias("precision_30d_pct"),
            F.expr("percentile_approx(observed_time, 0.5)").alias("median_actual_days_to_event"),
        )
        .orderBy("risk_tier")
    )
    summary.show(truncate=False)
    return summary
