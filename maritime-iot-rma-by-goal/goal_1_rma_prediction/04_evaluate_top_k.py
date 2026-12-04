"""
Goal 1 - Step 4: Operational Queue Evaluation (Precision@Top-K & Zone Summary).

Purpose:
- Evaluates model performance on a holdout snapshot across the full ~300,000 fleet using
  operational triage capacity (Top-200, Top-500, Top-1000) rather than misleading FPR metrics.
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def evaluate_precision_at_top_k(
    df_holdout_snapshot: DataFrame,
    k_values: list[int] | None = None,
) -> DataFrame:
    """
    Ranks all active devices on a single holdout scoring date by `risk_score_30d` descending
    and reports how many true 30-day RMAs are captured in the Top-K inspection queue.
    """
    k_values = k_values or [100, 200, 500, 1000, 2500]
    w_rank = Window.orderBy(F.col("risk_score_30d").desc())

    df_ranked = df_holdout_snapshot.withColumn(
        "actual_rma_30d",
        F.when((F.col("event_occurred") == 1.0) & (F.col("observed_time") <= 30.0), 1.0).otherwise(0.0),
    ).withColumn("risk_rank", F.row_number().over(w_rank))

    total_true_rmas = df_ranked.agg(F.sum("actual_rma_30d")).collect()[0][0] or 0.0

    results = []
    for k in k_values:
        row = (
            df_ranked.filter(F.col("risk_rank") <= int(k))
            .agg(
                F.count("*").alias("flagged"),
                F.sum("actual_rma_30d").alias("true_rmas_caught"),
            )
            .collect()[0]
        )
        caught = float(row["true_rmas_caught"] or 0.0)
        precision_pct = (caught / float(k)) * 100.0
        recall_pct = (caught / max(float(total_true_rmas), 1.0)) * 100.0
        results.append((int(k), int(caught), round(precision_pct, 2), round(recall_pct, 2)))

    df_summary = df_holdout_snapshot.sparkSession.createDataFrame(
        results,
        ["top_k_inspected", "true_30d_rmas_caught", "precision_at_k_pct", "fleet_rma_capture_pct"],
    )
    df_summary.show(truncate=False)
    return df_summary


def summarize_rma_zones(df_scored: DataFrame) -> DataFrame:
    """Summarizes device counts and actual 30-day RMA conversion across Red, Amber, and Green zones."""
    summary = (
        df_scored.withColumn(
            "actual_rma_30d",
            F.when((F.col("event_occurred") == 1.0) & (F.col("observed_time") <= 30.0), 1.0).otherwise(0.0),
        )
        .groupBy("rma_zone")
        .agg(
            F.countDistinct("device_id").alias("distinct_devices"),
            F.sum("actual_rma_30d").alias("true_30d_rmas"),
            F.round(F.avg("actual_rma_30d") * 100.0, 2).alias("zone_precision_pct"),
            F.round(F.avg("predicted_rul_days"), 1).alias("avg_predicted_rul_days"),
        )
        .orderBy("rma_zone")
    )
    summary.show(truncate=False)
    return summary
