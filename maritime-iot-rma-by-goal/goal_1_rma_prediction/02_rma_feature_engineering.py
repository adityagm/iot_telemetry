"""
Goal 1 - Step 2: RMA Feature Engineering (Fault Trajectories + Non-Performance Heartbeat Signals).

Purpose:
- Transforms daily sensor fault counts (`cnt_accel`, `cnt_temp`, `cnt_batt`) and daily message
  reporting counts (`daily_msg_count`) into smooth EWMA degradation trajectories, fault velocity,
  Empirical Bayes rates, and reporting silence ratios.
"""

from pyspark.sql import DataFrame, Column
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.feature import VectorAssembler


def _spark_ewma(col_name: str, window_spec: Window, alpha: float) -> Column:
    """Native Spark SQL Exponentially Weighted Moving Average over a sliding window."""
    vals_rev = F.reverse(F.collect_list(F.col(col_name).cast("double")).over(window_spec))
    decay = 1.0 - float(alpha)

    weighted_sum = F.aggregate(
        vals_rev,
        F.struct(F.lit(0.0).alias("acc"), F.lit(1.0).alias("w")),
        lambda state, x: F.struct(
            (state["acc"] + x * state["w"]).alias("acc"),
            (state["w"] * F.lit(decay)).alias("w"),
        ),
        lambda state: state["acc"],
    )

    weight_norm = F.aggregate(
        vals_rev,
        F.struct(F.lit(0.0).alias("w_sum"), F.lit(1.0).alias("w")),
        lambda state, _: F.struct(
            (state["w_sum"] + state["w"]).alias("w_sum"),
            (state["w"] * F.lit(decay)).alias("w"),
        ),
        lambda state: state["w_sum"],
    )

    return F.when(weight_norm > 0.0, weighted_sum / weight_norm).otherwise(0.0)


def build_rma_features(
    df_daily_counts: DataFrame,
    w_batt: float = 3.0,
    w_temp: float = 2.0,
    w_accel: float = 1.0,
    ewma_alpha_fast: float = 0.25,
    ewma_alpha_slow: float = 0.07,
    prior_alpha: float = 0.5,
    prior_beta: float = 30.0,
) -> DataFrame:
    """
    Assembles the `features` vector from daily sensor fault counts and optional `daily_msg_count`.
    """
    has_msg_col = "daily_msg_count" in df_daily_counts.columns

    df_base = df_daily_counts.na.fill({"cnt_accel": 0.0, "cnt_temp": 0.0, "cnt_batt": 0.0})
    if not has_msg_col:
        df_base = df_base.withColumn("daily_msg_count", F.lit(24.0))
    else:
        df_base = df_base.na.fill({"daily_msg_count": 0.0})

    df_load = df_base.withColumn(
        "weighted_fault_load",
        (F.lit(w_batt) * F.col("cnt_batt"))
        + (F.lit(w_temp) * F.col("cnt_temp"))
        + (F.lit(w_accel) * F.col("cnt_accel")),
    ).withColumn(
        "total_raw_faults",
        F.col("cnt_batt") + F.col("cnt_temp") + F.col("cnt_accel"),
    )

    w_7d = Window.partitionBy("device_id").orderBy("date").rowsBetween(-6, 0)
    w_30d = Window.partitionBy("device_id").orderBy("date").rowsBetween(-29, 0)
    w_90d = Window.partitionBy("device_id").orderBy("date").rowsBetween(-89, 0)
    w_unbounded = Window.partitionBy("device_id").orderBy("date").rowsBetween(Window.unboundedPreceding, 0)
    w_lag = Window.partitionBy("device_id").orderBy("date")

    df_smoothed = (
        df_load.withColumn("ewma_load_fast", _spark_ewma("weighted_fault_load", w_90d, ewma_alpha_fast))
        .withColumn("ewma_load_slow", _spark_ewma("weighted_fault_load", w_90d, ewma_alpha_slow))
        .withColumn("ewma_batt_fast", _spark_ewma("cnt_batt", w_90d, ewma_alpha_fast))
        .withColumn("ewma_temp_fast", _spark_ewma("cnt_temp", w_90d, ewma_alpha_fast))
        .withColumn("ewma_accel_fast", _spark_ewma("cnt_accel", w_90d, ewma_alpha_fast))
    )

    df_features = (
        df_smoothed
        .withColumn("cum_load_30d", F.sum("weighted_fault_load").over(w_30d))
        .withColumn("cum_load_90d", F.sum("weighted_fault_load").over(w_90d))
        .withColumn("cnt_batt_30d", F.sum("cnt_batt").over(w_30d))
        .withColumn("cnt_temp_30d", F.sum("cnt_temp").over(w_30d))
        .withColumn("cnt_accel_30d", F.sum("cnt_accel").over(w_30d))
        .withColumn(
            "fault_days_30d",
            F.sum(F.when(F.col("total_raw_faults") > 0, 1.0).otherwise(0.0)).over(w_30d),
        )
        .withColumn(
            "eb_fault_rate_30d",
            (F.lit(prior_alpha) + F.col("cum_load_30d")) / (F.lit(prior_beta) + 30.0),
        )
        .withColumn(
            "ewma_burst_ratio",
            (F.col("ewma_load_fast") + F.lit(0.05)) / (F.col("ewma_load_slow") + F.lit(0.05)),
        )
        .withColumn("ewma_fast_7d_lag", F.lag("ewma_load_fast", 7).over(w_lag))
        .withColumn(
            "ewma_velocity_7d",
            (F.col("ewma_load_fast") - F.coalesce(F.col("ewma_fast_7d_lag"), F.lit(0.0))) / 7.0,
        )
        # Non-performance heartbeat drop ratio (recent 7d avg messages vs 30d baseline)
        .withColumn("avg_msgs_7d", F.avg("daily_msg_count").over(w_7d))
        .withColumn("avg_msgs_30d", F.avg("daily_msg_count").over(w_30d))
        .withColumn(
            "heartbeat_retention_ratio",
            (F.col("avg_msgs_7d") + F.lit(0.5)) / (F.col("avg_msgs_30d") + F.lit(0.5)),
        )
        .withColumn(
            "silent_days_14d",
            F.sum(F.when(F.col("daily_msg_count") == 0, 1.0).otherwise(0.0)).over(
                Window.partitionBy("device_id").orderBy("date").rowsBetween(-13, 0)
            ),
        )
        .withColumn(
            "last_fault_date",
            F.max(F.when(F.col("total_raw_faults") > 0, F.col("date"))).over(w_unbounded),
        )
        .withColumn(
            "days_since_last_fault",
            F.coalesce(F.datediff(F.col("date"), F.col("last_fault_date")).cast("double"), F.lit(90.0)),
        )
        .na.fill(0.0)
    )

    feature_cols = [
        "ewma_load_fast",
        "ewma_load_slow",
        "ewma_batt_fast",
        "ewma_temp_fast",
        "ewma_accel_fast",
        "cum_load_30d",
        "cum_load_90d",
        "fault_days_30d",
        "eb_fault_rate_30d",
        "ewma_burst_ratio",
        "ewma_velocity_7d",
        "heartbeat_retention_ratio",
        "silent_days_14d",
        "days_since_last_fault",
    ]
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    return assembler.transform(df_features)
