"""
End-to-End Training, Validation & Microsoft Fabric Batch Inference Script (Count-Based).
"""

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from src.features.target_labeling import calculate_aft_labels_from_actual_counts
from src.features.count_feature_engineering import build_count_based_rma_features
from src.models.train_aft_survival import (
    train_aft_model,
    append_rul_and_risk_scores,
    save_aft_model_fabric,
    load_aft_model_safely,
)
from src.models.evaluate_cindex import compute_c_index_30d_pyspark, evaluate_operational_buckets


def run_training_and_validation(
    df_daily_counts: DataFrame,
    df_device_events: DataFrame,
    train_cutoff: str = "2026-06-30",
    full_cutoff: str = "2026-10-31",
    model_save_path: str = "Files/models/aft_rul/latest",
):
    df_train_labeled = calculate_aft_labels_from_actual_counts(
        df_daily_counts=df_daily_counts.filter(F.col("date") <= train_cutoff),
        df_device_events=df_device_events,
        dataset_cutoff_date=train_cutoff,
    )
    df_train_features = build_count_based_rma_features(df_train_labeled)

    df_full_labeled = calculate_aft_labels_from_actual_counts(
        df_daily_counts=df_daily_counts,
        df_device_events=df_device_events,
        dataset_cutoff_date=full_cutoff,
    )
    df_full_features = build_count_based_rma_features(df_full_labeled)
    df_test_features = df_full_features.filter(F.col("date") > train_cutoff)

    aft_model, _ = train_aft_model(df_train_features)

    df_test_preds = append_rul_and_risk_scores(aft_model, df_test_features)
    c_index_30d = compute_c_index_30d_pyspark(df_test_preds, window_days=30)
    evaluate_operational_buckets(df_test_preds)

    final_model, _ = train_aft_model(df_full_features)
    save_aft_model_fabric(final_model, model_save_path)
    return final_model, c_index_30d


def run_daily_fleet_inference(
    spark: SparkSession,
    df_trailing_90d_counts: DataFrame,
    df_active_devices: DataFrame,
    scoring_date: str,
    model_path: str = "Files/models/aft_rul/latest",
    red_rul_cutoff: float = 14.0,
    amber_rul_cutoff: float = 30.0,
):
    aft_model = load_aft_model_safely(spark, model_path)

    score_dt = F.lit(scoring_date).cast("date")
    df_active_cnt = (
        df_trailing_90d_counts.withColumn("date", F.col("date").cast("date"))
        .join(df_active_devices.select("device_id").distinct(), on="device_id", how="inner")
        .filter((F.col("date") >= F.date_sub(score_dt, 89)) & (F.col("date") <= score_dt))
    )

    df_features = build_count_based_rma_features(df_active_cnt)
    df_today = df_features.filter(F.col("date") == score_dt)
    df_scored = append_rul_and_risk_scores(aft_model, df_today)

    df_gold_snapshot = (
        df_scored.withColumn(
            "rma_status",
            F.when(F.col("predicted_rul_days") <= red_rul_cutoff, "RED_CANDIDATE_FOR_RMA")
            .when(F.col("predicted_rul_days") <= amber_rul_cutoff, "AMBER_APPROACHING_RMA")
            .otherwise("GREEN_NORMAL"),
        )
        .withColumn(
            "primary_fault_driver",
            F.when(
                (F.col("cnt_batt_30d") >= F.col("cnt_temp_30d"))
                & (F.col("cnt_batt_30d") >= F.col("cnt_accel_30d")),
                "BATTERY_FAULTS",
            )
            .when(
                (F.col("cnt_temp_30d") >= F.col("cnt_batt_30d"))
                & (F.col("cnt_temp_30d") >= F.col("cnt_accel_30d")),
                "TEMPERATURE_FAULTS",
            )
            .otherwise("ACCELEROMETER_FAULTS"),
        )
        .select(
            "device_id",
            F.col("date").alias("score_date"),
            "rma_status",
            F.round("predicted_rul_days", 1).alias("predicted_rul_days"),
            F.round("pessimistic_rul_days", 1).alias("pessimistic_rul_days"),
            F.round("risk_score_30d", 4).alias("risk_score_30d"),
            F.round("ewma_load_fast", 3).alias("ewma_load_fast"),
            "primary_fault_driver",
            "cnt_batt_30d",
            "cnt_temp_30d",
            "cnt_accel_30d",
        )
    )

    df_gold_snapshot.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(
        "gold_device_rma_scores"
    )

    df_flagged_ids = df_gold_snapshot.filter(F.col("rma_status") != "GREEN_NORMAL").select("device_id")
    df_all_scored_90d = append_rul_and_risk_scores(aft_model, df_features)
    df_gold_trajectories = df_all_scored_90d.join(df_flagged_ids, on="device_id", how="inner").select(
        "device_id",
        "date",
        "risk_score_30d",
        "predicted_rul_days",
        "ewma_load_fast",
        "cnt_batt_30d",
        "cnt_temp_30d",
        "cnt_accel_30d",
    )
    df_gold_trajectories.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(
        "gold_flagged_device_trajectories"
    )

    return df_gold_snapshot, df_gold_trajectories
