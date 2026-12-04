"""
Goal 1 - Step 3: Stratified AFT Survival Training, Prior Recalibration & Zone Classification.

Purpose:
- Handles 375:1 class imbalance (~800 RMAs vs. ~300,000 field devices) by training on 100% of
  RMA devices plus a stratified sample of healthy devices, then recalibrating the Weibull
  scale parameter back to true fleet prevalence.
- Classifies every active device into:
    1. IN_RMA_ZONE (Red)       -> Imminent failure / active severe degradation
    2. APPROACHING_RMA (Amber) -> Escalating fault trajectory / early warning
    3. NORMAL_ZONE (Green)     -> Healthy baseline
"""

from typing import Tuple
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.ml.regression import AFTRegression, AFTSurvivalRegressionModel


def create_stratified_training_set(
    df_features: DataFrame,
    healthy_sample_fraction: float = 0.08,
    seed: int = 42,
) -> DataFrame:
    """
    Retains 100% of devices with `event_occurred == 1.0` (~800 RMAs) and samples
    `healthy_sample_fraction` (e.g. 8% -> ~24,000 devices) of censored devices.
    """
    rma_devices = (
        df_features.filter(F.col("event_occurred") == 1.0)
        .select("device_id")
        .distinct()
        .withColumn("_keep", F.lit(1))
    )

    healthy_devices = (
        df_features.select("device_id")
        .distinct()
        .join(rma_devices, on="device_id", how="left_anti")
        .sample(withReplacement=False, fraction=healthy_sample_fraction, seed=seed)
        .withColumn("_keep", F.lit(1))
    )

    selected_ids = rma_devices.unionByName(healthy_devices)
    return df_features.join(selected_ids, on="device_id", how="inner").drop("_keep")


def train_aft_survival_model(
    df_train_features: DataFrame,
    label_col: str = "observed_time",
    censor_col: str = "event_occurred",
    max_iter: int = 100,
) -> AFTSurvivalRegressionModel:
    """Fits PySpark AFTRegression model on the stratified training set."""
    aft = AFTRegression(
        featuresCol="features",
        labelCol=label_col,
        censorCol=censor_col,
        predictionCol="predicted_rul_log_scale",
        quantileProbabilities=[0.1, 0.5, 0.9],
        quantilesCol="rul_quantiles",
        maxIter=max_iter,
    )
    return aft.fit(df_train_features)


def score_and_classify_fleet_zones(
    aft_model: AFTSurvivalRegressionModel,
    df_features: DataFrame,
    healthy_sample_fraction: float = 0.08,
    horizon_days: float = 30.0,
    red_risk_cutoff: float = 0.75,
    amber_risk_cutoff: float = 0.30,
) -> DataFrame:
    """
    Scores active devices, recalibrates Weibull scale to true ~300k fleet prevalence,
    and assigns each device to IN_RMA_ZONE (Red), APPROACHING_RMA (Amber), or NORMAL_ZONE (Green).
    """
    df_preds = aft_model.transform(df_features)
    weibull_shape = 1.0 / float(aft_model.scale)
    scale_correction = float(healthy_sample_fraction) ** (-1.0 / weibull_shape)

    df_scored = (
        df_preds.withColumn("pessimistic_rul_days", F.col("rul_quantiles")[0] * F.lit(scale_correction))
        .withColumn("predicted_rul_days", F.col("rul_quantiles")[1] * F.lit(scale_correction))
        .withColumn("weibull_scale_cal", F.exp(F.col("predicted_rul_log_scale")) * F.lit(scale_correction))
        .withColumn(
            "risk_score_30d",
            1.0 - F.exp(-F.pow(F.lit(float(horizon_days)) / F.col("weibull_scale_cal"), F.lit(weibull_shape))),
        )
        .drop("weibull_scale_cal")
    )

    return (
        df_scored.withColumn(
            "rma_zone",
            F.when(F.col("risk_score_30d") >= F.lit(red_risk_cutoff), "1_IN_RMA_ZONE_RED")
            .when(F.col("risk_score_30d") >= F.lit(amber_risk_cutoff), "2_APPROACHING_RMA_AMBER")
            .otherwise("3_NORMAL_ZONE_GREEN"),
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
            .when(F.col("cnt_accel_30d") > 0, "ACCELEROMETER_FAULTS")
            .otherwise("HEARTBEAT_SILENCE"),
        )
    )


def save_model_fabric(aft_model: AFTSurvivalRegressionModel, model_path: str) -> None:
    aft_model.write().overwrite().save(model_path)


def load_model_safely(spark: SparkSession, model_path: str) -> AFTSurvivalRegressionModel:
    sc = spark.sparkContext
    uri = sc._jvm.java.net.URI(model_path)
    fs = sc._jvm.org.apache.hadoop.fs.FileSystem.get(uri, sc._jsc.hadoopConfiguration())
    hdfs_path = sc._jvm.org.apache.hadoop.fs.Path(model_path)
    if not fs.exists(hdfs_path) or len(fs.listStatus(hdfs_path)) == 0:
        raise FileNotFoundError(f"Missing or empty Spark ML model artifacts at: {model_path}")
    return AFTSurvivalRegressionModel.load(model_path)
