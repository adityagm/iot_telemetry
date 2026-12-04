"""
Accelerated Failure Time (AFT) Survival Training, Weibull Risk Calibration & Fabric Lakehouse I/O.
"""

from typing import Tuple
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.ml.regression import AFTRegression, AFTSurvivalRegressionModel


def train_aft_model(
    df_model_input: DataFrame,
    label_col: str = "observed_time",
    censor_col: str = "event_occurred",
    max_iter: int = 100,
) -> Tuple[AFTSurvivalRegressionModel, DataFrame]:
    """Fits PySpark AFTRegression model and computes RUL quantiles + 30-day Weibull risk score."""
    aft = AFTRegression(
        featuresCol="features",
        labelCol=label_col,
        censorCol=censor_col,
        predictionCol="predicted_rul_log_scale",
        quantileProbabilities=[0.1, 0.5, 0.9],
        quantilesCol="rul_quantiles",
        maxIter=max_iter,
    )

    aft_model = aft.fit(df_model_input)
    df_scored = append_rul_and_risk_scores(aft_model, df_model_input)
    return aft_model, df_scored


def append_rul_and_risk_scores(
    aft_model: AFTSurvivalRegressionModel,
    df_features: DataFrame,
    horizon_days: float = 30.0,
) -> DataFrame:
    """Extracts RUL quantiles and 30-day failure risk probability natively in the JVM."""
    df_preds = aft_model.transform(df_features)
    weibull_shape = 1.0 / float(aft_model.scale)

    return (
        df_preds.withColumn("pessimistic_rul_days", F.col("rul_quantiles")[0])
        .withColumn("predicted_rul_days", F.col("rul_quantiles")[1])
        .withColumn("optimistic_rul_days", F.col("rul_quantiles")[2])
        .withColumn("weibull_scale", F.exp(F.col("predicted_rul_log_scale")))
        .withColumn(
            "risk_score_30d",
            1.0 - F.exp(-F.pow(F.lit(float(horizon_days)) / F.col("weibull_scale"), F.lit(weibull_shape))),
        )
        .drop("weibull_scale")
    )


def save_aft_model_fabric(aft_model: AFTSurvivalRegressionModel, model_path: str) -> None:
    """Saves AFTSurvivalRegressionModel to Microsoft Fabric Lakehouse Files/ directory."""
    aft_model.write().overwrite().save(model_path)
    print(f"AFT survival model saved successfully to: {model_path}")


def load_aft_model_safely(spark: SparkSession, model_path: str) -> AFTSurvivalRegressionModel:
    """Verifies Lakehouse folder is non-empty and contains valid Spark ML artifacts before loading."""
    sc = spark.sparkContext
    hadoop_conf = sc._jsc.hadoopConfiguration()
    uri = sc._jvm.java.net.URI(model_path)
    fs = sc._jvm.org.apache.hadoop.fs.FileSystem.get(uri, hadoop_conf)
    hdfs_path = sc._jvm.org.apache.hadoop.fs.Path(model_path)

    if not fs.exists(hdfs_path):
        raise FileNotFoundError(f"Model directory does not exist: {model_path}")

    statuses = fs.listStatus(hdfs_path)
    if len(statuses) == 0:
        raise ValueError(f"Model directory is empty: {model_path}")

    entries = {status.getPath().getName() for status in statuses}
    if not {"metadata", "data"}.issubset(entries):
        raise ValueError(
            f"Incomplete Spark ML artifacts in {model_path}. Expected 'metadata' and 'data', found: {entries}"
        )

    print(f"Verified non-empty model artifacts at {model_path}. Loading model...")
    return AFTSurvivalRegressionModel.load(model_path)
