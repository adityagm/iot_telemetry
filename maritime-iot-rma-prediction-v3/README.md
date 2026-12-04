# Maritime IoT Predictive Maintenance & RMA Risk Framework (Actual Fault Counts Edition)

An end-to-end Machine Learning and Survival Analysis pipeline built in PySpark and Plotly to predict Remaining Useful Life (RUL) and identify Return Merchandise Authorization (RMA) candidates across large-scale IoT fleets (260,000+ maritime asset tracking devices) using **direct observed sensor fault counts** rather than upstream black-box sensor probabilities.

---

## 1. Executive & Architectural Overview

In maritime container and asset tracking, hardware failures manifest either as progressive sensor degradation or sudden operational blackouts (non-reporting / lost-damaged-removed units, representing ~60% of historical RMAs). 

This count-based framework eliminates cascading upstream model dependencies by operating directly on daily actual fault counts (`cnt_accel`, `cnt_temp`, `cnt_batt`):

1. **Severity-Weighted Daily Fault Load ($L_t$):** Combines discrete fault counts using hardware criticality weights.
2. **True Exponential Smoothing (EWMA) + Empirical Bayes Shrinkage:** Applies recursive exponential decay ($H_t = \alpha L_t + (1 - \alpha) H_{t-1}$) alongside Gamma-Poisson Empirical Bayes smoothing to suppress transient environmental shocks while preserving recent acceleration.
3. **Right-Censored Target Labeling (`target_labeling.py`):** Infers predictable internal hardware/battery RMAs (`event_occurred = 1.0`) vs. sudden external physical LSD losses (`event_occurred = 0.0`) from pre-RMA fault activity.
4. **Accelerated Failure Time (AFT) Survival Regression (`train_aft_survival.py`):** Fits a parametric Weibull AFT survival model in PySpark MLlib to estimate median Remaining Useful Life ($\text{RUL}_{50\%}$) and pessimistic bounds ($\text{RUL}_{10\%}$).
5. **Bounded 30-Day Concordance Evaluation (`evaluate_cindex.py`):** Evaluates pairwise ranking accuracy strictly within a 30-day voyage horizon ($T_j - T_i \le 30$).
6. **ISO 13374 Risk Zone Visualization (`plot_risk_zones.py`):** Converts Weibull survival curves into a $[0, 1]$ 30-day failure probability curve with Normal ($<0.30$), Monitoring ($0.30-0.75$), and RMA ($\ge 0.75$) bands and sensor count tooltips.

---

## 2. Mathematical Foundations

### A. Severity-Weighted Daily Fault Load ($L_t$)
Raw fault events differ in physical criticality across subsystems (rapid battery drain leads to complete telemetry loss, whereas minor accelerometer shocks may be transient handling noise):

$$L_t = w_B \cdot C_B^{(t)} + w_T \cdot C_T^{(t)} + w_A \cdot C_A^{(t)}$$

Default domain initialization: $w_B = 3.0$, $w_T = 2.0$, $w_A = 1.0$.

### B. True Exponentially Weighted Moving Average (EWMA) Smoothing
Unlike unweighted rolling averages (`AVG` over 30 or 90 days) that treat Day $t-89$ identically to Day $t-1$, true EWMA applies geometric decay across the trailing 90-day window:

$$H_t = \alpha \cdot L_t + (1 - \alpha) \cdot H_{t-1} = \frac{\sum_{k=0}^{89} (1 - \alpha)^k L_{t-k}}{\sum_{k=0}^{89} (1 - \alpha)^k}$$

* **Fast EWMA ($\alpha = 0.25$, ~7-day half-life):** Reacts rapidly to acute battery drain or thermal escalation.
* **Slow EWMA ($\alpha = 0.07$, ~30-day half-life):** Tracks sustained baseline hardware wear.
* **Burst Ratio ($H_{\text{fast}} / H_{\text{slow}}$):** Detects sudden regime shifts where recent fault intensity spikes above historical baseline.

### C. Empirical Bayes Smoothed Fault Rate ($\hat{\lambda}_{30\text{d}}$)
To prevent newly deployed devices or sparse-reporting containers from exhibiting erratic rates, 30-day cumulative fault loads are shrunk toward the fleet prior ($\alpha_0 / \beta_0$) via Gamma-Poisson conjugacy:

$$\hat{\lambda}_{30\text{d}}^{(t)} = \frac{\alpha_0 + \sum_{\tau=t-29}^{t} L_\tau}{\beta_0 + 30}$$

### D. Accelerated Failure Time (AFT) & Weibull 30-Day Risk Score
Failure duration $Y$ is modeled log-linearly against the engineered count feature vector $\mathbf{X}$:

$$\log(Y) = \boldsymbol{\beta}^T \mathbf{X} + \sigma W$$

From the fitted Weibull scale parameter $\eta_t = \exp(\boldsymbol{\beta}^T \mathbf{X}_t)$ and shape parameter $k = 1 / \sigma$, the probability of failure within a 30-day voyage window ($R_t \in [0, 1]$) is:

$$R_t = P(Y \le 30 \mid \mathbf{X}_t) = 1 - \exp\left(-\left(\frac{30}{\eta_t}\right)^k\right)$$

---

## 3. Repository Structure

```text
maritime-iot-rma-prediction-v3/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── target_labeling.py           # Right-censored labelCol & censorCol from actual pre-RMA counts
│   │   └── count_feature_engineering.py # True EWMA smoothing, Empirical Bayes rates & count features
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train_aft_survival.py        # PySpark AFTRegression, Weibull 30d risk & Fabric Lakehouse I/O
│   │   └── evaluate_cindex.py           # Distributed 30-day bounded Harrell's C-Index & operational tiers
│   └── visualization/
│       ├── __init__.py
│       └── plot_risk_zones.py           # Interactive Plotly ISO 13374 risk zone chart with count tooltips
└── notebooks/
    └── rma_count_pipeline_quickstart.py # End-to-end training, validation & Fabric batch inference
```

---

## 4. Quick Start & Fabric Deployment

```python
from src.features.target_labeling import calculate_aft_labels_from_actual_counts
from src.features.count_feature_engineering import build_count_based_rma_features
from src.models.train_aft_survival import train_aft_model, save_aft_model_fabric
from src.models.evaluate_cindex import compute_c_index_30d_pyspark

# 1. Construct right-censored survival labels from actual pre-RMA fault counts
df_labeled = calculate_aft_labels_from_actual_counts(
    df_daily_counts=spark.table("silver_daily_sensor_fault_counts"),
    df_device_events=spark.table("dim_rma_events"),
    dataset_cutoff_date="2026-10-31",
    pre_rma_lookback_days=30,
    min_pre_rma_faults=1,
)

# 2. Compute EWMA-smoothed fault trajectories & assemble feature vector
df_features = build_count_based_rma_features(df_labeled)

# 3. Train AFT model & persist to Microsoft Fabric Lakehouse Files
aft_model, _ = train_aft_model(df_features)
save_aft_model_fabric(aft_model, "Files/models/aft_rul/latest")
```
