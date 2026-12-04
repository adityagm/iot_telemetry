# Maritime IoT Fault Discovery & RMA Prediction (Goal-Organized Edition)

This repository cleanly separates the two operational goals into self-contained folders so each workflow can be run, audited, and maintained independently:

```text
maritime-iot-rma-by-goal/
├── README.md
├── requirements.txt
├── goal_1_rma_prediction/
│   ├── 01_target_labeling.py          # Right-censored RMA labels (separates sensor faults from sudden physical LSD)
│   ├── 02_rma_feature_engineering.py  # EWMA fault trajectories, reporting silence/drop rates & Empirical Bayes rates
│   ├── 03_train_and_score_rma.py      # Stratified training (~800 RMAs vs 300k fleet), prior recalibration & Red/Amber/Green zones
│   └── 04_evaluate_top_k.py           # Precision@Top-K operational queue evaluation & 30-day bounded C-Index
└── goal_2_fault_patterns_and_boxes/
    ├── 01_pattern_profiler.py         # Deduplication, multi-axis vector/scalar run lengths, MAD Z-scores & rare-event threshold calibration
    ├── 02_daily_fault_rollup.py       # Applies calibrated thresholds to classify pings & aggregate daily fault counts for Goal 1
    └── 03_plot_deviation_boxes.py     # Interactive Plotly sensor charts with healthy P05-P95 envelopes & red anomaly bounding boxes
```

---

## End-to-End Execution Order

1. **Goal 2 (`goal_2_fault_patterns_and_boxes/`):**
   * Run `01_pattern_profiler.py` on raw telemetry (`device_id`, `timestamp`, `accel_x`, `accel_y`, `accel_z`, `internal_temp`, `battery_voltage`) to extract stuck-at run lengths and calibrate thresholds for your ~800 RMA vs. ~300,000 fleet base rate.
   * Run `02_daily_fault_rollup.py` to output ping-level fault flags and daily fault counts (`cnt_accel`, `cnt_temp`, `cnt_batt`, `daily_msg_count`).
   * Run `03_plot_deviation_boxes.py` on sample RMA devices to visually audit the red deviation bounding boxes against the green healthy baseline.

2. **Goal 1 (`goal_1_rma_prediction/`):**
   * Run `01_target_labeling.py` on the daily counts + historical RMA table (`dim_rma_events`).
   * Run `02_rma_feature_engineering.py` to compute fast/slow EWMA fault loads, acceleration velocity, and heartbeat silence drop rates.
   * Run `03_train_and_score_rma.py` to classify all ~300,000 active devices into **In RMA Zone (Red)**, **Approaching RMA (Amber)**, or **Normal Zone (Green)**.
   * Run `04_evaluate_top_k.py` to verify `Precision@Top-200` / `Precision@Top-1000` on holdout data.
