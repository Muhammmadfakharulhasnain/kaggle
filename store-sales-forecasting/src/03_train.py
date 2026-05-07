# =============================================================================
# 03_train.py  —  Model Training
# =============================================================================
# PURPOSE:
#   Train a LightGBM model on the engineered features.
#   Evaluate it using a TIME-BASED validation split.
#   Save the trained model to disk.
#
# WHY LIGHTGBM?
#   - Handles large tabular datasets very efficiently
#   - Natively handles NaN values (important for lag features at series start)
#   - Gradient boosted trees consistently win Kaggle tabular competitions
#   - Fast training compared to XGBoost, especially on CPUs
#
# WHY TIME-BASED SPLIT?
#   We NEVER randomly shuffle time series data for validation.
#   If we did, we'd be "predicting the past using the future" in validation,
#   which gives falsely optimistic scores that don't reflect real performance.
#   Instead: train on older data, validate on the most recent period.
# =============================================================================

import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
import os
from sklearn.metrics import mean_squared_error

PROCESSED = os.path.join("data", "processed")
MODELS    = "models"
os.makedirs(MODELS, exist_ok=True)

# =============================================================================
# 1. LOAD FEATURES
# =============================================================================

print("Loading features...")

train_fe = pd.read_csv(os.path.join(PROCESSED, "train_features.csv"), parse_dates=["date"])

with open(os.path.join(PROCESSED, "feature_cols.txt")) as f:
    FEATURE_COLS = f.read().splitlines()

print(f"Train shape: {train_fe.shape}")
print(f"Features   : {len(FEATURE_COLS)}")

# =============================================================================
# 2. TIME-BASED TRAIN / VALIDATION SPLIT
# =============================================================================
# WHY this specific split?
#   The test set covers the last 15 days of data (Aug 16–31, 2017).
#   We mimic this by using the LAST 15 DAYS OF TRAINING as our validation set.
#   This way, the validation RMSLE is a reliable proxy for leaderboard score.

VAL_DAYS = 15  # Must match the test set horizon

cutoff_date = train_fe['date'].max() - pd.Timedelta(days=VAL_DAYS)

train_data = train_fe[train_fe['date'] <= cutoff_date]
val_data   = train_fe[train_fe['date'] >  cutoff_date]

print(f"\nTrain period : {train_data['date'].min().date()}  →  {train_data['date'].max().date()}")
print(f"Val period   : {val_data['date'].min().date()}  →  {val_data['date'].max().date()}")
print(f"Train rows   : {len(train_data):,}")
print(f"Val rows     : {len(val_data):,}")

X_train = train_data[FEATURE_COLS]
y_train = train_data['sales']          # Already log1p transformed

X_val   = val_data[FEATURE_COLS]
y_val   = val_data['sales']

# =============================================================================
# 3. LIGHTGBM DATASETS
# =============================================================================
# LightGBM uses its own Dataset format internally for efficiency.
# It handles NaN values automatically — no need to impute.

print("\nCreating LightGBM datasets...")

dtrain = lgb.Dataset(X_train, label=y_train,
                     feature_name=FEATURE_COLS,
                     free_raw_data=False)

dval   = lgb.Dataset(X_val, label=y_val,
                     feature_name=FEATURE_COLS,
                     free_raw_data=False,
                     reference=dtrain)   # reference=dtrain ensures same encoding

# =============================================================================
# 4. HYPERPARAMETERS
# =============================================================================
# These are sensible starting defaults. After getting your baseline score,
# tune these using Optuna or manual search.
#
# Key parameters explained:
#   objective      = regression with L1 loss (robust to outliers)
#   metric         = rmse (LightGBM minimizes this; we convert to RMSLE ourselves)
#   learning_rate  = step size. Lower = better generalization, slower training
#   num_leaves     = complexity of each tree. Higher = more expressive but overfits
#   min_data_leaf  = minimum samples per leaf. Prevents overfitting on rare patterns
#   feature_fraction = use 80% of features per tree (reduces overfitting)
#   bagging_fraction = use 80% of data per tree (reduces overfitting)
#   reg_alpha/lambda = L1/L2 regularization

params = {
    'objective'        : 'regression_l1',   # MAE loss — robust to sales outliers
    'metric'           : 'rmse',
    'verbosity'        : -1,                 # Suppress LightGBM logs
    'learning_rate'    : 0.05,
    'num_leaves'       : 63,                 # 2^6-1; good for medium datasets
    'min_data_in_leaf' : 50,
    'feature_fraction' : 0.8,
    'bagging_fraction' : 0.8,
    'bagging_freq'     : 5,
    'reg_alpha'        : 0.1,
    'reg_lambda'       : 0.1,
    'random_state'     : 42,
    'n_jobs'           : -1,                 # Use all CPU cores
}

# =============================================================================
# 5. TRAIN WITH EARLY STOPPING
# =============================================================================
# WHY early stopping?
#   We set n_estimators=2000 (a large ceiling) but early stopping will halt
#   training once the validation RMSE stops improving for 100 rounds.
#   This prevents overfitting and saves training time.

print("\nTraining LightGBM...")

callbacks = [
    lgb.early_stopping(stopping_rounds=100, verbose=True),
    lgb.log_evaluation(period=100)   # Print metrics every 100 rounds
]

model = lgb.train(
    params,
    dtrain,
    num_boost_round    = 2000,
    valid_sets         = [dtrain, dval],
    valid_names        = ['train', 'val'],
    callbacks          = callbacks,
)

print(f"\nBest iteration : {model.best_iteration}")

# =============================================================================
# 6. EVALUATE ON VALIDATION SET
# =============================================================================
# We compute RMSLE (the actual competition metric) manually.
#
# Since our target y is already log1p(sales), and predictions are also in
# log space, RMSLE = RMSE(y_pred, y_val) directly.
#
# But we also want to see it in the original sales scale for interpretability.

val_pred_log = model.predict(X_val)
val_pred_log = np.clip(val_pred_log, 0, None)  # Clip negatives in log space

# RMSLE in log space = RMSE of log predictions vs log actuals
rmsle = np.sqrt(mean_squared_error(y_val, val_pred_log))
print(f"\nValidation RMSLE : {rmsle:.5f}")

# Convert to original scale for sanity check
val_pred_orig = np.expm1(val_pred_log)
val_true_orig = np.expm1(y_val)
mae_orig = np.abs(val_pred_orig - val_true_orig).mean()
print(f"Validation MAE (original scale): {mae_orig:.2f} units")

# =============================================================================
# 7. FEATURE IMPORTANCE
# =============================================================================
# Which features matter most? This helps you decide where to focus
# future feature engineering effort.

importance = pd.DataFrame({
    'feature'   : model.feature_name(),
    'importance': model.feature_importance(importance_type='gain')
}).sort_values('importance', ascending=False)

print("\nTop 15 most important features:")
print(importance.head(15).to_string(index=False))

importance.to_csv(os.path.join(PROCESSED, "feature_importance.csv"), index=False)

# =============================================================================
# 8. SAVE MODEL
# =============================================================================
# joblib serializes Python objects to disk. We save both the model and the
# feature list so 04_predict.py doesn't need to re-run feature engineering.

model_path = os.path.join(MODELS, "lgb_model.pkl")
joblib.dump(model, model_path)
print(f"\nModel saved to: {model_path}")

print("\nTRAINING COMPLETE")
print(f"Your validation RMSLE is: {rmsle:.5f}")
print("Run 04_predict.py to generate your submission file.")