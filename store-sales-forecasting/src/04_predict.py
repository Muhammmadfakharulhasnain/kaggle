# =============================================================================
# 04_predict.py  —  Generate Submission File
# =============================================================================
# PURPOSE:
#   Load the saved model, run predictions on the test set, reverse the
#   log1p transformation, clip negatives, and write submission.csv.
#
# HOW TO SUBMIT:
#   1. Run this script → submissions/submission.csv is created
#   2. Go to Kaggle competition page
#   3. Click "Submit Predictions"
#   4. Upload submissions/submission.csv
# =============================================================================

import pandas as pd
import numpy as np
import joblib
import os

PROCESSED   = os.path.join("data", "processed")
MODELS      = "models"
SUBMISSIONS = "submissions"
RAW         = os.path.join("data", "raw")
os.makedirs(SUBMISSIONS, exist_ok=True)

# =============================================================================
# 1. LOAD MODEL AND FEATURES
# =============================================================================

print("Loading model and features...")

model   = joblib.load(os.path.join(MODELS, "lgb_model.pkl"))

with open(os.path.join(PROCESSED, "feature_cols.txt")) as f:
    FEATURE_COLS = f.read().splitlines()

test_fe = pd.read_csv(os.path.join(PROCESSED, "test_features.csv"), parse_dates=["date"])

print(f"Test rows    : {len(test_fe):,}")
print(f"Test date range: {test_fe['date'].min().date()} → {test_fe['date'].max().date()}")

# =============================================================================
# 2. PREDICT
# =============================================================================
# Model outputs are in log1p space. We must reverse with expm1() to get
# actual sales units. Then clip to 0 — negative sales are impossible.

print("\nGenerating predictions...")

X_test        = test_fe[FEATURE_COLS]
pred_log      = model.predict(X_test)
pred_log      = np.clip(pred_log, 0, None)   # No negatives in log space
pred_sales    = np.expm1(pred_log)            # Back to sales scale
pred_sales    = np.clip(pred_sales, 0, None)  # Final safety clip

print(f"Prediction stats:")
print(f"  Min  : {pred_sales.min():.2f}")
print(f"  Max  : {pred_sales.max():.2f}")
print(f"  Mean : {pred_sales.mean():.2f}")
print(f"  Zeros: {(pred_sales == 0).mean()*100:.1f}%")

# =============================================================================
# 3. BUILD SUBMISSION DATAFRAME
# =============================================================================
# Kaggle expects: id, sales
# The 'id' column comes from test.csv

sample = pd.read_csv(os.path.join(RAW, "sample_submission.csv"))

# Build predictions dataframe from test_fe
preds_df = pd.DataFrame({
    'id'   : test_fe['id'].values,
    'sales': pred_sales
})

# CRITICAL FIX: merge with sample submission on 'id' to guarantee
# the exact same row order Kaggle expects. Any ID mismatch causes
# a terrible score even if predictions themselves are good.
submission = sample[['id']].merge(preds_df, on='id', how='left')

# Sanity checks
assert len(submission) == len(sample), \
    f"Row count mismatch! Got {len(submission)}, expected {len(sample)}"
assert submission['sales'].isnull().sum() == 0, \
    "Some IDs in sample_submission not found in predictions!"
assert list(submission.columns) == ['id', 'sales'], \
    "Column names don't match expected format!"

print(f"\nSubmission shape  : {submission.shape}")
print(f"Sample sub shape  : {sample.shape}")
print(f"ID order matches sample: {(submission['id'].values == sample['id'].values).all()}")
print("\nFirst 5 rows:")
print(submission.head())

# =============================================================================
# 4. SAVE SUBMISSION
# =============================================================================

out_path = os.path.join(SUBMISSIONS, "submission.csv")
submission.to_csv(out_path, index=False)

print(f"\nSaved: {out_path}")
print("\nPREDICTION COMPLETE")
print("Upload submissions/submission.csv to Kaggle!")