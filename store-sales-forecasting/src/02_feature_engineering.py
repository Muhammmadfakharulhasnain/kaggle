# =============================================================================
# 02_feature_engineering.py  —  Feature Engineering
# =============================================================================
# PURPOSE:
#   Transform raw CSV data into a single flat feature matrix that a model
#   can consume. This is THE most important file — better features beat
#   better models every time in Kaggle tabular competitions.
#
# WHAT THIS FILE PRODUCES:
#   data/processed/train_features.csv  <- Training feature matrix
#   data/processed/test_features.csv   <- Test feature matrix
# =============================================================================

import pandas as pd
import numpy as np
import os

RAW       = os.path.join("data", "raw")
PROCESSED = os.path.join("data", "processed")
os.makedirs(PROCESSED, exist_ok=True)

# =============================================================================
# STEP 1: LOAD RAW DATA
# =============================================================================

print("Loading raw data...")

train        = pd.read_csv(os.path.join(RAW, "train.csv"),
                           parse_dates=["date"], dtype={"store_nbr": np.int8,
                                                        "onpromotion": np.int32})
test         = pd.read_csv(os.path.join(RAW, "test.csv"),
                           parse_dates=["date"], dtype={"store_nbr": np.int8,
                                                        "onpromotion": np.int32})
stores       = pd.read_csv(os.path.join(RAW, "stores.csv"))
oil          = pd.read_csv(os.path.join(RAW, "oil.csv"),   parse_dates=["date"])
holidays     = pd.read_csv(os.path.join(RAW, "holidays_events.csv"),
                           parse_dates=["date"])
transactions = pd.read_csv(os.path.join(RAW, "transactions.csv"),
                           parse_dates=["date"])

# =============================================================================
# STEP 2: COMBINE TRAIN + TEST INTO ONE DATAFRAME
# =============================================================================
# WHY?
#   Lag features need historical data. When we compute lags for the test set,
#   we need the last N rows of the training set as "look-back" history.
#   Combining them ensures lag calculations work seamlessly at the boundary.

print("Merging train + test...")

test['sales'] = np.nan
train['is_test'] = False
test['is_test']  = True

df = pd.concat([train, test], ignore_index=True)
df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

print(f"Combined dataframe: {df.shape}")

# =============================================================================
# STEP 3: LOG-TRANSFORM THE TARGET
# =============================================================================
# log1p(x) = log(1+x) handles zeros safely. We reverse with expm1() later.

df['sales'] = np.log1p(df['sales'])

# =============================================================================
# STEP 4: DATE FEATURES
# =============================================================================

print("Creating date features...")

df['day_of_week']  = df['date'].dt.dayofweek
df['day_of_month'] = df['date'].dt.day
df['week_of_year'] = df['date'].dt.isocalendar().week.astype(np.int8)
df['month']        = df['date'].dt.month
df['year']         = df['date'].dt.year
df['is_weekend']   = (df['day_of_week'] >= 5).astype(np.int8)
df['quarter']      = df['date'].dt.quarter

# =============================================================================
# STEP 5: OIL PRICE FEATURES
# =============================================================================

print("Adding oil price features...")

oil = oil.set_index("date").reindex(
    pd.date_range(oil['date'].min(), oil['date'].max(), freq='D')
).ffill().reset_index()
oil.columns = ['date', 'oil_price']

df = df.merge(oil, on='date', how='left')
df['oil_price'] = df['oil_price'].ffill().bfill()
df['oil_price_7d']  = df['oil_price'].rolling(7,  min_periods=1).mean()
df['oil_price_28d'] = df['oil_price'].rolling(28, min_periods=1).mean()

# =============================================================================
# STEP 6: HOLIDAY FEATURES
# =============================================================================

print("Adding holiday features...")

nat_holidays = holidays[
    (holidays['transferred'] == False) &
    (holidays['locale'] == 'National')
][['date']].drop_duplicates()
nat_holidays['is_national_holiday'] = 1

df = df.merge(nat_holidays, on='date', how='left')
df['is_national_holiday'] = df['is_national_holiday'].fillna(0).astype(np.int8)

holiday_dates = sorted(nat_holidays['date'].tolist())

def days_until_holiday(date):
    future = [h for h in holiday_dates if h >= date]
    if future:
        return (future[0] - date).days
    return 999

all_dates = df['date'].unique()
lookup = {d: days_until_holiday(d) for d in all_dates}
df['days_to_holiday'] = df['date'].map(lookup).astype(np.int16)
df['days_to_holiday'] = df['days_to_holiday'].clip(upper=30)

# =============================================================================
# STEP 7: STORE METADATA FEATURES
# =============================================================================

print("Adding store metadata...")

df = df.merge(stores, on='store_nbr', how='left')
df['store_type'] = df['type'].astype('category').cat.codes
df = df.drop(columns=['type'])
df['city']  = df['city'].astype('category').cat.codes
df['state'] = df['state'].astype('category').cat.codes

# =============================================================================
# STEP 8: TRANSACTIONS FEATURES
# =============================================================================

print("Adding transaction features...")

transactions = transactions.rename(columns={'transactions': 'txn'})
df = df.merge(transactions, on=['date', 'store_nbr'], how='left')
df = df.sort_values(['store_nbr', 'family', 'date'])

df['txn_lag7']  = df.groupby(['store_nbr'])['txn'].transform(lambda x: x.shift(7))
df['txn_lag14'] = df.groupby(['store_nbr'])['txn'].transform(lambda x: x.shift(14))
df = df.drop(columns=['txn'])

# =============================================================================
# STEP 9: LAG FEATURES
# =============================================================================
# "What was sales N days ago for this store+family?"
# Grouped by (store_nbr, family) so each series is independent.

print("Creating lag features (this may take 1-2 minutes)...")

for lag in [7, 14, 28]:
    df[f'sales_lag_{lag}'] = (df.groupby(['store_nbr', 'family'])['sales']
                               .transform(lambda x: x.shift(lag)))

# =============================================================================
# STEP 10: ROLLING WINDOW FEATURES
# =============================================================================
# shift(1) before rolling prevents data leakage.

print("Creating rolling features...")

for window in [7, 14, 28]:
    df[f'rolling_mean_{window}'] = (
        df.groupby(['store_nbr', 'family'])['sales']
        .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    )
    df[f'rolling_std_{window}'] = (
        df.groupby(['store_nbr', 'family'])['sales']
        .transform(lambda x: x.shift(1).rolling(window, min_periods=1).std())
    )

# =============================================================================
# STEP 11: FIX NaN LAG FEATURES AT TRAIN/TEST BOUNDARY  <<< KEY FIX
# =============================================================================
# WHY THIS IS CRITICAL:
#   Test set starts Aug 16, 2017. sales_lag_7 needs sales from Aug 9-15
#   but those are the gap between train end and test start — no sales exist.
#   Without this fix, 56% of test lag features are NaN which caused the
#   bad Kaggle score of 1.94 instead of the expected ~0.39.
#
# FIX: forward fill within each store/family group so test rows inherit
#   the last known lag value from the end of training.

print("Fixing NaN lag features at train/test boundary...")

lag_cols = [
    'sales_lag_7', 'sales_lag_14', 'sales_lag_28',
    'rolling_mean_7', 'rolling_mean_14', 'rolling_mean_28',
    'rolling_std_7',  'rolling_std_14',  'rolling_std_28',
    'txn_lag7', 'txn_lag14'
]

for col in lag_cols:
    df[col] = df.groupby(['store_nbr', 'family'])[col].transform(
        lambda x: x.ffill()
    )

# Verify the fix worked
nan_after = df.loc[df['is_test'] == True, lag_cols].isnull().sum()
print("NaN in test lag features after fix:")
if nan_after.any():
    print(nan_after[nan_after > 0])
else:
    print("  None -- all fixed!")

# =============================================================================
# STEP 12: ENCODE FAMILY AS CATEGORY CODE
# =============================================================================

df['family'] = df['family'].astype('category').cat.codes

# =============================================================================
# STEP 13: SPLIT BACK INTO TRAIN AND TEST
# =============================================================================

print("Splitting back to train/test...")

FEATURE_COLS = [
    'store_nbr', 'family',
    'day_of_week', 'day_of_month', 'week_of_year', 'month', 'year',
    'is_weekend', 'quarter',
    'oil_price', 'oil_price_7d', 'oil_price_28d',
    'is_national_holiday', 'days_to_holiday',
    'store_type', 'cluster', 'city', 'state',
    'onpromotion',
    'txn_lag7', 'txn_lag14',
    'sales_lag_7', 'sales_lag_14', 'sales_lag_28',
    'rolling_mean_7', 'rolling_mean_14', 'rolling_mean_28',
    'rolling_std_7',  'rolling_std_14',  'rolling_std_28',
]

SAVE_COLS_TRAIN = FEATURE_COLS + ['sales', 'date']
SAVE_COLS_TEST  = FEATURE_COLS + ['id', 'date']

test_mask  = df['is_test'] == True
train_mask = df['is_test'] == False

print("Saving test features...")
test_fe = df.loc[test_mask, SAVE_COLS_TEST]
test_fe.to_csv(os.path.join(PROCESSED, "test_features.csv"), index=False)
del test_fe

print("Saving train features...")
train_fe = df.loc[train_mask, SAVE_COLS_TRAIN]
del df

train_fe = train_fe.dropna(subset=['sales_lag_7', 'sales_lag_14', 'sales_lag_28'])

print(f"Train features shape : {train_fe.shape}")

nan_counts = train_fe[FEATURE_COLS].isnull().sum()
if nan_counts.any():
    print("\nNaN in feature columns (train):")
    print(nan_counts[nan_counts > 0])

train_fe.to_csv(os.path.join(PROCESSED, "train_features.csv"), index=False)
del train_fe

print("\nSaved:")
print("  data/processed/train_features.csv")
print("  data/processed/test_features.csv")
print("\nFEATURE ENGINEERING COMPLETE")

with open(os.path.join(PROCESSED, "feature_cols.txt"), "w") as f:
    f.write("\n".join(FEATURE_COLS))
print("  data/processed/feature_cols.txt")