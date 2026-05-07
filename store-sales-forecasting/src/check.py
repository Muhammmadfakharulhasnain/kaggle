import pandas as pd

test_fe = pd.read_csv("data/processed/test_features.csv")

print("Test lag features sample:")
print(test_fe[['sales_lag_7','sales_lag_14','sales_lag_28','rolling_mean_7']].describe())

print("\nHow many NaN in test lags:")
print(test_fe[['sales_lag_7','sales_lag_14','sales_lag_28']].isnull().sum())

print("\nFirst 5 rows of lags:")
print(test_fe[['sales_lag_7','sales_lag_14','sales_lag_28','rolling_mean_7']].head(10))