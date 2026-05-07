"""
Step 1: Exploratory Data Analysis (EDA)
Explore and understand the structure, distributions, and relationships in the data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)

# Load data
data_path = "data/raw"

train = pd.read_csv(os.path.join(data_path, "train.csv"))
stores = pd.read_csv(os.path.join(data_path, "stores.csv"))
oil = pd.read_csv(os.path.join(data_path, "oil.csv"))
holidays = pd.read_csv(os.path.join(data_path, "holidays_events.csv"))
transactions = pd.read_csv(os.path.join(data_path, "transactions.csv"))

print("=== DATA OVERVIEW ===")
print(f"Train shape: {train.shape}")
print(f"Stores shape: {stores.shape}")
print(f"Oil shape: {oil.shape}")
print(f"Holidays shape: {holidays.shape}")
print(f"Transactions shape: {transactions.shape}")

print("\n=== TRAIN DATA ===")
print(train.head())
print(train.info())
print(train.describe())

print("\n=== MISSING VALUES ===")
print(train.isnull().sum())
print(stores.isnull().sum())
print(oil.isnull().sum())
print(holidays.isnull().sum())
print(transactions.isnull().sum())
