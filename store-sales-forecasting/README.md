# Store Sales Forecasting

A machine learning project to forecast store sales using historical data and machine learning techniques.

## Project Structure

```
store-sales-forecasting/
├── data/
│   ├── raw/              # Kaggle CSV files
│   └── processed/        # Cleaned data
├── notebooks/
│   └── eda.ipynb         # Exploratory analysis
├── src/
│   ├── 01_eda.py         # Data exploration
│   ├── 02_feature_engineering.py   # Feature creation
│   ├── 03_train.py       # Model training
│   └── 04_predict.py     # Prediction generation
├── models/               # Saved model files
├── submissions/          # Final submission CSVs
├── requirements.txt
└── README.md
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Place Kaggle CSV files in `data/raw/`:
   - train.csv
   - test.csv
   - stores.csv
   - oil.csv
   - holidays_events.csv
   - transactions.csv
   - sample_submission.csv

## Workflow

Run the scripts in order:

```bash
python src/01_eda.py                    # Explore data
python src/02_feature_engineering.py    # Engineer features
python src/03_train.py                  # Train model
python src/04_predict.py                # Generate predictions
```

## Files

- **01_eda.py**: Exploratory Data Analysis - understand data structure and distributions
- **02_feature_engineering.py**: Create new features for improved model performance
- **03_train.py**: Train forecasting models
- **04_predict.py**: Generate final submission predictions

## Notes

- Processed data is saved to `data/processed/`
- Trained models are saved to `models/`
- Predictions are saved to `submissions/`
