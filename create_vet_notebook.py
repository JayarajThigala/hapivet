#!/usr/bin/env python3
"""
create_vet_notebook.py
Generates synthetic vet demand data, runs a production-ready pipeline, and writes a professional .ipynb notebook plus artifacts.

Usage:
    python create_vet_notebook.py
"""

import os
from pathlib import Path
import json
from datetime import datetime
import numpy as np
import pandas as pd
import joblib
import nbformat as nbf

# Configuration
ARTIFACT_DIR = Path("/mnt/data")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
NOTEBOOK_PATH = ARTIFACT_DIR / "Vet_Demand_Forecasting_Production.ipynb"

def generate_synthetic():
    np.random.seed(42)
    products = ['Dewormer','ParvoVax','FleaPowder','AntibioticX','JointSupplement']
    regions = ['Hyderabad','Bangalore','Chennai']
    start = pd.to_datetime("2022-01-01")
    periods = 36
    dates = pd.date_range(start, periods=periods, freq='MS')

    pets_region = pd.DataFrame({
        'region': regions,
        'count_dogs': [4000, 3000, 2500],
        'most_common_breed': ['Lab','Indie','Lab'],
        'avg_age_years': [4.5, 3.8, 4.1]
    })

    weather_rows = []
    for region in regions:
        base_temp = {'Hyderabad':28, 'Bangalore':25, 'Chennai':29}[region]
        for d in dates:
            month = d.month
            temp = base_temp + 6*np.sin(2*np.pi*(month/12)) + np.random.normal(0,1)
            rain = max(0, 80*np.sin(2*np.pi*(month-8)/12) + np.random.normal(0,10))
            weather_rows.append({'date': d, 'region': region, 'temp': round(temp,1), 'rainfall': round(rain,1)})
    weather = pd.DataFrame(weather_rows)

    sales_rows = []
    for region in regions:
        region_pets = int(pets_region.loc[pets_region['region']==region, 'count_dogs'].values[0])
        for product in products:
            baseline = {'Dewormer':0.015, 'ParvoVax':0.008, 'FleaPowder':0.02, 'AntibioticX':0.01, 'JointSupplement':0.006}[product]
            for d in dates:
                month = d.month
                if product == 'FleaPowder':
                    season_mul = 1 + 0.8*np.sin(2*np.pi*((month-9)/12))
                elif product == 'ParvoVax':
                    season_mul = 1.0 + 0.3*np.cos(2*np.pi*(month/12))
                else:
                    season_mul = 1 + 0.2*np.sin(2*np.pi*(month/12))
                outbreak = 1.0
                if np.random.rand() < 0.05:
                    outbreak = 1.5
                mean_qty = baseline * region_pets * season_mul * outbreak
                qty = int(np.random.poisson(max(1, mean_qty)))
                price = {'Dewormer':200, 'ParvoVax':800, 'FleaPowder':150, 'AntibioticX':120, 'JointSupplement':600}[product]
                sales_rows.append({'date': d, 'product_name': product, 'region': region, 'quantity_sold': qty, 'price': price})
    sales = pd.DataFrame(sales_rows)

    # Aggregate and merge
    sales['period'] = sales['date']
    agg = sales.groupby(['product_name','region','period'], as_index=False).agg(
        quantity_sold=('quantity_sold','sum'),
        price_mean=('price','mean'),
        transactions=('product_name','count')
    )
    weather['period'] = weather['date']
    weather_agg = weather.groupby(['region','period'], as_index=False).agg(
        temp_mean=('temp','mean'),
        rain_mm=('rainfall','sum')
    )
    df = agg.merge(weather_agg, on=['region','period'], how='left')
    df = df.merge(pets_region, on='region', how='left')
    return df, pets_region, weather

def prepare_features(df):
    df = df.sort_values(['product_name','region','period']).reset_index(drop=True)
    df['month'] = df['period'].dt.month
    df['year'] = df['period'].dt.year
    df['month_sin'] = np.sin(2*np.pi*df['month']/12)
    df['lag_1'] = df.groupby(['product_name','region'])['quantity_sold'].shift(1)
    df['lag_3'] = df.groupby(['product_name','region'])['quantity_sold'].shift(3)
    df['rolling_3'] = np.nan
    for (p,r), g in df.groupby(['product_name','region']):
        idx = g.index
        vals = g['quantity_sold'].values
        rolling_prev3 = []
        for i in range(len(vals)):
            if i == 0:
                rolling_prev3.append(np.nan)
            else:
                start = max(0, i-3)
                prev_vals = vals[start:i]
                rolling_prev3.append(float(np.mean(prev_vals)) if len(prev_vals)>0 else np.nan)
        df.loc[idx, 'rolling_3'] = rolling_prev3
    df = df.dropna(subset=['lag_1']).reset_index(drop=True)
    return df

def train_and_save(df):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    # Split last 3 months as test
    max_period = df['period'].max()
    test_cutoff = (max_period - pd.DateOffset(months=3))
    train_df = df[df['period'] <= test_cutoff].copy()
    test_df = df[df['period'] > test_cutoff].copy()

    features = ['lag_1','lag_3','rolling_3','price_mean','temp_mean','rain_mm','month_sin','count_dogs','avg_age_years']
    cat_cols = ['product_name','region','most_common_breed']
    X_all = pd.get_dummies(df[features + cat_cols], columns=cat_cols, drop_first=True)
    X_train = pd.get_dummies(train_df[features + cat_cols], columns=cat_cols, drop_first=True).reindex(columns=X_all.columns, fill_value=0)
    X_test  = pd.get_dummies(test_df[features + cat_cols], columns=cat_cols, drop_first=True).reindex(columns=X_all.columns, fill_value=0)
    X_train = X_train.fillna(0)
    X_test = X_test.fillna(0)
    y_train = train_df['quantity_sold']
    y_test = test_df['quantity_sold']

    rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = mean_squared_error(y_test, pred, squared=False)
    mape = (np.mean(np.abs((y_test - pred) / (np.maximum(y_test, 1))))) * 100

    # Save model and outputs
    joblib.dump(rf, ARTIFACT_DIR / "rf_vet_model.pkl")
    imp = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    imp.head(20).to_csv(ARTIFACT_DIR / "feature_importances.csv", header=['importance'])
    metrics = {"MAE": float(mae), "RMSE": float(rmse), "MAPE": float(mape)}
    with open(ARTIFACT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return rf, metrics

def create_notebook(nb_path):
    nb = nbf.v4.new_notebook()
    cells = []

    # Title and summary
    cells.append(nbf.v4.new_markdown_cell(
        "# Vet Demand Forecasting — Production Notebook (Production-ready)\n\n"
        "This notebook demonstrates a reproducible production pipeline for demand forecasting. "
        "It is intended to be dropped into a repository and adapted to real data sources.\n"
    ))

    # Imports/config
    cells.append(nbf.v4.new_code_cell(
        "import warnings\nwarnings.filterwarnings('ignore')\n\nimport numpy as np\nimport pandas as pd\nfrom pathlib import Path\nfrom sklearn.ensemble import RandomForestRegressor\nfrom sklearn.metrics import mean_absolute_error, mean_squared_error\nimport joblib\n\nARTIFACT_DIR = Path('/mnt/data')\nprint('Artifacts directory:', ARTIFACT_DIR)\n"
    ))

    # Load data
    cells.append(nbf.v4.new_code_cell(
        "df = pd.read_csv('/mnt/data/vet_sales_sample.csv', parse_dates=['period'])\nprint('Loaded rows:', len(df))\nprint(df.head(2).T)\n"
    ))

    # Feature engineering
    cells.append(nbf.v4.new_code_cell(
        "def prepare_features(df):\n"
        "    df = df.sort_values(['product_name','region','period']).reset_index(drop=True)\n"
        "    df['month'] = df['period'].dt.month\n"
        "    df['year'] = df['period'].dt.year\n"
        "    df['month_sin'] = np.sin(2*np.pi*df['month']/12)\n"
        "    df['lag_1'] = df.groupby(['product_name','region'])['quantity_sold'].shift(1)\n"
        "    df['lag_3'] = df.groupby(['product_name','region'])['quantity_sold'].shift(3)\n"
        "    df['rolling_3'] = np.nan\n"
        "    for (p,r), g in df.groupby(['product_name','region']):\n"
        "        idx = g.index\n"
        "        vals = g['quantity_sold'].values\n"
        "        rolling_prev3 = []\n"
        "        for i in range(len(vals)):\n"
        "            if i == 0:\n"
        "                rolling_prev3.append(np.nan)\n"
        "            else:\n"
        "                start = max(0, i-3)\n"
        "                prev_vals = vals[start:i]\n"
        "                rolling_prev3.append(float(np.mean(prev_vals)) if len(prev_vals)>0 else np.nan)\n"
        "        df.loc[idx, 'rolling_3'] = rolling_prev3\n"
        "    df = df.dropna(subset=['lag_1']).reset_index(drop=True)\n"
        "    return df\n\n"
        "df = prepare_features(df)\nprint('Prepared features shape:', df.shape)\n"
    ))

    # Modeling cell
    cells.append(nbf.v4.new_code_cell(
        "features = ['lag_1','lag_3','rolling_3','price_mean','temp_mean','rain_mm','month_sin','count_dogs','avg_age_years']\n"
        "cat_cols = ['product_name','region','most_common_breed']\n"
        "X_all = pd.get_dummies(df[features + cat_cols], columns=cat_cols, drop_first=True)\n"
        "X_train = pd.get_dummies(df[df['period'] <= df['period'].max() - pd.DateOffset(months=3)][features + cat_cols], columns=cat_cols, drop_first=True).reindex(columns=X_all.columns, fill_value=0)\n"
        "X_test  = pd.get_dummies(df[df['period'] > df['period'].max() - pd.DateOffset(months=3)][features + cat_cols], columns=cat_cols, drop_first=True).reindex(columns=X_all.columns, fill_value=0)\n"
        "X_train = X_train.fillna(0); X_test = X_test.fillna(0)\n"
        "y_train = df[df['period'] <= df['period'].max() - pd.DateOffset(months=3)]['quantity_sold']\n"
        "y_test  = df[df['period'] > df['period'].max() - pd.DateOffset(months=3)]['quantity_sold']\n"
        "rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)\n"
        "rf.fit(X_train, y_train)\n"
        "pred = rf.predict(X_test)\n"
        "mae = mean_absolute_error(y_test, pred)\n"
        "rmse = mean_squared_error(y_test, pred, squared=False)\n"
        "mape = (np.mean(np.abs((y_test - pred) / (np.maximum(y_test,1))))) * 100\n"
        "print(f'MAE: {mae:.3f}, RMSE: {rmse:.3f}, MAPE: {mape:.2f}%')\n"
        "joblib.dump(rf, ARTIFACT_DIR / 'rf_vet_model.pkl')\n"
    ))

    # SARIMAX example
    cells.append(nbf.v4.new_code_cell(
        "from statsmodels.tsa.statespace.sarimax import SARIMAX\n"
        "prod = df['product_name'].unique()[0]\nregion = df['region'].unique()[0]\n"
        "pr = df[(df['product_name']==prod) & (df['region']==region)].sort_values('period').set_index('period')\n"
        "ts = pr['quantity_sold']\n"
        "try:\n"
        "    sar = SARIMAX(ts, order=(1,0,1), seasonal_order=(1,1,0,12), enforce_stationarity=False, enforce_invertibility=False)\n"
        "    sar_fit = sar.fit(disp=False)\n"
        "    sar_pred = sar_fit.get_forecast(steps=3).predicted_mean\n"
        "    sar_pred.to_csv(ARTIFACT_DIR / f'sarimax_forecast_{prod}_{region}.csv')\n    \n"
        "    print('Saved SARIMAX forecast for', prod, region)\n"
        "except Exception as e:\n"
        "    print('SARIMAX failed:', str(e))\n"
    ))

    # Final markdown
    cells.append(nbf.v4.new_markdown_cell(
        "Notebook complete. Artifacts are saved to `/mnt/data`.\n\n"
        "- `rf_vet_model.pkl` — trained model\n"
        "- `feature_importances.csv` — top feature importances\n"
        "- `metrics.json` — evaluation metrics\n"
        "- `sarimax_forecast_<product>_<region>.csv` — example time-series forecast\n"
    ))

    nb['cells'] = cells
    with open(nb_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    return nb_path

def main():
    print("Generating synthetic data and artifacts...")
    df, pets_region, weather = generate_synthetic()
    df.to_csv(ARTIFACT_DIR / "vet_sales_sample.csv", index=False)
    pets_region.to_csv(ARTIFACT_DIR / "vet_pets_region.csv", index=False)
    weather.to_csv(ARTIFACT_DIR / "vet_weather.csv", index=False)
    print("Saved CSV artifacts to", ARTIFACT_DIR)

    print("Preparing features and training model...")
    df_prepared = prepare_features(df)
    rf_model, metrics = train_and_save(df_prepared)
    print("Training complete. Metrics:", metrics)

    print("Creating notebook...")
    nb_path = create_notebook(NOTEBOOK_PATH)
    print("Notebook written to", nb_path)

    # run a small SARIMAX example and save (optional done inside notebook as well)
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        prod = df_prepared['product_name'].unique()[0]
        region = df_prepared['region'].unique()[0]
        pr = df_prepared[(df_prepared['product_name']==prod) & (df_prepared['region']==region)].sort_values('period').set_index('period')
        ts = pr['quantity_sold']
        sar = SARIMAX(ts, order=(1,0,1), seasonal_order=(1,1,0,12), enforce_stationarity=False, enforce_invertibility=False)
        sar_fit = sar.fit(disp=False)
        sar_pred = sar_fit.get_forecast(steps=3).predicted_mean
        sar_pred.to_csv(ARTIFACT_DIR / f'sarimax_forecast_{prod}_{region}.csv')
        print("Saved SARIMAX forecast CSV.")
    except Exception as e:
        print("SARIMAX run skipped:", str(e))

    # Save a run log
    with open(ARTIFACT_DIR / "notebook_created.log", "w") as f:
        f.write(f"Notebook created at {datetime.utcnow().isoformat()} UTC\\nPath: {NOTEBOOK_PATH}\\nMetrics: {json.dumps(metrics)}\\n")

    print("All done. Check the /mnt/data directory for outputs.")

if __name__ == "__main__":
    main()

