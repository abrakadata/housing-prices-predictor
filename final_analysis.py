import pandas as pd
import requests
import io
import os
import sys
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Configuration
ZILLOW_URL = "https://files.zillowstatic.com/research/public_csvs/zhvi/County_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
FRED_MORTGAGE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MORTGAGE30US"
FRED_UNEMPLOYMENT = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=FLBROW5URN"

def run_pipeline():
    print(">>> STEP 1: Fetching Data...")
    sys.stdout.flush()
    
    try:
        # Zillow Data
        print("  Downloading Zillow County data (this may take a moment)...")
        sys.stdout.flush()
        z_response = requests.get(ZILLOW_URL)
        df_zhvi = pd.read_csv(io.StringIO(z_response.text))
        
        # Filter for Broward
        broward_zhvi = df_zhvi[(df_zhvi['RegionName'] == 'Broward County') & (df_zhvi['StateName'] == 'FL')]
        if broward_zhvi.empty:
            print("  Error: Could not find Broward County in Zillow data.")
            return

        # Economic Data
        print("  Downloading FRED economic data...")
        sys.stdout.flush()
        mrt = pd.read_csv(FRED_MORTGAGE, parse_dates=['observation_date']).set_index('observation_date')
        uemp = pd.read_csv(FRED_UNEMPLOYMENT, parse_dates=['observation_date']).set_index('observation_date')

        print(">>> STEP 2: Processing and Feature Engineering...")
        sys.stdout.flush()
        
        # Transpose Zillow
        id_cols = ['RegionID', 'SizeRank', 'RegionName', 'RegionType', 'StateName', 'State', 'Metro', 'StateCodeFIPS', 'MunicipalCodeFIPS']
        broward_ts = broward_zhvi.melt(id_vars=id_cols, var_name='Date', value_name='ZHVI')
        broward_ts['Date'] = pd.to_datetime(broward_ts['Date'])
        broward_ts = broward_ts.sort_values('Date').set_index('Date')

        # Resample FRED to Monthly
        mrt_m = mrt.resample('MS').mean()
        uemp_m = uemp.resample('MS').mean()

        # Merge
        df = broward_ts[['ZHVI']].join([mrt_m, uemp_m], how='inner')

        # Lag Features
        df['Mrt_3M_Lag'] = df['MORTGAGE30US'].shift(3)
        df['Mrt_6M_Lag'] = df['MORTGAGE30US'].shift(6)
        df['Uemp_3M_Lag'] = df['FLBROW5URN'].shift(3)
        df = df.dropna()

        print(f"  Dataset prepared. Rows: {len(df)}. Latest Price: ${df['ZHVI'].iloc[-1]:,.0f}")
        sys.stdout.flush()

        print(">>> STEP 3: Training Model...")
        sys.stdout.flush()

        features = ['MORTGAGE30US', 'FLBROW5URN', 'Mrt_3M_Lag', 'Mrt_6M_Lag', 'Uemp_3M_Lag']
        X = df[features]
        y = df['ZHVI']

        split = len(df) - 12
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)

        print("\n--- RESULTS ---")
        print(f"Average Prediction Error: ${mae:,.2f}")
        print(f"Model Confidence (R2): {r2:.4f}")
        
        print("\n--- FEATURE IMPORTANCE ---")
        importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
        print(importances)
        
        last_data = df[features].iloc[-1:].to_dict('records')[0]
        next_pred = model.predict(df[features].iloc[-1:])[0]
        print(f"\nModel Estimate for current market: ${next_pred:,.2f}")
        sys.stdout.flush()

    except Exception as e:
        print(f"Pipeline Failed: {e}")
        sys.stdout.flush()

if __name__ == "__main__":
    run_pipeline()
