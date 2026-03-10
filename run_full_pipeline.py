import pandas as pd
import requests
import os

# URLs for economic data
DATA_URLS = {
    "mortgage_rates.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MORTGAGE30US",
    "broward_unemployment.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=FLBROW5URN",
    "cpi_inflation.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"
}

def step_1_download():
    print("--- STEP 1: DOWNLOADING DATA ---")
    for filename, url in DATA_URLS.items():
        try:
            print(f"Downloading {filename}...")
            r = requests.get(url)
            r.raise_for_status()
            with open(filename, 'wb') as f:
                f.write(r.content)
            print(f"  Done. Rows: {len(r.content.splitlines())}")
        except Exception as e:
            print(f"  Failed: {e}")

def step_2_inspect_zillow():
    print("\n--- STEP 2: PROCESSING ZILLOW DATA ---")
    parquet_path = 'ZHVI.parquet'
    try:
        if not os.path.exists(parquet_path):
            print(f"  Error: File not found at {parquet_path}")
            return

        df = pd.read_parquet('ZHVI.parquet')
        print(f"  Parquet loaded. Shape: {df.shape}")
        
        # In this specific dataset, there is no StateName, only RegionName.
        # Find Broward County.
        if 'RegionName' in df.columns:
            broward = df[df['RegionName'].str.contains('Broward', case=False, na=False)]
            
            if not broward.empty:
                print(f"  Found Broward data ({len(broward)} rows). Transforming to time-series...")
                
                # The only ID column is RegionName, the rest are dates like "2000-01-31"
                id_cols = ['RegionName']
                date_cols = [c for c in df.columns if c not in id_cols]
                
                # Melt from Wide to Long format
                broward_long = broward.melt(id_vars=id_cols, value_vars=date_cols, var_name='Date', value_name='ZHVI')
                broward_long['Date'] = pd.to_datetime(broward_long['Date'], errors='coerce')
                broward_long = broward_long.dropna(subset=['Date', 'ZHVI']).sort_values('Date')
                
                broward_long.to_csv('broward_zillow.csv', index=False)
                print(f"  Saved {len(broward_long)} months of price data to 'broward_zillow.csv'")
                return
            else:
                print("  Error: Could not find 'Broward' in RegionName.")
        else:
            print("  Error: Could not find 'RegionName' column in parquet.")
            
    except Exception as e:
        print(f"  Error processing parquet: {e}")

def step_3_merge():
    print("\n--- STEP 3: MERGING DATA & FEATURE ENGINEERING ---")
    try:
        if not os.path.exists('broward_zillow.csv'):
            print("  Missing Broward price data from Step 2.")
            return

        # 1. Load Broward Prices
        zhvi = pd.read_csv('broward_zillow.csv', parse_dates=['Date']).set_index('Date')[['ZHVI']]
        
        # 2. Load and Resample Economic Data
        econ_dfs = []
        for filename in DATA_URLS.keys():
            if os.path.exists(filename):
                df_econ = pd.read_csv(filename, parse_dates=['DATE' if 'DATE' in pd.read_csv(filename).columns else 'observation_date'])
                date_col = 'DATE' if 'DATE' in df_econ.columns else 'observation_date'
                df_econ = df_econ.rename(columns={date_col: 'Date'}).set_index('Date')
                # Resample to month start to match Zillow dates
                df_econ = df_econ.resample('MS').mean()
                econ_dfs.append(df_econ)
        
        if not econ_dfs:
            print("  No economic files found to merge.")
            return

        # 3. Join All
        final_df = zhvi.join(econ_dfs, how='inner')
        
        # 4. Feature Engineering: Create Lags
        # (Housing prices react to interest rates with a delay)
        if 'MORTGAGE30US' in final_df.columns:
            final_df['Mortgage_3M_Lag'] = final_df['MORTGAGE30US'].shift(3)
            final_df['Mortgage_6M_Lag'] = final_df['MORTGAGE30US'].shift(6)
        
        if 'FLBROW5URN' in final_df.columns:
            final_df['Unemployment_3M_Lag'] = final_df['FLBROW5URN'].shift(3)
            
        final_df = final_df.dropna() # Remove rows with NaN lags
        
        final_df.to_csv('broward_model_ready_data.csv')
        print(f"  SUCCESS! Created 'broward_model_ready_data.csv' with {len(final_df)} rows.")
        print(f"  Columns: {final_df.columns.tolist()}")
        print(f"  Sample:\n{final_df.tail(3)}")

    except Exception as e:
        print(f"  Merge error: {e}")

if __name__ == "__main__":
    step_1_download()
    step_2_inspect_zillow()
    step_3_merge()
