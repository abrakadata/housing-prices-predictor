import pandas as pd
import requests
import io
import os

# URLs for economic data
DATA_URLS = {
    "mortgage_rates.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MORTGAGE30US",
    "broward_unemployment.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=FLBROW5URN",
    "cpi_inflation.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"
}

def download_data():
    print("Downloading economic data...")
    for filename, url in DATA_URLS.items():
        try:
            response = requests.get(url)
            response.raise_for_status()
            with open(filename, 'wb') as f:
                f.write(response.content)
            print(f"  Successfully downloaded {filename}")
        except Exception as e:
            print(f"  Error downloading {filename}: {e}")

def inspect_and_prep():
    parquet_path = r'C:\Users\awild\Desktop\Broward HOUSING Prices\ZHVI.parquet'
    
    if not os.path.exists(parquet_path):
        print(f"\nError: Parquet file not found at {parquet_path}")
        return

    print("\nReading Zillow Parquet data...")
    zillow_df = pd.read_parquet(parquet_path)
    
    # Try to find Broward County data
    # Zillow datasets usually have columns like 'RegionName', 'State', etc.
    # or they are pivoted with dates as columns.
    
    print(f"  Parquet Shape: {zillow_df.shape}")
    
    # Check if 'RegionName' exists
    if 'RegionName' in zillow_df.columns:
        broward_data = zillow_df[zillow_df['RegionName'].str.contains('Broward', case=False, na=False)]
        if not broward_data.empty:
            print("  Found Broward County data in rows.")
            # Save a subset for the model
            broward_data.to_csv('broward_zillow_data.csv', index=False)
        else:
            print("  Broward County not found in 'RegionName' column.")
    else:
        print("  'RegionName' column not found. Checking columns for 'Broward'...")
        broward_cols = [c for c in zillow_df.columns if 'Broward' in str(c)]
        if broward_cols:
            print(f"  Found Broward columns: {broward_cols}")
        else:
            print("  No Broward-specific columns found.")

if __name__ == "__main__":
    download_data()
    inspect_and_prep()
    print("\nProcessing complete. You now have the economic CSVs and a subset of Zillow data (if found).")
