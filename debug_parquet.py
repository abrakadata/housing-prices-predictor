import pandas as pd
import os

path = 'ZHVI.parquet'
try:
    df = pd.read_parquet(path)
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print("\nFirst row sample:")
    print(df.iloc[0])
    
    # Search for Broward anywhere in the dataframe if it's small
    # or check columns
    cols = [c for c in df.columns if 'Broward' in str(c)]
    print(f"Broward in columns: {cols}")
    
    # Check if a column has Broward
    for col in df.columns:
        try:
            if df[col].astype(str).str.contains('Broward', case=False).any():
                print(f"Found 'Broward' in column: {col}")
        except:
            pass
except Exception as e:
    print(f"Error: {e}")
