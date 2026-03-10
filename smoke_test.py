import pandas as pd
import os
import sys

# Try to load the parquet and print shape
path = 'ZHVI.parquet'
try:
    if os.path.exists(path):
        print(f"File exists at {path}")
        df = pd.read_parquet(path)
        print(f"Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()[:10]}...")
    else:
        print(f"File NOT found at {path}")
except Exception as e:
    print(f"Error reading parquet: {e}")
    sys.exit(1)
