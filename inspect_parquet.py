import pandas as pd
import json

try:
    dfpath = 'ZHVI.parquet'
    df = pd.read_parquet(dfpath)
    info = {
        "columns": df.columns.tolist(),
        "shape": df.shape,
        "sample": df.head(5).to_dict()
    }
    with open('parquet_info.json', 'w') as f:
        json.dump(info, f)
    print("Success")
except Exception as e:
    with open('parquet_error.txt', 'w') as f:
        f.write(str(e))
    print(f"Error: {e}")
