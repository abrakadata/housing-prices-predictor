import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

def train_model():
    # 1. Load the merged data
    data_path = 'broward_model_ready_data.csv'
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Please run the data preparation script first.")
        return

    df = pd.read_csv(data_path, parse_dates=['Date']).set_index('Date')
    df = df.sort_index()

    # OPTIMIZATION: Discard pre-2014 data to improve modern predictive accuracy
    df = df[df.index >= '2014-01-01']
    print(f"Limiting historical data to {len(df)} months (2014 onwards) for optimized accuracy...")

    # 2. Define Features and Target
    # We use economic indicators and their lags to predict the current ZHVI
    features = [
        'MORTGAGE30US', 
        'FLBROW5URN', 
        'Mortgage_3M_Lag', 
        'Mortgage_6M_Lag', 
        'Unemployment_3M_Lag'
    ]
    target = 'ZHVI'

    X = df[features]
    y = df[target]

    # 3. Time-Series Split (Crucial for Housing)
    # Housing data is sequential; we don't want to shuffle addresses/dates randomly.
    # We train on the past and test on the most recent 24 months.
    split_index = len(df) - 24
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    print(f"Training on {len(X_train)} samples (historical)...")
    print(f"Testing on {len(X_test)} samples (most recent 2 years)...")

    # 4. Train Random Forest
    # Random Forest is excellent for capturing non-linear impacts of interest rates
    model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
    model.fit(X_train, y_train)

    # 5. Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\n--- MODEL PERFORMANCE ---")
    print(f"Mean Absolute Error: ${mae:,.2f}")
    print(f"RMSE (Error Std Dev): ${rmse:,.2f}")
    print(f"R-Squared Score: {r2:.4f}")

    # 6. Feature Importance
    # This shows what actually drives Broward prices (e.g. Mortgage rates vs Unemployment)
    importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    print("\n--- MARKET DRIVERS (IMPORTANCE) ---")
    print(importances)

    # 7. Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(df.index[split_index:], y_test, label='Actual Price (Zillow)', color='blue')
    plt.plot(df.index[split_index:], y_pred, label='Predicted Price', color='red', linestyle='--')
    plt.title('Broward County Housing Price: Actual vs Model Predicted')
    plt.ylabel('Home Value Index (ZHVI)')
    plt.xlabel('Year')
    plt.legend()
    plt.grid(True)
    plt.savefig('housing_prediction_plot.png')
    print("\nResult plot saved as 'housing_prediction_plot.png'")

    # 8. Forecasting function
    def forecast_next(latest_economy):
        """
        Expects a dict with: {'MORTGAGE30US', 'FLBROW5URN', 'Mortgage_3M_Lag', 'Mortgage_6M_Lag', 'Unemployment_3M_Lag'}
        """
        input_df = pd.DataFrame([latest_economy])
        prediction = model.predict(input_df)[0]
        return prediction

    print("\nModel Training Complete.")

if __name__ == "__main__":
    train_model()
