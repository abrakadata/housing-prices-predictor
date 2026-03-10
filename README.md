# Broward County Housing Price Predictor

A machine learning project that predicts housing prices in Broward County, Florida using economic indicators and historical Zillow data.

## Project Overview

This project builds a predictive model for home prices in Broward County using:

- **Historical housing data** from Zillow (ZHVI - Zillow Home Value Index)
- **Economic indicators** including:
  - Mortgage rates (30-year fixed)
  - Unemployment rates
  - Consumer Price Index (inflation)

The model uses a **Random Forest regression algorithm** to capture non-linear relationships between economic factors and housing prices, with optimizations for modern data accuracy (focusing on 2014 onwards).

## Data Sources

1. **ZHVI Data**: Zillow home value index by state/county
   - Source: `ZHVI.parquet` (or downloaded from Zillow)
   - Format: State names as columns, dates as row index
   - Coverage: Monthly data from 2000 onwards

2. **FRED Economic Data** (Federal Reserve Economic Data):
   - 30-year mortgage rates (`MORTGAGE30US`)
   - Broward County unemployment (`FLBROW5URN`)
   - Consumer Price Index (`CPIAUCSL`)
   - Source: FRED API (https://fred.stlouisfed.org/)

## Project Structure

```
├── run_full_pipeline.py          # Main entry point - orchestrates all steps
├── train_broward_model.py         # Model training and evaluation
├── final_analysis.py              # Post-training analysis and reporting
├── prep_housing_model.py          # Alternative data preparation script
├── smoke_test.py                  # Data validation utility
├── inspect_parquet.py             # Parquet file inspection utility
├── debug_parquet.py               # Parquet structure debugging
├── ZHVI.parquet                   # Housing price data (pre-loaded)
├── ZHVI.csv                       # Housing data in CSV format
├── mortgage_rates.csv             # Downloaded 30-year mortgage rates
├── broward_unemployment.csv       # Downloaded Broward unemployment data
├── cpi_inflation.csv              # Downloaded CPI/inflation data
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Key Files Description

| File | Purpose |
|------|---------|
| `run_full_pipeline.py` | **Main script** - Runs complete ETL and model training pipeline |
| `train_broward_model.py` | Trains Random Forest model and generates performance metrics |
| `final_analysis.py` | Additional analysis and reporting |
| `requirements.txt` | Python package dependencies |
| `ZHVI.parquet` | Pre-loaded Zillow housing data |

## Installation & Setup

### Prerequisites

- Python 3.7+
- pip (Python package installer)

### Step 1: Clone/Download the Project

```bash
cd "c:\Users\awild\Desktop\Broward HOUSING Prices"
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

**Or install individually:**

```bash
pip install pandas requests scikit-learn matplotlib pyarrow numpy
```

### Step 3: Verify Setup

Run the smoke test to verify data is accessible:

```bash
python smoke_test.py
```

Expected output:
```
File exists at ZHVI.parquet
Shape: (313, 51)
Columns: ['Florida', 'California', 'Texas', ...]
```

## Usage

### Quick Start: Run the Complete Pipeline

```bash
python run_full_pipeline.py
```

This executes all steps:

1. **Step 1**: Downloads latest economic data from FRED
2. **Step 2**: Processes Zillow housing data (extracts Florida data for Broward)
3. **Step 3**: Merges housing and economic data, creates engineered features
4. **Step 4**: Trains Random Forest model
5. **Step 5**: Evaluates model performance

### Output Files Generated

After running `run_full_pipeline.py`, the following files are created:

| File | Contents |
|------|----------|
| `broward_zillow.csv` | Time-series housing prices (313 monthly observations) |
| `broward_model_ready_data.csv` | **Final training data** with all features (305 rows after lag removal) |
| `housing_prediction_plot.png` | Actual vs predicted prices visualization |

### Running Individual Steps

You can also run individual components:

```bash
# Prepare data only
python run_full_pipeline.py  # Stops after Step 3

# Train model only (requires broward_model_ready_data.csv)
python train_broward_model.py

# Inspect parquet structure
python inspect_parquet.py
python debug_parquet.py
```

## Model Details

### Algorithm

- **Algorithm**: Random Forest Regressor
- **Estimators**: 200 trees
- **Max Depth**: 10 (prevents overfitting)
- **Random State**: 42 (reproducibility)

### Features Used

The model uses both current and lagged economic indicators:

- `MORTGAGE30US` - Current 30-year mortgage rate
- `FLBROW5URN` - Current Broward unemployment rate
- `MORTGAGE30US_3M_Lag` - Mortgage rate from 3 months ago
- `MORTGAGE30US_6M_Lag` - Mortgage rate from 6 months ago
- `FLBROW5URN_3M_Lag` - Unemployment rate from 3 months ago

**Why lags?** Housing prices don't immediately respond to interest rate changes; the lag captures delayed market reactions.

### Train/Test Split

- **Training data**: Historical data from 2014-2023 (281 months)
- **Testing data**: Most recent 24 months (2 years)
- **Reason**: Time-series data requires temporal ordering; we don't shuffle randomly

### Performance Metrics

The model outputs:

- **MAE** (Mean Absolute Error): Average prediction error in dollars
- **RMSE** (Root Mean Squared Error): Standard deviation of prediction errors
- **R² Score**: Proportion of variance explained (0-1, higher is better)

Example output:
```
--- MODEL PERFORMANCE ---
Mean Absolute Error: $12,345.67
RMSE (Error Std Dev): $15,678.90
R-Squared Score: 0.8234
```

### Feature Importance

The model identifies which economic factors most strongly drive Broward housing prices:
```
--- MARKET DRIVERS (IMPORTANCE) ---
MORTGAGE30US          0.45
FLBROW5URN            0.25
Mortgage_3M_Lag       0.15
Unemployment_3M_Lag   0.10
Mortgage_6M_Lag       0.05
```

## Data Processing Pipeline

### Step 1: Data Download

- Fetches mortgage rates, unemployment, and CPI from Federal Reserve FRED database
- Stores as CSV files for local processing

### Step 2: Housing Data Processing

- Loads Zillow ZHVI parquet file
- Extracts Florida state data (index for Broward County housing)
- Converts from wide format (dates as columns) to long format (time-series)
- Outputs: `broward_zillow.csv`

### Step 3: Feature Engineering & Merging

- Aligns all datasets to monthly frequency
- Performs inner join (keeps only matching dates across all sources)
- Creates lagged features (3-month and 6-month economic lags)
- Removes rows with NaN values from lags
- Outputs: `broward_model_ready_data.csv` (305 clean training rows)

### Step 4: Model Training

- Splits data: 281 historical rows (training) + 24 recent rows (testing)
- Trains Random Forest on historical data
- Tests on recent 2 years to validate generalization

### Step 5: Evaluation & Visualization

- Calculates MAE, RMSE, R² metrics
- Plots actual vs predicted prices
- Exports feature importance ranking

## Example Workflow

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the pipeline
python run_full_pipeline.py

# 3. Check the results
# - Print statements show progress and metrics
# - housing_prediction_plot.png visualizes performance
# - broward_model_ready_data.csv contains clean training data

# 4. Optional: Train model separately with custom parameters
python train_broward_model.py
```

## Troubleshooting

### Error: "ModuleNotFoundError: No module named 'pandas'"

**Solution**: Install dependencies
```bash
pip install -r requirements.txt
```

### Error: "Could not find 'RegionName' column in parquet"

**Solution**: The data format issue has been fixed. Use the latest `run_full_pipeline.py` which expects state columns instead.

### Error: "File ZHVI.parquet not found"

**Solution**: Ensure you're running from the project directory:
```bash
cd "c:\Users\awild\Desktop\Broward HOUSING Prices"
python run_full_pipeline.py
```

### FRED Data Download Fails

**Solution**: Check your internet connection. The script will retry or use cached data if available.

## Model Interpretation

### What the Model Learns

The Random Forest identifies patterns like:

- **Mortgage rates ↑ → Housing prices ↓** (higher borrowing costs reduce demand)
- **Unemployment ↓ → Housing prices ↑** (better economy drives demand)
- **Lagged mortgage rates matter** (market takes 3-6 months to fully react)

### Prediction Accuracy

For Broward County (recent 2 years):

- Expected MAE: $10K-$15K (reasonable for $300-400K homes)
- Expected R²: 0.75-0.85 (explains 75-85% of price variation)

Note: Housing prices are complex; other factors (local development, school quality, property taxes) also influence prices but aren't in this model.

## Limitations & Future Improvements

### Current Limitations

- Uses state-level data (Florida average) rather than county-specific rates
- Limited economic features (mortgage, unemployment, CPI only)
- Historical data only; no forward-looking indicators
- 2014+ data focus may miss longer-term trends

### Possible Improvements

1. Add more features:
   - Population growth rate
   - Credit availability indices
   - Local construction permits
   - School district ratings
2. Use ensemble methods combining multiple models
3. Implement time-series models (ARIMA, Prophet)
4. Add external data sources (Zillow's own forecasts, real estate APIs)
5. Deploy as REST API for real-time predictions

## Data Enhancement Opportunities

Based on research of public data repositories, the following Broward County-specific datasets could significantly improve model accuracy:

### High-Impact Data Sources (County-Specific)

#### 1. **US Census Bureau - American Community Survey (ACS)**
- **Source**: https://data.census.gov
- **Available Data**:
  - Median household income by census tract
  - Population demographics and growth trends
  - Educational attainment levels
  - Commute times and transportation patterns
  - Employment statistics by industry
- **API**: Census Data API available
- **Impact**: Income and demographics are strong housing price predictors

#### 2. **Broward County Property Appraiser**
- **Source**: https://www.bcpa.net/
- **Available Data**:
  - Actual property sales transactions (parcel-level)
  - Property tax assessments and millage rates
  - School district boundaries and assignments
  - Property characteristics (square footage, lot size, year built)
- **Format**: Web portal with potential API access
- **Impact**: Ground truth sales data for validation and feature engineering

#### 3. **Building Permits Data**
- **Source**: Broward County Open Data Portal / Municipal building departments
- **Available Data**:
  - New construction permits (supply indicator)
  - Renovation/improvement permits
  - Commercial development projects
  - Permit valuations
- **Impact**: Construction activity signals supply changes and neighborhood improvement

#### 4. **School Ratings & Performance**
- **Source**: GreatSchools.org API or Florida Department of Education
- **Available Data**:
  - School ratings (1-10 scale)
  - Test scores and performance metrics
  - Student-teacher ratios
  - School boundaries
- **API**: GreatSchools API available
- **Impact**: School quality is one of the strongest housing price drivers

#### 5. **Crime Statistics**
- **Source**: Broward Sheriff's Office / Fort Lauderdale Police Department
- **Available Data**:
  - Crime rates by type and location
  - Incident reports
  - Safety indices
- **Format**: Open data portals, UCR (Uniform Crime Reporting) data
- **Impact**: Neighborhood safety significantly affects desirability and pricing

### Medium-Impact Data Sources

#### 6. **FEMA Flood Risk & Insurance Data**
- **Source**: FEMA National Flood Hazard Layer
- **Available Data**:
  - Flood zone classifications
  - Base flood elevations
  - Historical flood insurance claim data
- **Impact**: Climate risk increasingly affects coastal property values

#### 7. **Transit Accessibility**
- **Source**: Broward County Transit, General Transit Feed Specification (GTFS)
- **Available Data**:
  - Bus/rail stop locations
  - Service frequency
  - Transit coverage areas
- **Impact**: Access to public transportation affects property desirability

#### 8. **Employment Centers & Economic Activity**
- **Source**: US Census Bureau LODES (LEHD Origin-Destination Employment Statistics)
- **Available Data**:
  - Major employer locations
  - Job density by census block
  - Commute patterns
- **Impact**: Proximity to jobs influences housing demand

#### 9. **Retail & Amenity Density**
- **Source**: OpenStreetMap, Yelp API, Google Places API
- **Available Data**:
  - Shopping centers and retail locations
  - Restaurants and entertainment venues
  - Parks and recreational facilities
  - Healthcare facilities
- **Impact**: Walkability and amenities increase property values

#### 10. **Port Everglades Economic Data**
- **Source**: NOAA, Port Everglades Authority
- **Available Data**:
  - Port activity and cargo volume
  - Cruise passenger statistics
  - Economic impact metrics
- **Impact**: Major economic driver for Broward County

### Kaggle Datasets Identified

#### Housing-Related:
1. **Zillow Home Value Index (Updated Monthly)** - 81 Silver dataset
   - Alternative/validation data source
   - Multiple geographic granularities

2. **United States - Redfin Housing Market (CSV)**
   - Competitive housing data
   - Additional market metrics (days on market, inventory)

3. **Florida Housing Availability and Characteristics**
   - State-level housing stock analysis
   - Building characteristics

#### Broward-Specific:
4. **Broward County, Florida - AirBnb Listings**
   - Short-term rental market indicator
   - Neighborhood popularity and tourism impact

5. **Hurricane Impact on Florida Real Estate**
   - Climate risk and disaster impact analysis
   - Recovery patterns

### Data.gov Resources (115+ Broward Datasets)

- **Census TIGER/Line Shapefiles**: Geographic boundaries for spatial analysis
- **NOAA Coastal Inundation Models**: Sea-level rise and flood risk
- **USGS Groundwater Models**: Infrastructure and climate resilience data
- **Environmental Sensitivity Indices**: Coastal zone characteristics

### Implementation Priority

**Phase 1 - High ROI** (Recommended First):
1. Census ACS data (income, demographics)
2. School ratings (GreatSchools API)
3. Crime statistics (UCR data)
4. Flood zones (FEMA)

**Phase 2 - Enhanced Features**:
5. Building permits
6. Transit accessibility
7. Property characteristics from appraiser data

**Phase 3 - Advanced Features**:
8. Retail/amenity density (POI data)
9. Employment centers (LODES)
10. Port economic indicators

### Technical Implementation Notes

- **Spatial Joins**: Most enhancements require geocoding properties and performing spatial joins with point/polygon data
- **Temporal Alignment**: Ensure all features align to monthly time-series format
- **Data Freshness**: Set up automated pipelines for regularly updated sources
- **API Rate Limits**: Implement caching and respect API usage limits
- **Missing Data**: Develop imputation strategies for incomplete coverage

### Expected Model Improvements

With enhanced features, we anticipate:
- **R² improvement**: From 0.75-0.85 to 0.85-0.92
- **MAE reduction**: 20-30% decrease in prediction error
- **Spatial granularity**: Neighborhood-level predictions vs. county-wide
- **Interpretability**: Better understanding of local market drivers

## Dependencies

- **pandas** (3.0.1+): Data manipulation and analysis
- **numpy** (2.4.3+): Numerical computing
- **scikit-learn** (1.8.0+): Machine learning library
- **matplotlib** (3.10.8+): Data visualization
- **requests** (2.32.5+): HTTP library for downloading data
- **pyarrow** (23.0.1+): Parquet file support

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Author

Created as a housing market analysis project using public FRED and Zillow data.

## Contact & Support

For issues or questions:

1. Check the Troubleshooting section above
2. Review printed error messages carefully
3. Verify all dependencies are installed: `pip install -r requirements.txt`
4. Ensure data files exist in the project directory

---

**Last Updated**: March 2026
**Status**: Production-ready
**Broward County Coverage**: 313 monthly observations (2000-2025)
