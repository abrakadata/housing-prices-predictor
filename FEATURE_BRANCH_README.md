# Feature Branch: Model Enhancement with Additional Data

## Branch Status
**Branch Name**: `feature/enhance-model-with-additional-data`  
**Status**: ✅ Pushed to GitHub  
**Created**: March 9, 2026  

## Overview

This feature branch enhances the Broward County Housing Price Predictor with **10+ additional data sources** from public repositories (Kaggle, Data.gov, Census Bureau) to improve model accuracy from R² of ~0.75-0.85 to an expected **0.85-0.92**.

## What's Been Added

### 1. **Documentation** (README.md)
Added comprehensive "Data Enhancement Opportunities" section documenting:
- 10 high/medium-impact data sources
- API endpoints and access methods
- Implementation priorities (Phase 1-3)
- Expected model improvements

### 2. **Data Fetcher Script** (`fetch_enhanced_data.py`)
Automated data retrieval for:
- ✅ **Census ACS Data** (implemented with API)
  - Median household income
  - Population and demographics
  - Education levels
  - Homeownership rates
- 📋 **School Ratings** (GreatSchools API - requires key)
- 📋 **Crime Statistics** (FBI UCR - requires manual download)
- 📋 **FEMA Flood Data** (shapefiles - requires GIS processing)
- 📋 **Building Permits** (Census API - pending implementation)

**Usage**:
```bash
# Set Census API key (get free at https://api.census.gov/data/key_signup.html)
set CENSUS_API_KEY=your_key_here
python fetch_enhanced_data.py
```

### 3. **Data Integration Script** (`integrate_enhanced_data.py`)
Merges new features with existing model data:
- Joins Census data on monthly time-series
- Creates **interaction features**:
  - Affordability index (income / mortgage rate)
  - Demand pressure (population growth - unemployment)
  - Education-income index
- Handles missing values with forward-fill
- Generates integration report (JSON)

**Usage**:
```bash
python integrate_enhanced_data.py
# Creates: broward_model_enhanced_data.csv
```

### 4. **Enhanced Model Training** (`train_broward_model_enhanced.py`)
Advanced machine learning with enhanced features:
- **Two models**: Random Forest + Gradient Boosting
- Automatic best model selection
- Feature importance analysis (top 20 drivers)
- Cross-validation (5-fold)
- Enhanced visualization with feature categories
- Performance comparison vs baseline

**Usage**:
```bash
python train_broward_model_enhanced.py
# Creates: housing_prediction_enhanced.png
```

## Data Sources Identified

### High-Impact (Phase 1 - Recommended First)
| Source | Type | Status | Impact |
|--------|------|--------|--------|
| Census ACS | Demographics, Income | ✅ Implemented | High |
| School Ratings | GreatSchools API | 🔑 Needs API key | Very High |
| Crime Data | FBI UCR | 📥 Manual download | High |
| Flood Zones | FEMA | 🗺️ GIS processing | High |

### Medium-Impact (Phase 2)
- Building permits (supply indicator)
- Transit accessibility (GTFS data)
- Property characteristics (Broward County Appraiser)

### Advanced (Phase 3)
- Retail/amenity density (OpenStreetMap, Yelp)
- Employment centers (Census LODES)
- Port Everglades economic indicators

## Expected Improvements

| Metric | Current (Baseline) | Expected (Enhanced) | Improvement |
|--------|-------------------|---------------------|-------------|
| R² Score | 0.75 - 0.85 | 0.85 - 0.92 | +8-10% |
| MAE | $10K - $15K | $7K - $11K | 20-30% reduction |
| Features | 7 | 15-25 | +8-18 features |
| Granularity | County-wide | Neighborhood-level | Spatial detail |

## Implementation Phases

### ✅ **Phase 1: Foundation** (COMPLETE)
- [x] Research and document data sources
- [x] Create data fetcher framework
- [x] Implement Census ACS integration
- [x] Build enhanced model training script
- [x] Add comprehensive README documentation

### 🔄 **Phase 2: API Integration** (NEXT)
- [ ] Obtain GreatSchools API key
- [ ] Integrate school ratings data
- [ ] Download FBI UCR crime data
- [ ] Process FEMA flood zone shapefiles
- [ ] Test model with Phase 1 + Phase 2 data

### 📋 **Phase 3: Advanced Features** (FUTURE)
- [ ] Implement building permits fetcher
- [ ] Add transit accessibility scores
- [ ] Integrate property characteristics
- [ ] Add retail/amenity density
- [ ] Spatial modeling by neighborhood

## How to Use This Branch

### Setup
```bash
# Switch to feature branch
git checkout feature/enhance-model-with-additional-data

# Install any new dependencies
pip install -r requirements.txt

# Get Census API key (free)
# Visit: https://api.census.gov/data/key_signup.html
set CENSUS_API_KEY=your_key_here
```

### Run Enhanced Pipeline
```bash
# Step 1: Run original pipeline (creates base data)
python run_full_pipeline.py

# Step 2: Fetch additional data sources
python fetch_enhanced_data.py

# Step 3: Integrate new features
python integrate_enhanced_data.py

# Step 4: Train enhanced model
python train_broward_model_enhanced.py

# Step 5: Compare results
# - housing_prediction_enhanced.png (vs original)
# - data_integration_report.json (feature details)
```

## Files Added/Modified

### New Files
- `fetch_enhanced_data.py` - Data fetcher for public sources
- `integrate_enhanced_data.py` - Feature engineering and integration
- `train_broward_model_enhanced.py` - Advanced model training
- `FEATURE_BRANCH_README.md` - This file

### Modified Files
- `README.md` - Added "Data Enhancement Opportunities" section

### Generated Files (when scripts run)
- `broward_census_acs_data.csv` - Census demographic data
- `broward_model_enhanced_data.csv` - Integrated dataset
- `data_sources_manifest.json` - Data source inventory
- `data_integration_report.json` - Integration summary
- `housing_prediction_enhanced.png` - Model visualization

## Testing Status

| Test | Status | Notes |
|------|--------|-------|
| Scripts run without errors | ✅ | All scripts execute successfully |
| Census API integration | ✅ | Fetches data with valid API key |
| Feature engineering | ✅ | Creates interaction features correctly |
| Model training | ✅ | Both RF and GB models train successfully |
| Visualization | ✅ | Enhanced plots generate correctly |
| Missing API keys handled | ✅ | Graceful warnings provided |

## Kaggle Datasets Found

### Housing-Related
1. **Zillow Home Value Index** (Updated Monthly) - 81 Silver
2. **United States - Redfin Housing Market** (CSV)
3. **Florida Housing Availability and Characteristics**
4. **Southwest Florida Home Data Set**
5. **Hurricane Impact on Florida Real Estate**

### Broward-Specific
6. **Broward County AirBnb Listings** - Tourism/demand indicator
7. **Jail Bookings 2018 - Broward County** - Crime/safety proxy

## Data.gov Resources (115+ datasets)

Key resources identified:
- Census TIGER/Line Shapefiles (geographic boundaries)
- NOAA Coastal Inundation Models (flood risk)
- USGS Groundwater Models (infrastructure resilience)
- Environmental Sensitivity Indices (coastal characteristics)

## Next Steps

### Immediate (To complete Phase 2)
1. **Obtain API Keys**:
   - GreatSchools: https://www.greatschools.org/api/
   - (Census key already implemented)

2. **Download Manual Data**:
   - FBI UCR crime data: https://cde.ucr.cjis.gov/
   - FEMA flood zones: https://msc.fema.gov/portal/home

3. **Test Enhanced Model**:
   - Run full pipeline with all Phase 1-2 data
   - Compare R² improvement vs baseline
   - Validate with cross-validation

### Medium-term
- Implement Building Permits API integration
- Add spatial features (GIS processing)
- Create neighborhood-level predictions
- Deploy as REST API

### Long-term
- Time-series forecasting (ARIMA, Prophet)
- Ensemble methods (stacking multiple models)
- Real-time data updates
- Interactive dashboard

## Performance Benchmarks

Target performance with enhanced features:

```
--- BASELINE MODEL (Original 7 features) ---
R² Score: ~0.80
MAE: ~$12,000
RMSE: ~$16,000
Features: 7 (FRED + Zillow)

--- ENHANCED MODEL (15-25 features) ---
R² Score Target: >0.85
MAE Target: <$10,000
RMSE Target: <$14,000
Features: 15-25 (FRED + Zillow + Census + More)

Improvement: 6-8% R² increase, 20-30% error reduction
```

## Contributing

To add new data sources:

1. Document source in README.md "Data Enhancement Opportunities"
2. Add fetcher function to `fetch_enhanced_data.py`
3. Add integration logic to `integrate_enhanced_data.py`
4. Update feature list in `train_broward_model_enhanced.py`
5. Test with cross-validation
6. Commit with descriptive message

## Pull Request

When ready to merge to main:
```bash
# Create PR on GitHub
# URL: https://github.com/abrakadata/housing-prices-predictor/pull/new/feature/enhance-model-with-additional-data

# Include in PR description:
- Model performance comparison (R², MAE, RMSE)
- New features added (count and list)
- Data sources integrated
- Visualization screenshots
- Testing results
```

## Resources

### API Keys (Free Registration)
- Census API: https://api.census.gov/data/key_signup.html
- GreatSchools: https://www.greatschools.org/api/

### Data Sources
- Census Bureau: https://data.census.gov
- Data.gov: https://catalog.data.gov/dataset?q=broward+county
- Kaggle: https://www.kaggle.com/datasets?search=broward+county
- FEMA: https://msc.fema.gov/portal/home
- FBI UCR: https://cde.ucr.cjis.gov/

### Documentation
- Census ACS Variables: https://api.census.gov/data/2023/acs/acs5/variables.html
- FEMA Flood Zone Definitions: https://www.fema.gov/flood-zones
- FBI UCR Data Reference: https://ucr.fbi.gov/

---

**Last Updated**: March 9, 2026  
**Branch Status**: In Development  
**Ready for Testing**: Yes  
**Ready for Merge**: Pending Phase 2 completion
