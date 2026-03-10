"""
Integrate Enhanced Data with Housing Model
Combines new data sources (Census, schools, crime, etc.) with existing model data
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime


def load_existing_model_data():
    """Load the existing model-ready data"""
    print("\n=== LOADING EXISTING MODEL DATA ===")
    
    data_file = 'broward_model_ready_data.csv'
    if not os.path.exists(data_file):
        print(f"❌ Error: {data_file} not found. Run run_full_pipeline.py first.")
        return None
    
    df = pd.read_csv(data_file, parse_dates=['Date']).set_index('Date')
    print(f"✓ Loaded existing data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"  Date range: {df.index.min()} to {df.index.max()}")
    print(f"  Columns: {', '.join(df.columns.tolist())}")
    
    return df


def integrate_census_data(df_base):
    """Integrate Census ACS data"""
    print("\n=== INTEGRATING CENSUS ACS DATA ===")
    
    census_file = 'broward_census_acs_data.csv'
    if not os.path.exists(census_file):
        print(f"⚠️  {census_file} not found. Run fetch_enhanced_data.py first.")
        return df_base
    
    df_census = pd.read_csv(census_file, parse_dates=['Date']).set_index('Date')
    print(f"✓ Loaded Census data: {df_census.shape[0]} rows, {df_census.shape[1]} columns")
    
    # Merge with base data
    df_merged = df_base.join(df_census, how='left')
    
    # Create percentage change features (economic indicators)
    if 'median_household_income' in df_merged.columns:
        df_merged['income_pct_change_12m'] = df_merged['median_household_income'].pct_change(12) * 100
    
    if 'total_population' in df_merged.columns:
        df_merged['population_pct_change_12m'] = df_merged['total_population'].pct_change(12) * 100
    
    new_cols = [c for c in df_merged.columns if c not in df_base.columns]
    print(f"✓ Added {len(new_cols)} Census features: {', '.join(new_cols[:5])}{'...' if len(new_cols) > 5 else ''}")
    
    return df_merged


def add_school_quality_features(df):
    """Add free school quality proxy features from NCES/Urban data."""
    print("\n=== ADDING SCHOOL QUALITY FEATURES ===")

    school_file = 'broward_school_quality_free_data.csv'
    if not os.path.exists(school_file):
        print(f"⚠️  {school_file} not found. Run fetch_enhanced_data.py first.")
        return df

    school_df = pd.read_csv(school_file, parse_dates=['Date']).set_index('Date')
    before_cols = set(df.columns)
    df = df.join(school_df, how='left')

    added_cols = [c for c in df.columns if c not in before_cols]
    print(f"✓ Added {len(added_cols)} school quality proxy features")
    if added_cols:
        print(f"  Features: {', '.join(added_cols)}")

    return df


def add_crime_rate_features(df):
    """Add crime rate features"""
    print("\n=== ADDING CRIME RATE FEATURES ===")
    
    # Placeholder - would come from FBI UCR or local police data
    # Broward County crime rates (per 100k population)
    # These would actually be time-varying monthly data
    
    print("⚠️  Crime data not yet available")
    print("  Note: Implementation requires FBI UCR API or local police data")
    print("  Typical features: violent_crime_rate, property_crime_rate")
    
    # Placeholder feature (would be replaced with real data)
    # df['property_crime_rate'] = 2800  # per 100k (example)
    # df['violent_crime_rate'] = 450    # per 100k (example)
    
    return df


def add_flood_risk_features(df):
    """Add flood risk features"""
    print("\n=== ADDING FLOOD RISK FEATURES ===")
    
    # Placeholder - would come from FEMA flood zone classifications
    # Requires spatial join with property locations
    
    print("⚠️  Flood risk data not yet available")
    print("  Note: Implementation requires FEMA shapefiles and property coordinates")
    print("  Typical features: flood_zone (A/AE/X), base_flood_elevation")
    
    return df


def add_building_permit_features(df):
    """Add building permit features as leading indicators"""
    print("\n=== ADDING BUILDING PERMIT FEATURES ===")
    
    # Building permits are a leading indicator of housing supply
    # Would fetch from Census Building Permits Survey
    
    print("⚠️  Building permit data not yet available")
    print("  Note: Implementation requires Census Building Permits API")
    print("  Typical features: new_units_authorized, permit_valuations")
    
    return df


def create_interaction_features(df):
    """Create interaction features between existing and new variables"""
    print("\n=== CREATING INTERACTION FEATURES ===")
    
    interactions_created = 0
    
    # Income × Mortgage Rate interaction
    if 'median_household_income' in df.columns and 'MORTGAGE30US' in df.columns:
        # Affordability index: higher income = can afford higher rates
        df['affordability_index'] = df['median_household_income'] / (df['MORTGAGE30US'] * 1000)
        interactions_created += 1
    
    # Population growth × Unemployment (demand pressure)
    if 'population_pct_change_12m' in df.columns and 'FLBROW5URN' in df.columns:
        df['demand_pressure'] = df['population_pct_change_12m'] - df['FLBROW5URN']
        interactions_created += 1
    
    # Education × Income (market sophistication)
    if 'education_pct_bachelors' in df.columns and 'median_household_income' in df.columns:
        df['education_income_index'] = (df['education_pct_bachelors'] / 100) * (df['median_household_income'] / 100000)
        interactions_created += 1
    
    print(f"✓ Created {interactions_created} interaction features")
    
    return df


def handle_missing_values(df):
    """Handle missing values in enhanced dataset"""
    print("\n=== HANDLING MISSING VALUES ===")
    
    # Report missing values
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_report = pd.DataFrame({'missing_count': missing, 'missing_pct': missing_pct})
    missing_report = missing_report[missing_report['missing_count'] > 0].sort_values('missing_count', ascending=False)
    
    if len(missing_report) > 0:
        print(f"  Columns with missing values:")
        for col, row in missing_report.head(10).iterrows():
            print(f"    {col}: {row['missing_count']} ({row['missing_pct']}%)")
    
    # Forward-fill annual data that's expanded to monthly
    annual_columns = ['median_household_income', 'total_population', 'education_pct_bachelors', 
                      'homeownership_rate', 'median_home_value_census']
    existing_annual = [c for c in annual_columns if c in df.columns]
    
    if existing_annual:
        df[existing_annual] = df[existing_annual].fillna(method='ffill')
        print(f"✓ Forward-filled {len(existing_annual)} annual data columns")
    
    # Drop rows with any remaining NaN in critical columns
    critical_cols = ['ZHVI', 'MORTGAGE30US', 'FLBROW5URN']
    existing_critical = [c for c in critical_cols if c in df.columns]
    
    before_len = len(df)
    df = df.dropna(subset=existing_critical)
    after_len = len(df)
    
    if before_len != after_len:
        print(f"✓ Dropped {before_len - after_len} rows with missing critical values")
    
    return df


def save_enhanced_data(df):
    """Save the enhanced dataset"""
    print("\n=== SAVING ENHANCED DATA ===")
    
    output_file = 'broward_model_enhanced_data.csv'
    df.to_csv(output_file)
    
    print(f"✓ Saved to: {output_file}")
    print(f"  Final shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  Date range: {df.index.min()} to {df.index.max()}")
    
    # Feature summary
    print("\n  Feature categories:")
    original_features = ['ZHVI', 'MORTGAGE30US', 'FLBROW5URN', 'CPIAUCSL', 
                         'Mortgage_3M_Lag', 'Mortgage_6M_Lag', 'Unemployment_3M_Lag']
    census_features = [c for c in df.columns if any(k in c.lower() for k in ['income', 'population', 'education', 'homeownership'])]
    interaction_features = [c for c in df.columns if any(k in c.lower() for k in ['affordability', 'demand_pressure', 'index'])]
    
    print(f"    - Original FRED/Zillow: {len([c for c in original_features if c in df.columns])}")
    print(f"    - Census/Demographics: {len(census_features)}")
    print(f"    - Interactions: {len(interaction_features)}")
    print(f"    - Other: {df.shape[1] - len(original_features) - len(census_features) - len(interaction_features)}")
    
    return output_file


def generate_integration_report(df_original, df_enhanced):
    """Generate a report comparing original vs enhanced dataset"""
    print("\n" + "=" * 70)
    print("INTEGRATION REPORT")
    print("=" * 70)
    
    report = {
        'integration_date': datetime.now().isoformat(),
        'original_dataset': {
            'rows': len(df_original),
            'columns': len(df_original.columns),
            'features': df_original.columns.tolist(),
            'date_range': f"{df_original.index.min()} to {df_original.index.max()}"
        },
        'enhanced_dataset': {
            'rows': len(df_enhanced),
            'columns': len(df_enhanced.columns),
            'features': df_enhanced.columns.tolist(),
            'date_range': f"{df_enhanced.index.min()} to {df_enhanced.index.max()}"
        },
        'changes': {
            'new_features': [c for c in df_enhanced.columns if c not in df_original.columns],
            'features_added_count': len(df_enhanced.columns) - len(df_original.columns),
            'rows_change': len(df_enhanced) - len(df_original)
        }
    }
    
    print(f"\nOriginal Dataset:")
    print(f"  Rows: {report['original_dataset']['rows']}")
    print(f"  Columns: {report['original_dataset']['columns']}")
    
    print(f"\nEnhanced Dataset:")
    print(f"  Rows: {report['enhanced_dataset']['rows']}")
    print(f"  Columns: {report['enhanced_dataset']['columns']}")
    print(f"  Features Added: {report['changes']['features_added_count']}")
    
    print(f"\nNew Features:")
    for feature in report['changes']['new_features'][:15]:
        print(f"  - {feature}")
    if len(report['changes']['new_features']) > 15:
        print(f"  ... and {len(report['changes']['new_features']) - 15} more")
    
    # Save report
    import json
    with open('data_integration_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print("\n✓ Saved integration_report.json")
    print("=" * 70)
    
    return report


def main():
    """Main integration workflow"""
    print("=" * 70)
    print("BROWARD COUNTY HOUSING MODEL - DATA INTEGRATION")
    print("=" * 70)
    print("\nIntegrating enhanced data sources with existing model data...\n")
    
    # Load existing data
    df_original = load_existing_model_data()
    if df_original is None:
        return
    
    df = df_original.copy()
    
    # Integrate various data sources
    df = integrate_census_data(df)
    df = add_school_quality_features(df)
    df = add_crime_rate_features(df)
    df = add_flood_risk_features(df)
    df = add_building_permit_features(df)
    
    # Create interaction features
    df = create_interaction_features(df)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Save enhanced dataset
    output_file = save_enhanced_data(df)
    
    # Generate report
    report = generate_integration_report(df_original, df)
    
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print(f"\n1. Enhanced data saved to: {output_file}")
    print("2. Review data_integration_report.json for details")
    print("3. Update train_broward_model.py to use enhanced data")
    print("4. Run: python train_broward_model_enhanced.py")
    print("5. Compare model performance with original")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
