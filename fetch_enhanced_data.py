"""
Enhanced Data Fetcher for Broward County Housing Model
Fetches additional data sources to improve model accuracy:
- Census ACS data (income, demographics)
- School ratings
- Crime statistics
- Flood risk data
- Building permits
"""

import pandas as pd
import requests
import json
import time
import os
from datetime import datetime

# Configuration
BROWARD_FIPS = "12011"  # Florida = 12, Broward = 011
CENSUS_API_KEY = os.getenv('CENSUS_API_KEY', 'YOUR_API_KEY_HERE')  # Get free key at https://api.census.gov/data/key_signup.html
URBAN_SCHOOLS_API = "https://educationdata.urban.org/api/v1/schools/ccd/directory"


def fetch_census_acs_data():
    """
    Fetch American Community Survey data for Broward County
    Includes: median income, population, education, employment
    """
    print("\n=== FETCHING CENSUS ACS DATA ===")
    
    if CENSUS_API_KEY == 'YOUR_API_KEY_HERE':
        print("⚠️  Census API key not configured. Get one free at:")
        print("   https://api.census.gov/data/key_signup.html")
        print("   Then set environment variable: CENSUS_API_KEY")
        return None
    
    # ACS 5-Year Estimates (most reliable for county-level data)
    base_url = "https://api.census.gov/data"
    
    # Years to fetch (2014-2023 to match our housing data)
    years = range(2014, 2024)
    
    # Variables to fetch
    variables = {
        'B19013_001E': 'median_household_income',
        'B01003_001E': 'total_population',
        'B25077_001E': 'median_home_value_census',
        'B23025_005E': 'unemployment_count',
        'B15003_022E': 'bachelors_degree_count',
        'B15003_001E': 'education_total',
        'B25003_002E': 'owner_occupied_units',
        'B25003_003E': 'renter_occupied_units'
    }
    
    var_string = ','.join(variables.keys())
    all_data = []
    
    for year in years:
        try:
            # Use ACS 5-year estimates
            url = f"{base_url}/{year}/acs/acs5"
            params = {
                'get': var_string,
                'for': f'county:{BROWARD_FIPS[2:]}',  # Last 3 digits
                'in': f'state:{BROWARD_FIPS[:2]}',      # First 2 digits
                'key': CENSUS_API_KEY
            }
            
            response = requests.get(url, params=params)
            response.raise_for_status()

            # Census returns an HTML page for invalid keys; detect this explicitly.
            if "invalid_key" in response.url.lower() or "<html" in response.text[:50].lower():
                print("  ✗ Census API key appears invalid or not yet activated.")
                print("    Verify key at https://api.census.gov/data/key_signup.html")
                return None

            try:
                data = response.json()
            except ValueError:
                print(f"  ✗ Non-JSON Census response for {year}. URL: {response.url}")
                return None

            if len(data) > 1:  # First row is headers
                row_data = {'year': year}
                headers = data[0]
                values = data[1]
                
                for i, header in enumerate(headers):
                    if header in variables:
                        var_name = variables[header]
                        try:
                            row_data[var_name] = float(values[i]) if values[i] not in [None, -666666666, -999999999] else None
                        except (ValueError, TypeError):
                            row_data[var_name] = None
                
                all_data.append(row_data)
                print(f"  ✓ Fetched ACS data for {year}")
            
            time.sleep(0.5)  # Rate limiting
            
        except Exception as e:
            print(f"  ✗ Failed to fetch {year}: {e}")
    
    if all_data:
        df = pd.DataFrame(all_data)
        
        # Calculate derived metrics
        if 'bachelors_degree_count' in df.columns and 'education_total' in df.columns:
            df['education_pct_bachelors'] = (df['bachelors_degree_count'] / df['education_total'] * 100).round(2)
        
        if 'owner_occupied_units' in df.columns and 'renter_occupied_units' in df.columns:
            total_units = df['owner_occupied_units'] + df['renter_occupied_units']
            df['homeownership_rate'] = (df['owner_occupied_units'] / total_units * 100).round(2)
        
        # Create monthly time series (repeat yearly values for each month)
        monthly_data = []
        for _, row in df.iterrows():
            for month in range(1, 13):
                monthly_row = row.copy()
                monthly_row['Date'] = pd.Timestamp(year=int(row['year']), month=month, day=1)
                monthly_data.append(monthly_row)
        
        df_monthly = pd.DataFrame(monthly_data)
        df_monthly = df_monthly.sort_values('Date').set_index('Date')
        df_monthly.drop('year', axis=1, inplace=True, errors='ignore')
        
        output_file = 'broward_census_acs_data.csv'
        df_monthly.to_csv(output_file)
        print(f"\n✓ Saved Census ACS data to {output_file}")
        print(f"  Rows: {len(df_monthly)}, Columns: {len(df_monthly.columns)}")
        return df_monthly
    
    return None


def fetch_school_quality_free_data(start_year=2014, end_year=2023):
    """
    Fetch free school quality proxy data for Broward County from the Urban
    Institute Education Data Portal (built from NCES CCD data).
    """
    print("\n=== FETCHING SCHOOL QUALITY (FREE NCES/URBAN DATA) ===")
    
    yearly_rows = []
    for year in range(start_year, end_year + 1):
        try:
            url = f"{URBAN_SCHOOLS_API}/{year}/"
            params = {"fips": "12", "per_page": 50000}
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            payload = response.json()
            records = payload.get("results", [])
            
            # county_code is a 5-digit county FIPS in this endpoint (e.g., 12011 for Broward)
            broward = [r for r in records if str(r.get("county_code")) == BROWARD_FIPS]
            if not broward:
                print(f"  ⚠ No Broward school records found for {year}")
                continue

            total_schools = len(broward)
            open_schools = [r for r in broward if str(r.get("school_status", "")).strip() == "1"]
            charter_count = sum(1 for r in broward if str(r.get("charter", "")).strip() == "1")
            title_i_count = sum(
                1 for r in broward
                if str(r.get("title_i_eligible", "")).strip() == "1" or str(r.get("title_i_schoolwide", "")).strip() == "1"
            )

            enrollment_values = [r.get("enrollment") for r in broward if isinstance(r.get("enrollment"), (int, float))]
            teacher_values = [r.get("teachers_fte") for r in broward if isinstance(r.get("teachers_fte"), (int, float))]

            total_enrollment = float(sum(enrollment_values)) if enrollment_values else None
            total_teachers_fte = float(sum(teacher_values)) if teacher_values else None
            student_teacher_ratio = (
                (total_enrollment / total_teachers_fte)
                if total_enrollment and total_teachers_fte and total_teachers_fte > 0
                else None
            )

            yearly_rows.append({
                "year": year,
                "school_count_total": total_schools,
                "school_count_open": len(open_schools),
                "charter_share_pct": round((charter_count / total_schools) * 100, 2) if total_schools else None,
                "title_i_share_pct": round((title_i_count / total_schools) * 100, 2) if total_schools else None,
                "total_enrollment": total_enrollment,
                "total_teachers_fte": total_teachers_fte,
                "student_teacher_ratio": round(student_teacher_ratio, 3) if student_teacher_ratio else None,
            })
            print(f"  ✓ Fetched school quality proxies for {year} ({total_schools} schools)")
            time.sleep(0.3)
        except Exception as e:
            print(f"  ✗ Failed to fetch school data for {year}: {e}")

    if not yearly_rows:
        print("  ⚠ No school data was fetched from free providers.")
        return None

    df = pd.DataFrame(yearly_rows)

    # Expand yearly school metrics to monthly rows for time-series joins.
    monthly_rows = []
    for _, row in df.iterrows():
        for month in range(1, 13):
            row_copy = row.copy()
            row_copy["Date"] = pd.Timestamp(year=int(row["year"]), month=month, day=1)
            monthly_rows.append(row_copy)

    df_monthly = pd.DataFrame(monthly_rows).sort_values("Date").set_index("Date")
    df_monthly.drop("year", axis=1, inplace=True, errors="ignore")

    out_file = "broward_school_quality_free_data.csv"
    df_monthly.to_csv(out_file)
    print(f"\n✓ Saved free school quality data to {out_file}")
    print(f"  Rows: {len(df_monthly)}, Columns: {len(df_monthly.columns)}")
    return df_monthly


def fetch_fema_flood_data():
    """
    Information about FEMA flood risk data for Broward County
    """
    print("\n=== FEMA FLOOD RISK DATA ===")
    print("📊 FEMA National Flood Hazard Layer data available at:")
    print("   https://msc.fema.gov/portal/home")
    print("\nBroward County Flood Zones:")
    print("  - Use FEMA Map Service Center to download shapefiles")
    print("  - Key zones: A (high risk), AE (detailed high risk), X (moderate/low)")
    print("  - Requires GIS processing to join with housing data")
    
    # Would typically download and process FEMA shapefiles
    flood_info = {
        'source': 'FEMA National Flood Hazard Layer',
        'url': 'https://msc.fema.gov/portal/home',
        'format': 'Shapefiles (GIS)',
        'implementation': 'Requires spatial join with property coordinates'
    }
    
    return flood_info


def fetch_crime_statistics():
    """
    Fetch crime statistics for Broward County
    Source: FBI UCR or local police departments
    """
    print("\n=== CRIME STATISTICS ===")
    print("📊 Crime data sources:")
    print("  1. FBI Uniform Crime Reporting (UCR)")
    print("     https://cde.ucr.cjis.gov/LATEST/webapp/#/pages/explorer/crime/crime-trend")
    print("  2. Broward Sheriff's Office Open Data")
    print("     https://www.sheriff.org/Connect/Pages/Statistics.aspx")
    print("  3. City-specific police departments")
    
    # FBI UCR API endpoint (example)
    # Note: Actual implementation would require FBI Crime Data API access
    crime_info = {
        'source': 'FBI UCR',
        'url': 'https://cde.ucr.cjis.gov/',
        'metrics': ['violent crime rate', 'property crime rate', 'total offenses'],
        'note': 'Requires FBI Crime Data API access or manual CSV download'
    }
    
    print(f"\n  Available metrics: {', '.join(crime_info['metrics'])}")
    return crime_info


def fetch_building_permits():
    """
    Fetch building permit data for Broward County
    """
    print("\n=== BUILDING PERMITS DATA ===")
    print("📊 Building permit sources:")
    print("  1. Broward County Building Division")
    print("     https://www.broward.org/Building/Pages/Default.aspx")
    print("  2. U.S. Census Building Permits Survey")
    print("     https://www.census.gov/construction/bps/")
    
    # Try Census Building Permits API
    try:
        # Broward County building permits (annual data available from Census)
        url = "https://api.census.gov/data/timeseries/eits/bps"
        # Example query - actual implementation would need proper parameters
        print("\n  Census Bureau Building Permits Survey API available")
        print("  Provides: new housing units authorized, valuations, types")
        
        permit_info = {
            'source': 'Census Building Permits Survey',
            'url': 'https://www.census.gov/construction/bps/',
            'frequency': 'Monthly',
            'note': 'County-level permits available via API'
        }
        
    except Exception as e:
        print(f"  Note: API implementation pending")
        permit_info = {'status': 'pending'}
    
    return permit_info


def create_data_manifest():
    """
    Create a manifest of all available enhanced data sources
    """
    manifest = {
        'created_at': datetime.now().isoformat(),
        'broward_county_fips': BROWARD_FIPS,
        'data_sources': {
            'census_acs': {
                'status': 'implemented' if CENSUS_API_KEY != 'YOUR_API_KEY_HERE' else 'requires_api_key',
                'api': 'https://api.census.gov/data',
                'variables': ['income', 'population', 'education', 'homeownership'],
                'time_range': '2014-2023'
            },
            'school_quality_free': {
                'status': 'implemented',
                'api': 'Urban Institute Education Data Portal (NCES CCD)',
                'url': 'https://educationdata.urban.org/documentation/',
                'variables': ['enrollment', 'teachers_fte', 'charter_share_pct', 'title_i_share_pct', 'student_teacher_ratio']
            },
            'fema_flood': {
                'status': 'manual_download_required',
                'url': 'https://msc.fema.gov/portal/home',
                'format': 'Shapefiles'
            },
            'crime_statistics': {
                'status': 'manual_download_required',
                'sources': ['FBI UCR', 'Broward Sheriff'],
                'url': 'https://cde.ucr.cjis.gov/'
            },
            'building_permits': {
                'status': 'available_via_census',
                'api': 'Census Building Permits Survey',
                'url': 'https://www.census.gov/construction/bps/'
            }
        }
    }
    
    with open('data_sources_manifest.json', 'w') as f:
        json.dump(manifest, f, indent=2)
    
    print("\n✓ Created data_sources_manifest.json")
    return manifest


def main():
    """
    Main execution function
    """
    print("=" * 70)
    print("BROWARD COUNTY HOUSING MODEL - ENHANCED DATA FETCHER")
    print("=" * 70)
    print("\nThis script fetches additional data sources to improve model accuracy.")
    print("Some data sources require API keys or manual downloads.\n")
    
    # Fetch available data
    census_data = fetch_census_acs_data()
    school_data = fetch_school_quality_free_data()
    flood_info = fetch_fema_flood_data()
    crime_info = fetch_crime_statistics()
    permit_info = fetch_building_permits()
    
    # Create manifest
    manifest = create_data_manifest()
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    if census_data is not None:
        print("✓ Census ACS data: Successfully fetched")
    else:
        print("⚠️  Census ACS data: API key required")
    
    if school_data is not None:
        print("✓ School quality (free NCES/Urban): Successfully fetched")
    else:
        print("⚠️  School quality (free NCES/Urban): Fetch failed")
    print("⚠️  FEMA flood data: Manual download required")
    print("⚠️  Crime statistics: Manual download or API access required")
    print("⚠️  Building permits: Available via Census API (implementation pending)")
    
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("\n1. Get Census API key: https://api.census.gov/data/key_signup.html")
    print("2. Set environment variable: set CENSUS_API_KEY=your_key_here")
    print("3. (Optional) Add FLDOE report card metrics: https://www.fldoe.org/accountability/")
    print("4. Download FEMA flood maps: https://msc.fema.gov/portal/home")
    print("5. Download crime data: https://cde.ucr.cjis.gov/")
    print("\nOnce data is fetched, run: python integrate_enhanced_data.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
