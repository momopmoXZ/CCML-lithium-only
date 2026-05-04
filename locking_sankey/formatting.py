import pandas as pd
import json
import os
import sys
from pathlib import Path

# Line 8-9: Add the project root to sys.path so we can import internal utilities located in the 'utils/' folder.
# This is necessary because this script runs from a subdirectory ('locking_sankey/').
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# Line 11-13: Import local data loading/saving helpers and shared cleaning logic for companies and countries.
from locking_sankey.utils import pull_local_excel, save_local_csv, FILE_PATHS
from utils.companies import clean_company_name, shorten_company_name
from utils.countries import rename_countries

def preprocessing_pipeline():
    """
    This file acts as the 'Data Cleaner'. It takes raw, messy Excel files from the CCML Research folders
    and turns them into structured CSVs that we can use for matching.
    """
    print("--- Starting Preprocessing Pipeline ---")
    
    # 1. Load Data
    # Why: We need to pull the raw tables from external Excel files into memory.
    # We use 'skiprows' because Benchmark data often has several lines of header metadata before the table starts.
    print("\n[Step 1] Loading local datasets...")
    lithium_mines = pull_local_excel("lithium_mines", sheet_name="Li Supply", skiprows=7)
    lithium_processing = pull_local_excel("lithium_processing", sheet_name="Li Chemical Supply", skiprows=7)
    cathode_supply = pull_local_excel("cathode_supply", sheet_name="Total Supply", skiprows=7)
    batteries_manufacture = pull_local_excel("batteries_manufacture", sheet_name="Cell Supply", skiprows=8)
    
    # 2. Partnership data
    li_p = pull_local_excel("lithium_partnership", sheet_name=0, skiprows=0)
    cat_p = pull_local_excel("cathode_partnership", sheet_name=0, skiprows=0)
    bat_p = pull_local_excel("batteries_partnership", sheet_name=0, skiprows=0)

    # 2. Node IDs - Ensure Global Uniqueness per Site + Product
    print("\n[Step 2] Assigning unique Node IDs (Name + Stage + Type)...")
    node_to_id = {}
    
    # 2.1 Filter out summary rows (rows with no Asset Name / Facility Name)
    def clean_rows(df, stage_name):
        if df is None: return None
        df.columns = df.columns.str.strip()
        asset_col = next((c for c in df.columns if c in ["Asset Name", "Facility Name", "Facility name"]), None)
        if asset_col:
            before = len(df)
            df = df.dropna(subset=[asset_col])
            print(f"  - [{stage_name}] Cleaned {before - len(df)} summary/empty rows.")
        return df

    lithium_mines = clean_rows(lithium_mines, "lithium_mines")
    lithium_processing = clean_rows(lithium_processing, "lithium_processing")
    cathode_supply = clean_rows(cathode_supply, "cathode_supply")
    batteries_manufacture = clean_rows(batteries_manufacture, "batteries_manufacture")

    # Define mapping configs: (df, stage_name, product_col)
    stage_configs = [
        (lithium_mines, "mining", "Ore Type"),
        (lithium_processing, "processing", "Product 1"),
        (cathode_supply, "cathode", "Category"),
        (batteries_manufacture, "battery", "Primary Cell Format")
    ]
    
    for df, stage, p_col in stage_configs:
        if df is None:
            continue
            
        # Line 51: Clean column names by stripping trailing/leading whitespace.
        df.columns = df.columns.str.strip()

        # Line 54-57: Find the column that contains the name of the facility/mine.
        # Why: Different Excel files use different headers ('Asset Name' vs 'Facility name').
        asset_col = "Asset Name" if "Asset Name" in df.columns else None
        if not asset_col:
            if "Facility Name" in df.columns: asset_col = "Facility Name"
            elif "Facility name" in df.columns: asset_col = "Facility name"
        
        if asset_col:
            # Line 61: Create a unique key using (Asset Name, Stage, Product Category).
            # This ensures that a mine producing multiple ores gets separate node IDs if needed.
            def get_id(row):
                name = str(row[asset_col]).strip()
                prod = str(row.get(p_col, "Unknown")).strip()
                key = (name, stage, prod)
                if key not in node_to_id:
                    node_to_id[key] = len(node_to_id)
                return node_to_id[key]
            
            # Line 69: Apply the ID generator to every row in the dataframe.
            df["node_id"] = df.apply(get_id, axis=1).astype(int)
        else:
            print(f"  - Warning: No asset column found for {stage}")

    # 3. Name Cleaning
    # Why: Raw Excel data has typos, legal suffixes ('Plc', 'S.A.'), and mixed casing.
    # Without cleaning, matching 'Albemarle' with 'Albemarle Corp' would fail.
    print("\n[Step 3] Cleaning Company and Country names...")
    
    # Line 78: Helper function to clean and shorten company names across multiple columns.
    def clean_df_companies(df, cols):
        if df is None: return
        for col in cols:
            if col in df.columns:
                # 1. Standardize names (e.g., 'SQM' -> 'Sociedad Quimica y Minera de Chile').
                clean = clean_company_name(df[col].fillna("").astype(str).tolist())
                # 2. Shorten for better matching (extracting the first word/global brand).
                short = shorten_company_name(clean)
                df[f"{col}_short_clean"] = short

    # Line 90: We clean all possible owner/operator columns to support deep supply chain linkage.
    owner_cols = ["Operator", "Primary Project Owner", "Secondary Owner", "Third Owner"]
    clean_df_companies(lithium_mines, owner_cols)
    clean_df_companies(lithium_processing, owner_cols)
    clean_df_companies(cathode_supply, owner_cols)
    
    # Line 95-100: Convert Country names (e.g. 'China PR') to ISO3 codes (e.g. 'CHN').
    # Why: ISO3 codes are the global standard for mapping and prevent 'China' vs 'Mainland China' errors.
    for df_key, df in [("lithium_mines", lithium_mines), ("lithium_processing", lithium_processing), 
                       ("cathode_supply", cathode_supply), ("batteries_manufacture", batteries_manufacture)]:
        if df is not None:
            # 1. Check existing columns for numbers/floats
            year_rename = {}
            for col in df.columns:
                c_str = str(col)
                if c_str.startswith("20") and len(c_str) >= 4:
                    year_val = c_str.split(".")[0]
                    if year_val.isdigit() and 2010 < int(year_val) < 2050:
                        year_rename[col] = year_val
                elif c_str.startswith("H") and c_str[1:].isdigit():
                    year_rename[col] = str(2017 + int(c_str[1:]))
            
            # 2. If 'Unnamed' exists, try to scan the first 10 rows for year numbers
            unnamed_cols = [c for c in df.columns if "Unnamed" in str(c)]
            if unnamed_cols:
                # Re-read just the first 10 rows with no headers to find the year row
                path = FILE_PATHS.get(df_key)
                if path and path.exists():
                    sheet = {"lithium_mines": "Li Supply", "lithium_processing": "Li Chemical Supply",
                             "cathode_supply": "Total Supply", "batteries_manufacture": "Cell Supply"}.get(df_key, 0)
                    skip = 7 if "lithium" in df_key else 0
                    header_check = pd.read_excel(path, sheet_name=sheet, header=None, nrows=15)
                    # Look for which row has the most 20xx year values
                    best_row_idx = -1
                    max_years = 0
                    for i in range(len(header_check)):
                        row_vals = header_check.iloc[i]
                        years_in_row = 0
                        for v in row_vals:
                            try:
                                v_num = int(float(v))
                                if 2015 < v_num < 2050:
                                    years_in_row += 1
                            except:
                                continue
                        # print(f"  - [DEBUG] {df_key}: Row {i} has {years_in_row} years.")
                        if years_in_row > max_years:
                            max_years = years_in_row
                            best_row_idx = i
                    
                    if best_row_idx != -1:
                        print(f"  - [DEBUG] {df_key}: Found year headers in row {best_row_idx} of raw sheet ({max_years} years identified).")
                        year_row = header_check.iloc[best_row_idx]
                        new_cols = list(df.columns)
                        for i in range(min(len(new_cols), len(year_row))):
                            val = year_row[i]
                            try:
                                v_num = int(float(val))
                                if 2015 < v_num < 2050:
                                    new_cols[i] = str(v_num)
                            except:
                                continue
                        df.columns = new_cols
                    else:
                        print(f"  - [DEBUG] {df_key}: No year headers found in first 15 rows.")

            if year_rename:
                df.rename(columns=year_rename, inplace=True)

    for df in [lithium_mines, lithium_processing, cathode_supply, batteries_manufacture]:
        if df is not None:
            if "Country" in df.columns:
                df["ISO3"] = rename_countries(df, "Country")["Country"]
            elif "Country Name" in df.columns:
                df["ISO3"] = rename_countries(df, "Country Name")["Country Name"]

    # 4. Save intermediate CSVs
    # Why: We save these as lightweight CSVs in the 'locking_sankey/data' folder.
    # This decouples the 'Cleaning' from the 'Assembling' so we can iterate on matching faster.
    print("\n[Step 4] Saving local CSVs...")
    if lithium_mines is not None: save_local_csv(lithium_mines, "lithium_mines.csv")
    if lithium_processing is not None: save_local_csv(lithium_processing, "lithium_processing.csv")
    if cathode_supply is not None: save_local_csv(cathode_supply, "cathode_manufacture.csv") 
    if batteries_manufacture is not None: save_local_csv(batteries_manufacture, "batteries_manufacture.csv")
    
    # Line 110-113: Save the partnership trackers as CSVs as well.
    if li_p is not None: save_local_csv(li_p, "lithium_partnership.csv")
    if cat_p is not None: save_local_csv(cat_p, "cathode_partnership.csv")
    if bat_p is not None: save_local_csv(bat_p, "batteries_partnership.csv")

    print(f"\nLocal preprocessing completed. Generated {len(node_to_id)} unique node IDs.")

if __name__ == "__main__":
    preprocessing_pipeline()
