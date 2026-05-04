
import pandas as pd
import sys
import os
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from locking_sankey.utils import save_local_csv, FILE_PATHS

def standardize_name(name):
    if pd.isna(name):
        return name
    name = str(name).strip()
    return name


def find_header_row(df, keywords=["Asset", "Company", "Project", "Operator"]):
    """Iterate through rows to find the one containing the most keywords."""
    max_matches = 0
    best_idx = 0
    for idx, row in df.head(20).iterrows():
        # count matches
        matches = sum(1 for cell in row.astype(str) if any(k.lower() in cell.lower() for k in keywords))
        if matches > max_matches:
            max_matches = matches
            best_idx = idx
    return best_idx

def preprocess_batteries():
    print("--- Preprocessing Battery Gigafactory Data (Cell Supply Sheet) ---")
    
    # Raw File Path
    raw_path = r"C:\Users\momop\Documents\CCML Research\Files_Locally\raw\benchmark\lithium_ion_batteries\Battery-Gigafactory-Database-Q3-2025.xlsm"
    sheet_name = "Cell Supply"
    
    print(f"Reading {raw_path} | Sheet: {sheet_name}...")
    
    # We found the header at row 9 (index 8)
    header_idx = 8
    df = pd.read_excel(raw_path, sheet_name=sheet_name, header=header_idx)
    
    # Standardize column naming by stripping whitespace
    df.columns = df.columns.astype(str).str.strip()
    
    # Map raw headers to our internal standard
    # User requested: Asset Name, Operator, Primary Cell Format, Primary Cathode
    col_map = {
        "Asset Name": "Asset Name",
        "Operator": "Operator",
        "Country": "Country",
        "Status": "Status",
        "Primary Cell Format": "Primary Cell Format",
        "Secondary Cell Format": "Secondary Cell Format",
        "Primary Cathode": "Primary Cathode",
        "Primary Project Owner": "Primary Project Owner",
        "Primary Ownership %": "Primary Ownership %",
        "Primary Owner Country": "Primary Owner Country"
    }
    
    final_cols = {}
    for k, v in col_map.items():
        if k in df.columns:
            final_cols[k] = v
        else:
            print(f"Warning: Expected column '{k}' not found.")
            
    # Add Years (They are floats like 2023.0 in the raw load sometimes)
    # Looking at the CSV dump, they are 2016.0, 2017.0, etc.
    for col in df.columns:
        col_str = str(col).strip()
        if col_str.startswith("20") or col_str.startswith("21"):
             try:
                 # Check if it's a valid year
                 val = float(col_str)
                 if 2010 <= val <= 2100:
                     final_cols[col] = col_str.replace(".0", "") # Standardize to "2023"
             except:
                 pass

    # Select and Rename
    df_clean = df[list(final_cols.keys())].rename(columns=final_cols)
    
    # Data Cleaning
    df_clean = df_clean.dropna(subset=["Asset Name"])
    
    # Ensure Categorical columns are strings
    cat_cols = ["Primary Cell Format", "Primary Cathode", "Operator", "Country"]
    for c in cat_cols:
        if c in df_clean.columns:
            df_clean[c] = df_clean[c].fillna("Unknown").astype(str).str.strip()

    print(f"Extracted {len(df_clean)} rows.")
    print(f"Sample Columns: {df_clean.columns.tolist()[:10]}...")
    
    # Save
    save_local_csv(df_clean, "batteries_manufacture.csv")
    print("Saved batteries_manufacture.csv")
    print("Saved batteries_manufacture.csv")

if __name__ == "__main__":
    preprocess_batteries()
