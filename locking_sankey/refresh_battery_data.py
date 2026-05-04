import pandas as pd
import sys
from pathlib import Path

# Add project root to sys.path to use existing utils
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from locking_sankey.utils import FILE_PATHS, DATA_DIR

def refresh_battery_data():
    xl_path = FILE_PATHS['batteries_manufacture']
    csv_path = DATA_DIR / "batteries_manufacture.csv"
    
    print(f"--- Refreshing Battery Metadata ---")
    print(f"Source: {xl_path}")
    print(f"Target: {csv_path}")

    # 1. Load Master Excel (Cell Capacity sheet, headers at row 8)
    # We load standard columns + Application columns
    xl_df = pd.read_excel(xl_path, sheet_name='Cell Capacity', skiprows=8)
    xl_df.columns = xl_df.columns.astype(str).str.strip()
    
    # 2. Load existing CSV to preserve its structure if needed, 
    # but the XLSM is the source of truth for these volumes anyway.
    # To be safe, we'll just re-export the necessary columns from XLSM.
    
    # Required columns for graph_assembly.py:
    # Asset Name, Operator, Country, Status, Primary Cell Format, Secondary Cell Format, 
    # Primary Cathode, Primary Project Owner, Primary Ownership %, Primary Owner Country,
    # and all year columns (2016-2040)
    
    # Identifying year columns
    year_cols = [str(y) for y in range(2016, 2041)]
    base_cols = [
        "Asset Name", "Operator", "Country", "Status", 
        "Primary Cell Format", "Secondary Cell Format", "Primary Cathode",
        "Primary Project Owner", "Primary Ownership %", "Primary Owner Country",
        "Primary Application", "Secondary Application"
    ]
    
    # Filter for available columns
    available_cols = [c for c in base_cols + year_cols if c in xl_df.columns]
    missing_cols = [c for c in base_cols if c not in xl_df.columns]
    
    if missing_cols:
        print(f"WARNING: Missing columns in XLSM: {missing_cols}")
    
    final_df = xl_df[available_cols].copy()
    
    # Save back to CSV
    final_df.to_csv(csv_path, index=False)
    print(f"Successfully refreshed {csv_path} with {len(final_df)} records.")
    
    # Audit check for ESS/Portable in 2023
    if '2023' in final_df.columns and 'Primary Application' in final_df.columns:
        active_2023 = final_df[pd.to_numeric(final_df['2023'], errors='coerce') > 0]
        print(f"Audit (2023 Active Assets):")
        print(active_2023['Primary Application'].value_counts())

if __name__ == "__main__":
    refresh_battery_data()
