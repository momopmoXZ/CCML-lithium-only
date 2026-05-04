import os
import pandas as pd
from pathlib import Path

# Base directories
def get_ccml_research_root():
    """Finds the root CCML Research folder by climbing up from the current file's location."""
    curr = Path(__file__).resolve()
    for parent in curr.parents:
        if parent.name == "CCML Research":
            return parent
    # Fallback to absolute path or current dir if not found
    return Path(r"C:\Users\momop\Documents\CCML Research")

CCML_ROOT = get_ccml_research_root()
RAW_BASE = CCML_ROOT / "Files_Locally" / "raw" / "benchmark"
# The single ground truth for all generated graph data
DATA_DIR = CCML_ROOT / "critical-minerals-tidy" / "locking_sankey" / "data"
DATA_DIR.mkdir(exist_ok=True, parents=True)

# Global Settings
DEFAULT_YEAR = "2023" # Which capacity column to use (e.g., "2025", "2030")
# AGGREGATE_BY options: "type", "company", "country", "asset"
AGGREGATE_BY = "type" 
OPERATING_ONLY = False # If True, filters strictly by 'Operating' status. If False, follows production volume.
PAPER_MODE = os.environ.get("CCML_PAPER_MODE", "0") == "1" # If True, enforces original 4-step heuristic, disables extraneous matching layers and residual stock.
ENFORCE_TYPE_MATCH = os.environ.get("CCML_ENFORCE_TYPE", "0") == "1" # If True, non-Luke stages (Manual, Partners, Customs, Ownership) must also match material type.

# Style Guide - Standard Country Colors
DEFAULT_COUNTRY_COLORS = {
    "ARG": "#1f77b4", "AUS": "#aec7e8", "BOL": "#ff7f0e", "BRA": "#ffbb78", 
    "CAN": "#2ca02c", "CHL": "#98df8a", "CHN": "#d62728", "GBR": "#ff9896", 
    "UK": "#ff9896", "JPN": "#9467bd", "KOR": "#8c564b", "NAM": "#c49c94", 
    "NGA": "#e377c2", "PRT": "#f7b6d2", "RUS": "#7f7f7f", "RWA": "#c7c7c7", 
    "USA": "#bcbd22", "ZAF": "#dbdb8d", "ZWE": "#17becf"
}


# File Paths (Updated based on actual directory structure)
FILE_PATHS = {
    "lithium_mines": RAW_BASE / "lithium" / "Lithium-Supply-Demand-Price-Forecast-Q3-2025-141025.xlsx",
    "lithium_processing": RAW_BASE / "lithium" / "Lithium-Supply-Demand-Price-Forecast-Q3-2025-141025.xlsx",
    "cathode_supply": RAW_BASE / "cathode" / "Cathode-Supply-Demand-Price-Forecast-Q3-2025-1.xlsx",
    "batteries_manufacture": RAW_BASE / "lithium_ion_batteries" / "Battery-Gigafactory-Database-Q3-2025.xlsm",
    "recycling_data": RAW_BASE / "recycling" / "Battery-Recycling-Capacity-Database-October-2025.xlsx",
    
    "lithium_partnership": RAW_BASE / "lithium" / "Lithium-Partnership-Tracker-Q3-2025.xlsx",
    "cathode_partnership": RAW_BASE / "cathode" / "Cathode-Deal-CapEx-Tracker-Q3-2025-Benchmark-Mineral-Intelligence.xlsx",
    "batteries_partnership": RAW_BASE / "lithium_ion_batteries" / "Battery-Gigafactory-Partnership-Tracker-Q3-2025.xlsm",
    "recycling_partnership": RAW_BASE / "recycling" / "Recycling-Partnership-Tracker-September-2025.xlsx",

    "api_lithium": Path(__file__).parent.parent / "API_calls" / "lithiumDF.xlsx",
    "api_cathode": Path(__file__).parent.parent / "API_calls" / "cathodeDF.xlsx",
    "api_battery": Path(__file__).parent.parent / "API_calls" / "batteryDF.xlsx",

    "end_use_nodes": DATA_DIR / "end_use_nodes.csv",
    "unit_conversion": DATA_DIR / "Li_unit_conversion.xlsx",
    "manual_flow_rules": Path(__file__).parent / "manual_flow_rules.xlsx"
}

def load_local_csv(name):
    path = DATA_DIR / name
    if path.exists():
        print(f"DEBUG: Loading CSV from {path}")
        return pd.read_csv(path)
    print(f"DEBUG: CSV NOT FOUND at {path}")
    return None

def save_local_csv(df, name):
    path = DATA_DIR / name
    df.to_csv(path, index=False)
    print(f"Saved: {name}")

def pull_local_excel(key, sheet_name=0, skiprows=0):
    path = FILE_PATHS.get(key)
    if path and path.exists():
        print(f"Reading {path.name} | Sheet: {sheet_name} | Skip: {skiprows}")
        return pd.read_excel(path, sheet_name=sheet_name, skiprows=skiprows)
    if PAPER_MODE:
        raise ValueError(f"Validation Error: Required file for '{key}' not found at {path}. Please provide the file or adjust FILE_PATHS.")
    else:
        print(f"Warning: File for {key} not found at {path}")
        return None
