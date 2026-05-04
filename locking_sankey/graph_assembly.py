import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# Line 7-8: Add the project root to sys.path so we can import internal utilities.
# We insert at index 0 to ensure local 'utils' shadowed correctly.
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Line 10-12: Import standard settings (Year, Operating Status) and core graph logic (Allocation & Locking).
from locking_sankey.utils import FILE_PATHS, load_local_csv, save_local_csv, DEFAULT_YEAR, pull_local_excel, ENFORCE_TYPE_MATCH
from locking_sankey.allocation import (
    even_source_target_allocation, 
    apply_confidence_steps, 
    apply_greedy_match
)
from locking_sankey.locking import apply_manual_locks, get_global_matching_stats
from utils.antialiasing import standardize_name, build_resolver
import json
import re

def format_node_df(df, node_type, type_col, year=DEFAULT_YEAR, id_base=50000):
    """
    Standardizes raw mine/refinery data into a consistent 'Node' format.
    id_base ensures unique numeric IDs if not provided in the source.
    """
    # Line 20: Clean column names by removing extra spaces.
    df.columns = df.columns.str.strip()
    
    # NEW: Identify and rename equity-adjusted year columns (e.g., "2024.1" -> "2024_EquityAdjusted")
    new_cols = []
    for col in df.columns:
        c_str = str(col)
        # Check for year-like columns with suffixes (e.g. 2024.1, 2024 1)
        if (c_str.startswith("20") and len(c_str) >= 6 and (c_str[4] == "." or c_str[4] == " ")) or \
           (c_str.startswith("20") and c_str.endswith(".1")):
            prefix = c_str[:4]
            if prefix.isdigit():
                new_cols.append(f"{prefix}_EquityAdjusted")
            else:
                new_cols.append(col)
        else:
            new_cols.append(col)
    
    df.columns = new_cols
    
    
    # Line 23: Define standard aliases for common columns across all datasets.
    mapping = {
        "node_id": "node_id",
        "Asset Name": "name",
        "ISO3": "country",
        "Country": "country",
        "Status": "status",
        "Primary Application": "Primary Application",
        "Secondary Application": "Secondary Application"
    }
    
    # Line 31-41: Prioritize matching keys.
    # Why: We prefer the Primary Project Owner for matching because if we match by 'Operator', 
    # we might get small local subsidiaries instead of the global parent we care about.
    if "Primary Project Owner_short_clean" in df.columns:
        mapping["Primary Project Owner_short_clean"] = "company"
    elif "operator_short_clean" in df.columns:
        mapping["operator_short_clean"] = "company"
    elif "Primary Project Owner" in df.columns:
        mapping["Primary Project Owner"] = "company"
    elif "Operator" in df.columns:
        mapping["Operator"] = "company"

    # Rename available standard columns into the 'formatted' dataframe.
    formatted = pd.DataFrame(index=df.index)
    for src_col, target_col in mapping.items():
        if src_col in df.columns:
            if target_col not in formatted.columns:
                formatted[target_col] = df[src_col]
            else:
                  formatted[target_col] = formatted[target_col].fillna(df[src_col])
    
    # NEW: Ensure node_id exists and is numeric.
    # We use a high base (50,000) for generated IDs to avoid collision with mines/refineries/cathodes.
    if "node_id" not in formatted.columns:
        formatted["node_id"] = [id_base + i for i in range(len(formatted))]
        print(f"  - Generated {len(formatted)} new numeric node_id's for {node_type} nodes.")
    elif formatted["node_id"].isna().any():
        mask = formatted["node_id"].isna()
        num_nas = mask.sum()
        formatted.loc[mask, "node_id"] = [id_base + i for i in range(num_nas)]
        print(f"  - Filled {num_nas} missing node_id's for {node_type} nodes.")
    
    # Ensure it's treated as float/int for now, final cast to int at the end of the script is safe if No NaNs.
    formatted["node_id"] = pd.to_numeric(formatted["node_id"], errors='coerce').fillna(0).astype(int)

    # Apply Antialiasing to asset names and company names
    for col in  ["name", "company", "Primary Project Owner", "Secondary Owner", "Third Owner"]:
        if col in formatted.columns:
            formatted[col] = formatted[col].astype(str).apply(standardize_name)

    # Line 50-60: Map and preserve ownership data.
    # Why: This data is critical for future 'volume splitting' logic where 100kt from a mine 
    # might be split 60/40 between two parent companies.
    ownership_map = {
        "Primary Project Owner": "Primary Project Owner",
        "Primary Owner %": "Primary Ownership %",
        "Primary Ownership %": "Primary Ownership %",
        "Secondary Owner": "Secondary Owner",
        "Secondary Owner %": "Secondary Ownership %",
        "Secondary Ownership %": "Secondary Ownership %",
        "Third Owner": "Third Owner",
        "Third Owner %": "Third Owner %",
        "Third Ownership %": "Third Owner %"
    }
    
    # Line 62-70: Loop through ownership columns and convert percentages to numeric values.
    # Why: Percentages in Excel are often strings ('100%'). Numeric conversion allows math later.
    for src_col, target_col in ownership_map.items():
        if src_col in df.columns:
            if "%" in src_col:
                formatted[target_col] = pd.to_numeric(df[src_col], errors='coerce').fillna(0)
            else:
                formatted[target_col] = df[src_col]
    
    # Note: OPERATING_ONLY filter removed as per request. We now rely solely on production volume > 0.
        
    # Line 79-84: Extract volume for the requested year (PROD ONLY).
    target_year = str(year)
    ea_col = f"{target_year}_EquityAdjusted"
    
    # We strictly use the primary production column for the 'year' value used by the graph.
    if target_year in df.columns:
        formatted[year] = pd.to_numeric(df[target_year], errors='coerce').fillna(0)
        print(f"  - Node {node_type}: Selected production column '{target_year}' for year {year}")
    else:
        formatted[year] = 0.0
        print(f"  - [DEBUG] {node_type}: Production column '{target_year}' NOT found (setting volume to 0)")

    # Preserve the EquityAdjusted column if it exists, so the user can verify it's there but ignored for flow.
    if ea_col in df.columns:
        formatted[ea_col] = pd.to_numeric(df[ea_col], errors='coerce').fillna(0)
        print(f"  - Node {node_type}: Preserved '{ea_col}' for visibility (not used for flow).")
        
    # Line 101: Strict Filtering. 
    # Why: We exclude assets with zero production. 
    # We ALSO exclude subtotal rows (>1M tonnes) and rows with missing names to prevent 'Nan' nodes.
    # Added: Exclude rows with 'Total' or 'Subtotal' in the name.
    pre_filter_count = len(formatted)
    name_str = formatted["name"].astype(str).str.lower()
    is_total_row = name_str.str.contains("total") | name_str.str.contains("subtotal")
    
    # Check 1: Missing Name AND not a total/subtotal row
    name_mask = (formatted["name"].astype(str).str.strip().str.lower().replace("nan", "") != "") & (~is_total_row)
    print(f"  - [DEBUG] {node_type}: {name_mask.sum()} valid names (excluding totals)")
    
    # Check 2: Volume > 0
    vol_mask_gt0 = formatted[year] > 0
    print(f"  - [DEBUG] {node_type}: {vol_mask_gt0.sum()} rows with volume > 0")
    
    # Check 3: Not Subtotal (volume < 300k MWh/t)
    # Why: Individuals are < 100k. 300k+ indicates a 'Grand Total' or 'Regional Total' row in the Benchmark data.
    vol_mask_lt300k = formatted[year] < 300000
    print(f"  - [DEBUG] {node_type}: {vol_mask_lt300k.sum()} rows with volume < 300k")
    
    vol_mask = vol_mask_gt0 & vol_mask_lt300k
    formatted = formatted[name_mask & vol_mask].copy()
    
    if len(formatted) == 0 and pre_filter_count > 0:
        print(f"  - [DEBUG] {node_type}: 0 nodes after filter. Check raw data.")
    
    # Strip and Clean non-breaking spaces (\xa0)
    for col in formatted.columns:
        if formatted[col].dtype == object:
            formatted[col] = formatted[col].astype(str).str.replace('\xa0', ' ', regex=False).str.strip()
    
    # Line 87-88: Assign the supply chain stage (e.g. 'mining') and the product type (e.g. 'Spodumene').
    formatted["stage"] = node_type
    
    # DEBUG TYPE extraction
    if node_type == "battery":
         print(f"  - [DEBUG] Extracting type from '{type_col}'. Columns available: {df.columns.tolist()}")
         if type_col in df.columns:
             print(f"  - [DEBUG] Sample values: {df[type_col].head(5).tolist()}")
         else:
             print(f"  - [DEBUG] ERROR: {type_col} NOT in df columns!")
             
    formatted["type"] = df.get(type_col)
    
    # Line 91-94: Handle 'Feedstock' tracking for refineries.
    if "Feedstock" in df.columns:
        formatted["Feedstock"] = df["Feedstock"]
    else:
        formatted["Feedstock"] = np.nan

    # Line 97-101: Define columns to group by.
    # Why: We must include the new ownership columns in the group list, or they will be deleted 
    # when we perform the 'sum()' operation below.
    id_cols = ["node_id", "name", "company", "country", "stage", "type", "Feedstock", "Primary Application", "Secondary Application"]
    ownership_out_cols = list(set(ownership_map.values()))
    id_cols.extend([c for c in ownership_out_cols if c in formatted.columns])
    id_cols = [c for c in id_cols if c in formatted.columns]
    
    # Line 106: Aggregate data by ID columns and sum the capacity.
    # Why: If a mine has two lines for different expansions, this combines them into one node.
    # dropna=False is critical because 'Feedstock' is often NaN and pandas groupby usually drops NaNs.
    formatted = formatted.groupby(id_cols, as_index=False, dropna=False)[year].sum()

    return formatted

def link_residuals_to_stock(all_edges, remaining_source, source_nodes, year, stage_name):
    """
    Captures unallocated volume from a source stage and links it to a dedicated 'Stock' node.
    """
    # Unique Stock IDs for each stage
    # SPLIT: Carbonate (999902) and Hydroxide (999905)
    stock_ids = {
        "mining": 999901,
        "processing_carbonate": 999902,
        "processing_hydroxide": 999905,
        "cathode": 999903,
        "battery": 999904
    }
    
    # Filter remaining source volume for the nodes of this stage
    stage_ids = source_nodes["node_id"].unique()
    stage_remaining = remaining_source[remaining_source.index.isin(stage_ids)]
    
    if stage_remaining[year].sum() <= 1: # Ignore tiny residuals
        return all_edges, remaining_source, None

    new_edges_list = []
    used_stocks = {} # {id: {"name": name, "vol": 0}}

    for s_id, rem_row in stage_remaining.iterrows():
        vol = rem_row[year]
        if vol <= 0.01: continue
        
        # Get source node metadata
        src_mask = source_nodes["node_id"] == s_id
        if not src_mask.any(): continue
        src_node = source_nodes[src_mask].iloc[0]
        node_type = str(src_node.get("type", "Stock"))
        
        # Determine Stock ID and Name
        target_stock_id = stock_ids.get(stage_name, 999999)
        target_stock_name = f"{stage_name.capitalize()} S/U/L"
        
        if stage_name == "processing":
            if "Carbonate" in node_type:
                target_stock_id = stock_ids["processing_carbonate"]
                target_stock_name = "Carbonate S/U/L"
            elif "Hydroxide" in node_type:
                target_stock_id = stock_ids["processing_hydroxide"]
                target_stock_name = "Lithium Hydroxide S/U/L"
            else:
                target_stock_id = stock_ids["processing_carbonate"] # Default to Carbonate if unclear
                target_stock_name = "Carbonate S/U/L"
        elif stage_name == "mining":
            target_stock_name = "Non-battery uses & Losses"
        elif stage_name == "cathode":
            target_stock_name = "Cathode S/U/L"
        elif stage_name == "battery":
            target_stock_name = "Battery S/U/L"

        if target_stock_id not in used_stocks:
            used_stocks[target_stock_id] = {"name": target_stock_name, "vol": 0}
        
        used_stocks[target_stock_id]["vol"] += vol
        
        new_edges_list.append({
            "source": s_id, "target": target_stock_id,
            "flow_volume": vol, "tier": "Residual-Stock",
            "match_type": node_type,
            "source_ids": s_id, "target_ids": target_stock_id
        })
        remaining_source.at[s_id, year] -= vol
    
    if not new_edges_list:
        return all_edges, remaining_source, None

    all_edges = pd.concat([all_edges, pd.DataFrame(new_edges_list)], ignore_index=True)
    
    # Create the stock nodes for return (to be added to full_nodes)
    stock_nodes_list = []
    for sid, info in used_stocks.items():
        print(f"  [Residual] Linking {info['vol']:,.0f} LCE of {info['name']} surplus to Stock ({sid})...")
        stock_nodes_list.append({
            "node_id": sid, "name": info["name"],
            "company": "Inventory", "country": "Global",
            "stage": "stock" if stage_name != "mining" else "losses",
            "type": info["name"], 
            year: info["vol"]
        })
    
    return all_edges, remaining_source, pd.DataFrame(stock_nodes_list)

def link_target_residuals_to_stock(all_edges, remaining_target, target_nodes, year, stage_name):
    """
    Captures unmatched volume from a target stage and links it to a dedicated 'Stock' node.
    Use this when the stage just acted as the TARGET in the preceding allocation phase.
    """
    stock_ids = {
        "mining": 999901,
        "processing_carbonate": 999902,
        "processing_hydroxide": 999905,
        "cathode": 999903,
        "battery": 999904
    }

    stage_ids = target_nodes["node_id"].unique()
    stage_remaining = remaining_target[remaining_target.index.isin(stage_ids)]

    if stage_remaining[year].sum() <= 1:
        return all_edges, remaining_target, None

    new_edges_list = []
    used_stocks = {}

    for t_id, rem_row in stage_remaining.iterrows():
        vol = rem_row[year]
        if vol <= 0.01: continue

        tgt_mask = target_nodes["node_id"] == t_id
        if not tgt_mask.any(): continue
        tgt_node = target_nodes[tgt_mask].iloc[0]
        node_type = str(tgt_node.get("type", "Stock"))

        target_stock_id = stock_ids.get(stage_name, 999999)
        target_stock_name = f"{stage_name.capitalize()} S/U/L"

        if stage_name == "processing":
            if "Carbonate" in node_type:
                target_stock_id = stock_ids["processing_carbonate"]
                target_stock_name = "Carbonate S/U/L"
            elif "Hydroxide" in node_type:
                target_stock_id = stock_ids["processing_hydroxide"]
                target_stock_name = "Lithium Hydroxide S/U/L"
        elif stage_name == "mining":
            target_stock_name = "Non-battery uses & Losses"
        elif stage_name == "cathode":
            target_stock_name = "Cathode S/U/L"
        elif stage_name == "battery":
            target_stock_name = "Battery S/U/L"

        if target_stock_id not in used_stocks:
            used_stocks[target_stock_id] = {"name": target_stock_name, "vol": 0}
        
        used_stocks[target_stock_id]["vol"] += vol

        new_edges_list.append({
            "source": t_id,
            "target": target_stock_id,
            "flow_volume": vol,
            "tier": "Residual-Stock",
            "match_type": node_type,
            "source_ids": t_id,
            "target_ids": target_stock_id
        })
        remaining_target.at[t_id, year] -= vol

    if new_edges_list:
        all_edges = pd.concat([all_edges, pd.DataFrame(new_edges_list)], ignore_index=True)
        
        stock_nodes_list = []
        for sid, info in used_stocks.items():
            print(f"  [Residual] Linking {info['vol']:,.0f} LCE of unmatched {info['name']} demand to Stock ({sid})...")
            stock_nodes_list.append({
                "node_id": sid,
                "name": info["name"],
                "stage": "stock" if stage_name != "mining" else "losses",
                "type": info["name"],
                year: info["vol"],
                "company": "Inventory",
                "country": "Global"
            })
        return all_edges, remaining_target, pd.DataFrame(stock_nodes_list)

    return all_edges, remaining_target, None


def parse_partnership_volume(year_json, unit, target_year, announcement_year=None):
    """
    Parses complex JSON year data and converts to LCE tonnes.
    Handles relative years (Year 1, Year 2) relative to announcement year.
    Strictly filters for lithium-relevant units.
    """
    if not year_json or pd.isna(year_json) or str(year_json).strip() == "{}":
        return 0.0
    
    if not unit or pd.isna(unit):
        return 0.0

    try:
        data = year_json
        if isinstance(year_json, str):
            data = json.loads(year_json)
        
        # Check for VI explicitly before parsing
        unit_upper = str(unit).upper().strip()
        data_str_upper = str(data).upper()
        if "VI" in unit_upper or "VI" in data_str_upper:
            return "VI"
            
        # Resolve relative years if announcement_year is provided
        if announcement_year is not None:
            resolved_data = {}
            for k, v in data.items():
                k_str = str(k).lower().strip()
                if k_str.startswith("year"):
                    match = re.search(r'\d+', k_str)
                    if match:
                        offset = int(match.group())
                        abs_year = str(announcement_year + offset)
                        resolved_data[abs_year] = v
                    else:
                        resolved_data[k_str] = v
                elif "unspecified" in k_str:
                    # Fallback: treat unspecified as the announcement year
                    resolved_data[str(announcement_year)] = v
                else:
                    resolved_data[str(k)] = v
            data = resolved_data

        target_year_str = str(target_year)
        if target_year_str not in data:
            return 0.0
            
        val = data[target_year_str]
        numeric_val = 0.0
        is_percent = False
        
        # 1. Extract Numeric Value
        if isinstance(val, dict):
            # Handle {"operator": ">", "value": 1000} or similar
            numeric_val = float(val.get("value", 0))
        elif isinstance(val, (int, float)):
            numeric_val = float(val)
        elif isinstance(val, str):
            if "%" in val:
                is_percent = True
            # Handle ranges: "1000-2000" -> 2000
            if "-" in val:
                try:
                    numeric_val = float(val.split("-")[-1].replace('%', '').strip())
                except ValueError:
                    pass
            else:
                # Handle "<1000", ">1000" -> 1000
                clean_val = re.sub(r'[^\d\.]', '', val)
                if clean_val:
                    numeric_val = float(clean_val)
        
        # 2. Check for percentage in unit as well
        if "%" in unit_upper:
            is_percent = True

        if is_percent:
            # Return as negative fraction to signal percentage to caller
            return -(numeric_val / 100.0)
        
        # 3. Apply Conversion Factors to LCE
        # Strictly filter for lithium mass units
        if "LHM" in unit_upper:
            return numeric_val * 0.88
        if any(x in unit_upper for x in ["SC6", "RAW", "SPODUMENE"]):
            return numeric_val * 0.135
        if "LCE" in unit_upper or "TONNES" in unit_upper or "TPA" in unit_upper or "MT" in unit_upper:
            return numeric_val
            
        # If not a lithium mass unit (e.g., USD, unspecified, JV), skip it
        return 0.0
        
    except Exception as e:
        return 0.0

# Module-level caches for expensive operations
_CUSTOMS_DATA = None
_CUSTOMS_NAME_TO_NODE = {}

_suffixes_regex = re.compile(r'\b(inc|ltd|corp|co|gmbh|pty|plc|llc|limited|corporation)\b\.?', flags=re.IGNORECASE)
_punct_regex = re.compile(r'[^\w\s]')

def clean_val(v):
    if not v: return ""
    v = str(v).lower().strip()
    v = _suffixes_regex.sub('', v)
    v = _punct_regex.sub('', v)
    return v.strip()

def get_matches_for_partner(nodes_df, partner_raw):
    """
    Standard matching logic for partner names against a node dataframe.
    Tries Exact, Cleaned, and Alias (standardize_name) matches.
    Optimized to use pre-calculated '_clean' and '_alias' columns if present.
    """
    import utils.antialiasing as aa
    if not partner_raw or pd.isna(partner_raw): return pd.DataFrame()
    p_raw = str(partner_raw).strip()
    owner_cols = ["name", "operation", "company", "Primary Project Owner", "Secondary Owner", "Third Owner"]
    
    # Tier 1: Strict Exact
    p_target = p_raw.lower()
    for col in owner_cols:
        if col in nodes_df.columns:
            match = nodes_df[nodes_df[col].astype(str).str.strip().str.lower() == p_target]
            if not match.empty: return match

    # Tier 2: Cleaned (No legal suffixes, no punctuation)
    p_target_clean = clean_val(p_raw)
    if p_target_clean:
        for col in owner_cols:
            if col in nodes_df.columns:
                target_col = f"{col}_clean"
                if target_col in nodes_df.columns:
                    match = nodes_df[nodes_df[target_col] == p_target_clean]
                else:
                    match = nodes_df[nodes_df[col].astype(str).apply(clean_val) == p_target_clean]
                if not match.empty: return match

    # Tier 3: Alias (Antialiasing standardized name)
    p_target_alias = aa.standardize_name(p_raw).lower()
    if p_target_alias:
        for col in owner_cols:
            if col in nodes_df.columns:
                target_col = f"{col}_alias"
                if target_col in nodes_df.columns:
                    match = nodes_df[nodes_df[target_col] == p_target_alias]
                else:
                    match = nodes_df[nodes_df[col].astype(str).apply(aa.standardize_name).str.lower() == p_target_alias]
                if not match.empty: return match

    return pd.DataFrame()

def match_partnership_data(
    source_stage, target_stage, 
    source_nodes, target_nodes, 
    remaining_source, remaining_target, 
    all_edges, year,
    trackers,
    input_type_col=None, output_type_col=None
):
    """
    Consolidated helper for Partnership Ranks 1, 2, 3, and 4.
    Assigns tier labels 'Apply 1', 'Apply 2', etc. based on the 'rank' column.
    """
    def clean_type(v):
        if pd.isna(v): return ""
        v = str(v).lower().strip()
        return re.sub(r'[^\w\s]', '', v).strip()
    if trackers is None or trackers.empty:
        return all_edges, remaining_source, remaining_target

    # Group by rank to assign labels (sorted ascending so Apply 1 runs first)
    for rank in sorted(trackers["rank"].unique()):
        try:
            # Handle ranks like '1a', '2c', '4'
            rank_str = str(rank).lower().strip()
            rank_num = re.search(r'\d+', rank_str)
            if rank_num:
                rank_val = int(rank_num.group())
            else:
                continue
                
            if rank_val > 4: continue # Only Apply 1-4 here
            tier_label = f"Apply {rank_val}"
        except:
            continue
        
        df_rank = trackers[trackers["rank"] == rank]
        print(f"    - Processing {len(df_rank)} records for Rank {rank} ({tier_label})...")
        
        for _, row in df_rank.iterrows():
            p1_raw = row.get("partner_1")
            p2_raw = row.get("partner_2")
            if not p1_raw or not p2_raw: continue
            
            src_matches = get_matches_for_partner(source_nodes, p1_raw)
            tgt_matches = get_matches_for_partner(target_nodes, p2_raw)
            
            if src_matches.empty or tgt_matches.empty:
                src_matches = get_matches_for_partner(source_nodes, p2_raw)
                tgt_matches = get_matches_for_partner(target_nodes, p1_raw)
            
            if src_matches.empty or tgt_matches.empty: continue

            # ENFORCE TYPE MATCH: Filter candidates locally
            if ENFORCE_TYPE_MATCH and input_type_col and output_type_col:
                s_types = src_matches[input_type_col].apply(clean_type).unique()
                t_feedstocks = tgt_matches[output_type_col].apply(clean_type).unique()
                common_types = set(s_types).intersection(set(t_feedstocks))
                
                if not common_types: continue
                
                src_matches = src_matches[src_matches[input_type_col].apply(clean_type).isin(common_types)]
                tgt_matches = tgt_matches[tgt_matches[output_type_col].apply(clean_type).isin(common_types)]

            # Apply even allocation for match
            match_df = pd.DataFrame([{"node_id": s, "node_id_target": t} 
                                   for s in src_matches["node_id"] 
                                   for t in tgt_matches["node_id"]])
            
            all_edges, remaining_source, remaining_target = even_source_target_allocation(
                all_edges, remaining_source, remaining_target, match_df, year, tier_label,
                source_nodes=source_nodes, target_nodes=target_nodes
            )
            
    return all_edges, remaining_source, remaining_target

def apply_confidence_1(source_stage, target_stage, source_nodes, target_nodes, remaining_source, remaining_target, all_edges, year):
    """Stub: Handled by match_partnership_data in the main pipeline."""
    return all_edges, remaining_source, remaining_target

def apply_confidence_2(source_stage, target_stage, source_nodes, target_nodes, remaining_source, remaining_target, all_edges, year):
    """Stub: Handled by match_partnership_data in the main pipeline."""
    return all_edges, remaining_source, remaining_target

def apply_confidence_5(source_stage, target_stage, source_nodes, target_nodes, remaining_source, remaining_target, all_edges, year,
                       input_type_col=None, output_type_col=None):
    """
    Rank 5: Customs Trade Data (Two-Sided Matches).
    Uses identified shipper-consignee links from trade data.
    """
    def clean_type(v):
        if pd.isna(v): return ""
        v = str(v).lower().strip()
        return re.sub(r'[^\w\s]', '', v).strip()
    global _CUSTOMS_DATA, _CUSTOMS_NAME_TO_NODE
    trade_path = r"C:\Users\momop\Documents\CCML Research\Customs Data\lithium_supply_chain_edges.xlsx"
    
    if _CUSTOMS_DATA is None:
        if not os.path.exists(trade_path): return all_edges, remaining_source, remaining_target
        print(f"    - [Apply 5] Loading Customs Data (lots records)...")
        _CUSTOMS_DATA = pd.read_excel(trade_path, sheet_name='edges', dtype=str)
    
    trade_df = _CUSTOMS_DATA.copy()
    
    # Map (Vectorized)
    trade_df['s_id'] = trade_df['shipper'].astype(str).apply(clean_val).map(_CUSTOMS_NAME_TO_NODE)
    trade_df['c_id'] = trade_df['consignee'].astype(str).apply(clean_val).map(_CUSTOMS_NAME_TO_NODE)
    
    matched_trades = trade_df[trade_df['s_id'].notna() & trade_df['c_id'].notna()].copy()
    
    # 2. Iterate and Allocate
    matches = []
    # Ensure indices are integers for robust lookup
    remaining_source.index = remaining_source.index.astype(int)
    remaining_target.index = remaining_target.index.astype(int)
    
    for _, row in matched_trades.iterrows():
        try:
            s_id = int(float(row['s_id']))
            c_id = int(float(row['c_id']))
            
            if s_id in remaining_source.index and c_id in remaining_target.index:
                # ENFORCE TYPE MATCH: Check node types if enabled
                if ENFORCE_TYPE_MATCH and input_type_col and output_type_col:
                    s_type = clean_type(source_nodes[source_nodes["node_id"] == s_id].iloc[0][input_type_col])
                    c_type = clean_type(target_nodes[target_nodes["node_id"] == c_id].iloc[0][output_type_col])
                    if s_type != c_type:
                        continue

                vol_s = remaining_source.at[s_id, year]
                vol_t = remaining_target.at[c_id, year]
                
                if vol_s > 0.01 and vol_t > 0.01:
                    take = min(vol_s, vol_t)
                    remaining_source.at[s_id, year] -= take
                    remaining_target.at[c_id, year] -= take
                    
                    matches.append({
                        "source": s_id, "target": c_id,
                        "flow_volume": take, "tier": "Apply 5",
                        "type": "customs",
                        "match_type": "Two-Sided Trade",
                        "source_ids": s_id, "target_ids": c_id
                    })
        except:
            continue
                            
    if matches:
        print(f"    - [Apply 5] Applied {len(matches)} Customs Two-Sided links (Total Flow: {sum(m['flow_volume'] for m in matches):,.0f} LCE).")
        all_edges = pd.concat([all_edges, pd.DataFrame(matches)], ignore_index=True)
        
    return all_edges, remaining_source, remaining_target

def execute_matching_pipeline(
    source_nodes, target_nodes,
    remaining_source, remaining_target,
    all_edges, year,
    source_stage, target_stage,
    input_match_cols,
    output_match_cols,
    edge_type_col,
    full_nodes,
    verbose=True
):
    print(f"  - Initiating Matching Pipeline: {source_stage} -> {target_stage} ({year})")
    
    from locking_sankey.utils import PAPER_MODE
    
    # Identify material type columns
    type_in = input_match_cols[0] if input_match_cols else None
    type_out = output_match_cols[0] if output_match_cols else None

    # 0. Manual Overrides (Highest Priority)
    all_edges, remaining_source, remaining_target = apply_manual_locks(
        source_stage, target_stage, full_nodes, remaining_source, remaining_target, all_edges, year,
        input_type_col=type_in, output_type_col=type_out
    )

    if not PAPER_MODE:
        # 1. High-Confidence Partnerships (Ranks 1, 2, 3, 4)
        from locking_sankey.locking import load_all_partnership_data
        trackers = load_all_partnership_data()
        all_edges, remaining_source, remaining_target = match_partnership_data(
            source_stage, target_stage, source_nodes, target_nodes, 
            remaining_source, remaining_target, all_edges, year, trackers,
            input_type_col=type_in, output_type_col=type_out
        )
        
        # 2. Customs Trade Data (Rank 5)
        all_edges, remaining_source, remaining_target = apply_confidence_5(
            source_stage, target_stage, source_nodes, target_nodes, 
            remaining_source, remaining_target, all_edges, year,
            input_type_col=type_in, output_type_col=type_out
        )

        # 3. Ownership-based Heuristics (Was Apply 3/4)
        all_edges, remaining_source, remaining_target = apply_confidence_steps(
            source_nodes, target_nodes, remaining_source, remaining_target, all_edges, year, "Heuristic: Ownership (Strict)",
            input_type_col=type_in, output_type_col=type_out
        )
        all_edges, remaining_source, remaining_target = apply_confidence_steps(
            source_nodes, target_nodes, remaining_source, remaining_target, all_edges, year, "Heuristic: Ownership (Fuzzy)",
            input_type_col=type_in, output_type_col=type_out
        )
    else:
        if verbose:
            print("    [PAPER_MODE ACTIVE] Bypassing Partnerships, Customs, and Ownership heuristics to run Luke Matching (Structural).")

    # 4. Luke Matching (Structural Heuristics)
    # Apply company country (cols 0, 1, 2 = type, country, company)
    all_edges, remaining_source, remaining_target = apply_greedy_match(source_nodes, target_nodes, remaining_source, remaining_target, all_edges, year, 
                                                                       input_match_cols, output_match_cols, "Luke Matching: Co+Country")
    
    # Apply country (col 1 + type col 0)
    all_edges, remaining_source, remaining_target = apply_greedy_match(source_nodes, target_nodes, remaining_source, remaining_target, all_edges, year, 
                                                                       [input_match_cols[0], input_match_cols[1]], [output_match_cols[0], output_match_cols[1]], "Luke Matching: Country")

    # Apply company (col 2 + type col 0)
    all_edges, remaining_source, remaining_target = apply_greedy_match(source_nodes, target_nodes, remaining_source, remaining_target, all_edges, year, 
                                                                       [input_match_cols[0], input_match_cols[2]], [output_match_cols[0], output_match_cols[2]], "Luke Matching: Company")
    
    # Apply type (col 0)
    all_edges, remaining_source, remaining_target = apply_greedy_match(source_nodes, target_nodes, remaining_source, remaining_target, all_edges, year, 
                                                                       [input_match_cols[0]], [output_match_cols[0]], "Luke Matching: Type")

    return all_edges, remaining_source, remaining_target

def graph_assembly(year=DEFAULT_YEAR, verbose=True):
    """
    This file acts as the 'Graph Builder'. It connects the dots between stages (Mine -> Refinery -> Cathode).
    It uses heuristic rules (e.g., 'If Company A owns both, they likely trade') and manual locks.
    """
    if verbose:
        print(f"--- Starting Graph Assembly (Heuristic Matching) | Year: {year} ---")
    
    # 1. Load and Format Nodes
    # Why: We process each stage separately to apply stage-specific rules (like extracting 'Ore Type').
    node_configs = [
        ("lithium_mines.csv", "mining", "Ore Type", 50000),
        ("lithium_processing.csv", "processing", "Product 1", 60000),
        ("cathode_manufacture.csv", "cathode", "Category", 70000),
        ("batteries_manufacture.csv", "battery", "Primary Cell Format", 80000),
    ]
    
    nodes_list = []
    # Line 123-129: Cleanly load each intermediate CSV and run the standardization logic.
    for filename, stage, type_col, id_base in node_configs:
        df = load_local_csv(filename)
        if df is None:
            continue
            
        # Standardize columns immediately
        df.columns = df.columns.str.strip()
            
        print(f"Loaded {filename}: {len(df)} rows")
        if "batteries" in filename:
            # Rename "Primary Cathode" to "Feedstock" BEFORE formatting
            if "Primary Cathode" in df.columns:
                df = df.rename(columns={"Primary Cathode": "Feedstock"})
                print(f"  - Renamed 'Primary Cathode' to 'Feedstock' for Battery nodes.")

            print(f"DEBUG: Columns in {filename}: {[c for c in df.columns]}")
            print(f"DEBUG: Looking for '{type_col}'")

        actual_t_col = next((c for c in df.columns if c.lower() == type_col.lower()), type_col)
        f_df = format_node_df(df, stage, actual_t_col, year=year, id_base=id_base)
        if verbose:
            print(f"  - Loaded {stage}: {len(f_df)} nodes")
        nodes_list.append(f_df)
            
    full_nodes = pd.concat(nodes_list, ignore_index=True)
    full_nodes = full_nodes.drop_duplicates(subset=["node_id"])
    if verbose:
        print(f"Total full_nodes: {len(full_nodes)}")
    
    # Pre-calculate normalized columns for high-speed matching (O(1) lookups instead of O(N*M))
    import utils.antialiasing as aa
    suffixes_regex = re.compile(r'\b(inc|ltd|corp|co|gmbh|pty|plc|llc|limited|corporation)\b\.?', flags=re.IGNORECASE)
    punct_regex = re.compile(r'[^\w\s]')
    def clean_val(v):
        if not v: return ""
        v = str(v).lower().strip()
        v = suffixes_regex.sub('', v)
        v = punct_regex.sub('', v)
        return v.strip()
        
    print(f"  - Pre-calculating normalization columns for {len(full_nodes)} nodes...")
    owner_cols = ["name", "operation", "company", "Primary Project Owner", "Secondary Owner", "Third Owner"]
    for col in owner_cols:
        if col in full_nodes.columns:
            full_nodes[f"{col}_clean"] = full_nodes[col].astype(str).apply(clean_val)
            full_nodes[f"{col}_alias"] = full_nodes[col].astype(str).apply(aa.standardize_name).str.lower()
    
    # Initialize Global Name-to-Node map for Customs Data (Apply 5)
    global _CUSTOMS_NAME_TO_NODE
    if not _CUSTOMS_NAME_TO_NODE:
        print(f"  - Building global name-to-node lookup for customs matching ({len(full_nodes)} nodes)...")
        _CUSTOMS_NAME_TO_NODE = {}
        owner_cols = ["name", "operation", "company", "Primary Project Owner", "Secondary Owner", "Third Owner"]
        for col in owner_cols:
            if col in full_nodes.columns:
                # Alias pass
                if f"{col}_alias" in full_nodes.columns:
                    for n, nid in full_nodes[[f"{col}_alias", 'node_id']].dropna(subset=['node_id']).values:
                        if n and pd.notna(nid): _CUSTOMS_NAME_TO_NODE[n] = int(float(nid))
                # Clean pass
                if f"{col}_clean" in full_nodes.columns:
                    for n, nid in full_nodes[[f"{col}_clean", 'node_id']].dropna(subset=['node_id']).values:
                        if n and pd.notna(nid): _CUSTOMS_NAME_TO_NODE[n] = int(float(nid))
                # Exact pass
                for n, nid in full_nodes[[col, 'node_id']].dropna(subset=['node_id']).values:
                    if n and pd.notna(nid): _CUSTOMS_NAME_TO_NODE[str(n).lower().strip()] = int(float(nid))

    # Initialize Fuzzy Resolver with all canonical node names
    print("\n[Antialiasing] Building Fuzzy Resolver from node pool...")
    pool = full_nodes['name'].dropna().unique().tolist()
    build_resolver(pool)
    
    # Line 145: Report Global Manual Rule Coverage
    get_global_matching_stats(full_nodes)

    # Line 147: Save the unified node file (this becomes the master list for the Sankey).
    # Stage-aware standardization
    def standardize_material(m, field="type"):
        m = str(m).strip().lower()
        if field == "Feedstock":
            if "brine" in m or "dle" in m: return "Brine"
            if "spodumene" in m or "petalite" in m: return "Spodumene"
            if "mica" in m or "lepidolite" in m: return "Mica"
            if "pegmatite" in m: return "Pegmatite"
            if "carbonate" in m: return "Lithium Carbonate"
            if "sulfate" in m: return "Lithium Sulfate"
            return m.title()
        else:
            # For 'type' (Product)
            if "carbonate" in m: return "Lithium Carbonate"
            if "hydroxide" in m: return "Lithium Hydroxide"
            if "sulfate" in m: return "Lithium Sulfate"
            if "chloride" in m: return "Lithium Chloride"
            if "brine" in m: return "Brine"
            if "spodumene" in m: return "Spodumene"
            if "mica" in m: return "Mica"
            if "pegmatite" in m: return "Pegmatite"
            return m.title()

    full_nodes["type"] = full_nodes["type"].apply(lambda x: standardize_material(x, "type"))
    if "Feedstock" in full_nodes.columns:
        full_nodes["Feedstock"] = full_nodes["Feedstock"].apply(lambda x: standardize_material(x, "Feedstock"))

    # save_local_csv(full_nodes, "benchmark_nodes.csv") # Moved to end after residual logic
    
    # 2. MATCHING SEQUENCE
    # Why: We create clones of nodes to track 'remaining capacity'. 
    # As we link a mine to a refinery, the remaining capacity decreases until the mine is fully 'allocated'.
    remaining_source = full_nodes.copy().set_index("node_id")
    remaining_target = full_nodes.copy().set_index("node_id")
    
    all_edges = pd.DataFrame()

    from locking_sankey.utils import PAPER_MODE
    
    # --- PHASE 1: MINES TO PROCESSING ---
    # Why: In this phase, we connect lithium producers to chemical converters.
    if verbose:
        print(f"\n[Phase 1] Matching Mines to Processing ({year})...")
    mines = full_nodes[full_nodes["stage"] == "mining"].copy()
    processing = full_nodes[full_nodes["stage"] == "processing"].copy()
    
    # NEW: Filter primary refineries (those taking ore from mines).
    # Exclude chemical converters that take Carbonate/Hydroxide as feedstock.
    primary_refineries = processing[~processing["Feedstock"].isin(["Lithium Carbonate", "Lithium Hydroxide"])].copy()
    
    # Line 167-170: Use Centralized Pipeline
    all_edges, remaining_source, remaining_target = execute_matching_pipeline(
        mines, primary_refineries, # Phase 1: Mine -> Processing
        remaining_source, remaining_target,
        all_edges, year,
        "mining", "processing",
        ["type", "country", "company"],
        ["Feedstock", "country", "company"],
        "type",
        full_nodes, # Critical for manual locks
        verbose
    )
    if verbose:
         print(f"  - Phase 1 Edges (Post-Match): {len(all_edges)} rows. Tiers:\n{all_edges['tier'].value_counts() if not all_edges.empty else 'Empty'}")

    # NEW: Capture Mining Residue
    all_edges, remaining_source, mine_stock = link_residuals_to_stock(all_edges, remaining_source, mines, year, "mining")
    if mine_stock is not None:
        full_nodes = pd.concat([full_nodes, mine_stock], ignore_index=True)

    # --- PHASE 2: PROCESSING (CARBONATE) TO PROCESSING (HYDROXIDE) ---
    # Why: Some Lithium Carbonate is converted into Lithium Hydroxide. This tracks that internal flow.
    if verbose:
        print(f"\n[Phase 2] Matching Carbonate to Hydroxide Converters ({year})...")
    # Note: These are refineries that take Carbonate as FEEDSTOCK to produce Hydroxide as PRODUCT.
    carbonate_refineries = full_nodes[(full_nodes["stage"] == "processing") & (full_nodes["type"] == "Lithium Carbonate")].copy()
    hydroxide_refineries = full_nodes[(full_nodes["stage"] == "processing") & (full_nodes["type"] == "Lithium Hydroxide")].copy()
    
    # We only want hydroxides that actually take in carbonate
    # Their feedstock was standardized to "Lithium Carbonate" above
    hydroxides_taking_carbonate = hydroxide_refineries[hydroxide_refineries["Feedstock"] == "Lithium Carbonate"].copy()
    
    if not hydroxides_taking_carbonate.empty:
        all_edges, remaining_source, remaining_target = execute_matching_pipeline(
            carbonate_refineries, hydroxides_taking_carbonate, # Transition: Carbonate -> Hydroxide
            remaining_source, remaining_target,
            all_edges, year,
            "processing", "processing",
            ["type", "country", "company"], # Carbonate 'type' (what they make)
            ["Feedstock", "country", "company"], # Hydroxide 'Feedstock' (what they take)
            "type",
            full_nodes,
            verbose
        )
        if verbose:
             print(f"  - Phase 2 Edges (Post-Match): {len(all_edges)} rows. Tiers:\n{all_edges['tier'].value_counts() if not all_edges.empty else 'Empty'}")
        
        # REMOVED redundant stock call here. Processing residuals are handled after Phase 3.
    else:
        print("  - No Hydroxide refineries found that take Lithium Carbonate as feedstock.")

    # --- PHASE 3: PROCESSING TO CATHODE ---
    # Why: Connect chemical plants to cathode producers.
    # We must ensure LCE mass balance and chemistry type matching.
    if verbose:
        print(f"\n[Phase 3] Matching Processing to Cathode ({year})...")
    
    # 1. Define LCE Conversion Factors (Updated to verified 2023 Mass-Based Baseline)
    # Cathode factors: t LCE / t Cathode (Mass Fraction)
    # Battery factors: t Cathode / MWh (Mass Intensity)
    CATHODE_FEEDSTOCK_DATA = {
        "LFP": {"lce_per_t": 0.246, "t_per_mwh": 2.700, "carbonate_pct": 1.0},
        "LCO": {"lce_per_t": 0.397, "t_per_mwh": 2.169, "carbonate_pct": 1.0},
        "LMFP": {"lce_per_t": 0.246, "t_per_mwh": 2.700, "carbonate_pct": 1.0},
        "NCM low nickel": {"lce_per_t": 0.402, "t_per_mwh": 2.238, "carbonate_pct": 1.0},
        "NCM mid nickel": {"lce_per_t": 0.423, "t_per_mwh": 2.070, "carbonate_pct": 0.92}, # 0.391 Arb / 0.032 Hyd approx
        "NCM high nickel": {"lce_per_t": 0.258, "t_per_mwh": 1.688, "carbonate_pct": 0.0},
        "NCA": {"lce_per_t": 0.262, "t_per_mwh": 1.717, "carbonate_pct": 0.0},
        "4V Ni or Mn based": {"lce_per_t": 0.430, "t_per_mwh": 2.873, "carbonate_pct": 0.94},
        "5V Ni or Mn based": {"lce_per_t": 0.430, "t_per_mwh": 2.332, "carbonate_pct": 1.0}
    }
    
    # 2. Prepare Cathode Matching Data
    processing_nodes = full_nodes[full_nodes["stage"] == "processing"].copy()
    raw_cathode_nodes = full_nodes[full_nodes["stage"] == "cathode"].copy()
    
    cathode_matching_nodes = []
    node_updates = {} # To store LCE volumes for bulk full_nodes update
    
    for idx, row in raw_cathode_nodes.iterrows():
        cat = str(row["type"]).strip()
        data = None
        for k, v in CATHODE_FEEDSTOCK_DATA.items():
            if k.lower() in cat.lower() or cat.lower() in k.lower():
                data = v
                break
        
        if not data:
            if any(x in cat.lower() for x in ["other", "na ion", "sodium ion", "under review"]):
                continue
            continue
            
        # Convert Cathode Tonnes to LCE (Hardcoded: Input is Tonnes)
        total_lce_vol = row[year] * data["lce_per_t"]
        carb_ratio = data["carbonate_pct"]
        
        # Split demand into Carbonate and Hydroxide entries
        if carb_ratio > 0:
            carb_node = row.copy()
            carb_node[year] = total_lce_vol * carb_ratio
            carb_node["Feedstock"] = "Lithium Carbonate"
            cathode_matching_nodes.append(carb_node)
            
        if carb_ratio < 1:
            hydrox_node = row.copy()
            hydrox_node[year] = total_lce_vol * (1 - carb_ratio)
            hydrox_node["Feedstock"] = "Lithium Hydroxide"
            cathode_matching_nodes.append(hydrox_node)
            
        # Update the master remaining_target table for this physical node
        # This will be updated by create_edge_combinations, but we need the correct total start volume
        remaining_target.at[row["node_id"], year] = total_lce_vol
        
        # PERSIST TO FULL_NODES: Update node_updates dict for bulk update later
        node_updates[row["node_id"]] = total_lce_vol

    # Bulk update full_nodes to reflect LCE volumes
    if node_updates:
        full_nodes.loc[full_nodes["node_id"].isin(node_updates), year] = full_nodes["node_id"].map(node_updates)

    # Create the dataframe for matching
    cathode_nodes_lce = pd.DataFrame(cathode_matching_nodes)

    # 3. Match using Pipeline
    all_edges, remaining_source, remaining_target = execute_matching_pipeline(
        processing_nodes, cathode_nodes_lce, # Phase 3: Processing -> Cathode
        remaining_source, remaining_target,
        all_edges, year,
        "processing", "cathode",
        ["type", "country", "company"],
        ["Feedstock", "country", "company"],
        "type",
        full_nodes,
        verbose
    )
    if verbose:
         print(f"  - Phase 3 Edges (Post-Match): {len(all_edges)} rows. Tiers:\n{all_edges['tier'].value_counts() if not all_edges.empty else 'Empty'}")
    
    # NEW: Capture Processing Residue (to Processing Stock)
    all_edges, remaining_source, proc_stock = link_residuals_to_stock(all_edges, remaining_source, processing_nodes, year, "processing")
    if proc_stock is not None:
        full_nodes = pd.concat([full_nodes, proc_stock], ignore_index=True)

    # --- PHASE 4: CATHODE TO BATTERY ---
    # Why: Connect cathode producers to battery manufacturers.
    if verbose:
        print(f"\n[Phase 4] Matching Cathode to Battery ({year})...")
        
    # Standardize Battery Nodes to LCE (same as we did for Cathode)
    raw_battery_nodes = full_nodes[full_nodes["stage"] == "battery"].copy()
    battery_matching_nodes = []
    bat_node_updates = {}
    
    for idx, row in raw_battery_nodes.iterrows():
        # Chemistry is now hidden in the 'Feedstock' column (renamed from Primary Cathode)
        # The 'type' column now holds the Cell Format (e.g. Cylindrical)
        bat_chem = str(row["Feedstock"]).strip()
        
        # Match to Conversion Data
        data = None
        for k, v in CATHODE_FEEDSTOCK_DATA.items():
            if k.lower() in bat_chem.lower() or bat_chem.lower() in k.lower():
                data = v
                break
        
        if not data:
            if any(x in bat_chem.lower() for x in ["other", "na ion", "sodium ion", "under review"]):
                continue
            continue
            
        # Convert Battery MWh to LCE Tonnes (Hardcoded: Input is MWh)
        # Intensity Calculation: MWh * (Tonnes Cathode / MWh) * (Tonnes LCE / Tonne Cathode)
        lce_vol = row[year] * data["t_per_mwh"] * data["lce_per_t"]
        
        node_adj = row.copy()
        node_adj[year] = lce_vol
        # Feedstock is already set to the chemistry type
        
        battery_matching_nodes.append(node_adj)
        
    battery_nodes = pd.DataFrame(battery_matching_nodes)
    
    if not battery_nodes.empty:
        for idx, row in battery_nodes.iterrows():
             if row["node_id"] in remaining_target.index:
                 remaining_target.at[row["node_id"], year] = row[year]
                 # Collect updates for bulk operation
                 bat_node_updates[row["node_id"]] = row[year]
    
    # Bulk update full_nodes for battery conversion
    if bat_node_updates:
        full_nodes.loc[full_nodes["node_id"].isin(bat_node_updates), year] = full_nodes["node_id"].map(bat_node_updates)

    # Use already-converted Cathode Nodes from full_nodes
    # They were converted to LCE at the end of Phase 3 loop.
    cathode_nodes_lce = full_nodes[full_nodes["stage"] == "cathode"].copy()
    
    # Update remaining_source for Phase 4 (Cathode) to reflect LCE values
    if not cathode_nodes_lce.empty:
        for idx, row in cathode_nodes_lce.iterrows():
             if row["node_id"] in remaining_source.index:
                 remaining_source.at[row["node_id"], year] = row[year]

    # 0. Manual Locks (Cathode -> Battery) is now handled inside pipeline
    if not battery_nodes.empty and not cathode_nodes_lce.empty:
        all_edges, remaining_source, remaining_target = execute_matching_pipeline(
            cathode_nodes_lce, battery_nodes, # LCE -> LCE
            remaining_source, remaining_target,
            all_edges, year,
            "cathode", "battery",
            ["type", "country", "company"], # Match Cathode Type (LFP) to Battery Feedstock (LFP)
            ["Feedstock", "country", "company"], 
            "type",
            full_nodes,
            verbose
        )
        if verbose:
             print(f"  - [DEBUG] Phase 4 Edges (Post-Match): {len(all_edges)} rows. Tiers:\n{all_edges['tier'].value_counts() if not all_edges.empty else 'Empty'}")
    # NEW: Capture unmatched Cathode Residue (to Cathode S/U/L)
    if not cathode_nodes_lce.empty:
        all_edges, remaining_source, cath_stock = link_residuals_to_stock(
            all_edges, remaining_source, cathode_nodes_lce, year, "cathode"
        )
        if cath_stock is not None:
            full_nodes = pd.concat([full_nodes, cath_stock], ignore_index=True)

    # NEW: Capture unmatched Battery Residue (to Battery Stock)
    # Batteries are the TARGET in Phase 4, so the correct residual ledger here is remaining_target.
    if not battery_nodes.empty:
        all_edges, remaining_target, batt_stock = link_target_residuals_to_stock(
            all_edges, remaining_target, battery_nodes, year, "battery"
        )
        if batt_stock is not None:
            full_nodes = pd.concat([full_nodes, batt_stock], ignore_index=True)

    # --- PHASE 5: BATTERY TO END USE ---
    # Why: Classified matched battery flows into EV, ESS, or Portable.
    if verbose:
        print(f"\n[Phase 5] Distributing Battery output to End Use ({year})...")
    
    end_use_map = [
        {"node_id": 999910, "name": "EV", "stage": "end_use", "type": "EV", year: 0},
        {"node_id": 999911, "name": "ESS", "stage": "end_use", "type": "ESS", year: 0},
        {"node_id": 999912, "name": "Portable", "stage": "end_use", "type": "Portable", year: 0},
        {"node_id": 999913, "name": "Unclassified End-Use", "stage": "end_use", "type": "Unclassified End-Use", year: 0}
    ]
    end_use_nodes = pd.DataFrame(end_use_map).set_index("node_id")

    eu_matches = []
    # Connect matched battery volume only
    for idx, row in battery_nodes.iterrows():
        b_id = row["node_id"]
        incoming_vol = all_edges[all_edges["target"] == b_id]["flow_volume"].sum()
        if incoming_vol <= 0:
            continue
            
        apps = []
        for col in ["Primary Application", "Secondary Application"]:
            if col in row.index:
                val = str(row[col]).lower()
                if "ev" in val: apps.append(999910)
                if "ess" in val: apps.append(999911)
                if "portable" in val or "portables" in val: apps.append(999912)
        
        apps = list(set(apps))
        if not apps:
            # CRITICAL: No assumption of EV. If no classification is found, send to Unclassified hub.
            apps = [999913]
            
        vol_per_app = incoming_vol / len(apps)
        for app_id in apps:
            eu_matches.append({
                "source": b_id, "target": app_id,
                "flow_volume": vol_per_app, "tier": "Stage 5 Distribution",
                "type": "End Use",
                "match_type": "Application Mapping"
            })
            end_use_nodes.at[app_id, year] += vol_per_app
            
    if eu_matches:
        all_edges = pd.concat([all_edges, pd.DataFrame(eu_matches)], ignore_index=True)
        # Add hubs to full_nodes
        full_nodes = pd.concat([full_nodes, end_use_nodes.reset_index()], ignore_index=True)
        if verbose:
            print(f"  - Phase 5: Distributed {incoming_vol:,.0f} LCE to {len(eu_matches)} end-use endpoints.")

    # 5. Final Edge Post-processing
        # Final Robust Aggregation
        print(f"DEBUG: FINAL all_edges before aggregation: {len(all_edges)}. Tiers:\n{all_edges['tier'].value_counts()}")
        group_cols = [c for c in all_edges.columns if c not in ["flow_volume", "properties", "parameters", "source_ids", "target_ids"]]
        all_edges = all_edges.groupby(group_cols, as_index=False, dropna=False).agg({
            "flow_volume": "sum",
            "source_ids": "first", "target_ids": "first"
        })
        
        all_edges["edge_id"] = range(len(all_edges))
        all_edges["source"] = all_edges["source"].astype(int)
        all_edges["target"] = all_edges["target"].astype(int)
        
        save_local_csv(all_edges, "benchmark_edges.csv")
        save_local_csv(full_nodes, "benchmark_nodes.csv")
        
        print("\n--- Summary Reports ---")
        mine_nodes = full_nodes[full_nodes["stage"] == "mining"]
        proc_nodes = full_nodes[full_nodes["stage"] == "processing"]
        # Use our LCE-adjusted cathode nodes for the report
        cath_nodes_lce = cathode_nodes_lce if 'cathode_nodes_lce' in locals() else pd.DataFrame()
        batt_nodes = full_nodes[full_nodes["stage"] == "battery"]
        
        def get_stage_stats(source_ids, target_ids):
            edges = all_edges[all_edges["source"].isin(source_ids) & all_edges["target"].isin(target_ids)]
            vol = edges["flow_volume"].sum()
            return vol, len(edges)

        m_to_p_vol, m_to_p_count = get_stage_stats(mine_nodes["node_id"], proc_nodes["node_id"])
        p_to_p_vol, p_to_p_count = get_stage_stats(proc_nodes["node_id"], proc_nodes["node_id"])
        p_to_c_vol, p_to_c_count = get_stage_stats(proc_nodes["node_id"], cath_nodes_lce["node_id"] if not cath_nodes_lce.empty else [])
        c_to_b_vol, c_to_b_count = get_stage_stats(cathode_nodes_lce["node_id"] if not cathode_nodes_lce.empty else [], batt_nodes["node_id"])
        b_to_e_vol, b_to_e_count = get_stage_stats(batt_nodes["node_id"], [999910, 999911, 999912])

        total_mining_supply = mine_nodes[year].sum()
        total_proc_output = proc_nodes[year].sum()
        total_cath_demand_lce = cath_nodes_lce[year].sum() if not cath_nodes_lce.empty else 0
        total_batt_demand_lce = battery_nodes[year].sum() if not battery_nodes.empty else 0 # Use LCE converted battery nodes

        if verbose:
            print(f"\n--- Coverage Results ({year}) | ALL FIGURES IN LCE ---")
            print(f"Stage 1 (Mining -> Processing):   {m_to_p_vol:,.0f} LCE ({m_to_p_vol/total_mining_supply*100:.1f}% of supply)")
            print(f"Stage 2 (Refinery Converters):    {p_to_p_vol:,.0f} LCE")
            print(f"Stage 3 (Refinery -> Cathode):    {p_to_c_vol:,.0f} LCE ({p_to_c_vol/total_cath_demand_lce*100:.1f}% of demand)" if total_cath_demand_lce > 0 else "Stage 3 (Refinery -> Cathode): 0 LCE")
            print(f"Stage 4 (Cathode -> Battery):     {c_to_b_vol:,.0f} LCE ({c_to_b_vol/total_batt_demand_lce*100:.1f}% of demand)" if total_batt_demand_lce > 0 else "Stage 4 (Cathode -> Battery): 0")
            print(f"Stage 5 (Battery -> End Use):     {b_to_e_vol:,.0f} LCE")
            
            # Overall System Mass Balance
            print(f"\nMass Balance Summary (LCE):")
            print(f"  Total Mining Supply:     {total_mining_supply:,.0f} LCE")
            print(f"  Total Refinery Output:   {total_proc_output:,.0f} LCE")
            print(f"  Total Cathode Demand:    {total_cath_demand_lce:,.0f} LCE (Converted)")
            print(f"  Total Battery Demand:    {total_batt_demand_lce:,.0f} LCE (Converted)")
            
            # Gaps
            p_to_stock_vol, _ = get_stage_stats(proc_nodes["node_id"], [999999])
            
            print(f"\nUnlinked Volumes & Stock (Gaps):")
            print(f"  Flow to Cathode Stock:   {p_to_stock_vol:,.0f} LCE (Supply surplus)")
            print(f"  Unallocated Refinery:    {total_proc_output - p_to_c_vol - p_to_p_vol - p_to_stock_vol:,.0f} LCE")
            print(f"  Unknown Cathode Source:  {total_cath_demand_lce - p_to_c_vol:,.0f} LCE")
            print(f"  System Matching Efficiency: {(m_to_p_vol)/total_mining_supply*100:.1f}% of mining supply successfully linked.")

    # Save Fuzzy Review Queue & Cache
    from utils.antialiasing import _resolver
    if _resolver:
        _resolver.save_review_queue()

    return full_nodes, all_edges

if __name__ == "__main__":
    year = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_YEAR
    graph_assembly(year=year)
