import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from locking_sankey.utils import FILE_PATHS, pull_local_excel, ENFORCE_TYPE_MATCH
from utils.antialiasing import standardize_name
import re
from rapidfuzz import process, fuzz

def load_manual_flow_rules():
    """Reads the manual flow locking spreadsheet."""
    path = FILE_PATHS.get("manual_flow_rules")
    if not path or not path.exists():
        print(f"Warning: Manual flow rules file NOT FOUND at {path}")
        return pd.DataFrame()
    
    if path.suffix == ".csv":
        try:
            df = pd.read_csv(path, encoding='utf-8')
        except UnicodeDecodeError:
            print(f"  - [Note] Retrying {path.name} with latin1 encoding...")
            df = pd.read_csv(path, encoding='latin1')
    else:
        df = pd.read_excel(path)
        
    # Standardize string cleaning across the whole rule set
    # Why: Non-breaking spaces (\xa0) in Excel can prevent exact string matching.
    def clean_val(x):
        if pd.isna(x): return x
        return str(x).replace('\xa0', ' ').strip()

    for col in df.columns:
        df[col] = df[col].apply(clean_val)
        
    # print(f"Successfully loaded {len(df)} manual flow rules.")
    return df

def find_nodes_by_identifier(identifier, nodes_df, stage, is_owner=False):
    """
    Finds node_ids by either asset name or company/owner name.
    Supports fuzzy matching fallback if exact match fails.
    """
    if pd.isna(identifier) or identifier == "" or str(identifier).lower() == "nan":
        return []
    
    val = standardize_name(identifier).lower()
    
    if is_owner:
        # Search across all ownership-related columns
        owner_cols = ["company", "Primary Project Owner", "Secondary Owner", "Third Owner"]
        masks = []
        for col in owner_cols:
            if col in nodes_df.columns:
                masks.append(nodes_df[col].astype(str).apply(standardize_name).str.lower() == val)
        
        if not masks:
            return []
        
        final_mask = masks[0]
        for m in masks[1:]:
            final_mask |= m
        
        if stage:
            final_mask &= (nodes_df["stage"] == stage)
            
        matches = nodes_df[final_mask]
        
        # [FUZZY FALLBACK - Owners]
        if matches.empty:
            # Gather all unique owners for this stage
            if stage:
                stage_mask = (nodes_df["stage"] == stage)
                active_nodes = nodes_df[stage_mask]
            else:
                active_nodes = nodes_df
            
            all_owners = set()
            for col in owner_cols:
                if col in active_nodes.columns:
                    all_owners.update(active_nodes[col].dropna().astype(str).apply(standardize_name).str.lower().unique())
            
            if all_owners:
                fuzzy_matches = process.extract(val, list(all_owners), scorer=fuzz.WRatio, score_cutoff=80)
                if fuzzy_matches:
                    best_score = fuzzy_matches[0][1]
                    good_names = [m[0] for m in fuzzy_matches if m[1] == best_score]
                    
                    f_masks = []
                    for col in owner_cols:
                        if col in active_nodes.columns:
                            f_masks.append(active_nodes[col].astype(str).apply(standardize_name).str.lower().isin(good_names))
                    
                    if f_masks:
                        f_mask = f_masks[0]
                        for m in f_masks[1:]: f_mask |= m
                        matches = active_nodes[f_mask]
                        if not matches.empty:
                            print(f"      - [Fuzzy Owner Match] '{identifier}' matches {matches['name'].tolist()}")

    else:
        # Search by asset name (already standardized in graph_assembly)
        mask = nodes_df["name"].str.lower() == val
        if stage:
            mask &= (nodes_df["stage"] == stage)
        matches = nodes_df[mask]

        # [FUZZY FALLBACK - Assets]
        if matches.empty:
            if stage:
                stage_mask = (nodes_df["stage"] == stage)
                active_nodes = nodes_df[stage_mask]
            else:
                active_nodes = nodes_df
            
            # Use standardized names of active nodes for comparison
            # Note: nodes_df['name'] should already be standardized by format_node_df, but we re-standardize to be safe
            node_names = active_nodes["name"].str.lower().unique().tolist()
            if node_names:
                fuzzy_matches = process.extract(val, node_names, scorer=fuzz.WRatio, score_cutoff=80)
                if fuzzy_matches:
                    # Take all matches with the same top score
                    best_score = fuzzy_matches[0][1]
                    good_names = [m[0] for m in fuzzy_matches if m[1] == best_score]
                    matches = active_nodes[active_nodes["name"].str.lower().isin(good_names)]
                    if not matches.empty:
                        print(f"      - [Fuzzy Asset Match] '{identifier}' matches {matches['name'].tolist()}")
        
    return matches["node_id"].tolist()

def apply_manual_locks(source_stage, target_stage, nodes_df, remaining_source, remaining_target, edges, year, 
                       input_type_col=None, output_type_col=None, allowed_units=None):
    """
    Applies overrides from manual_flow_rules.xlsx.
    Matching can be based on Asset names [M], [P], [C]... or Company names [MO], [PO], [CO]...
    """
    rules = load_manual_flow_rules()
    if rules.empty:
        return edges, remaining_source, remaining_target
    
    def clean_type(v):
        if pd.isna(v): return ""
        v = str(v).lower().strip()
        return re.sub(r'[^\w\s]', '', v).strip()
        
    # Filter by allowed_units if provided
    if allowed_units:
        # Normalize unit column and comparison list
        rules = rules[rules["Units"].astype(str).str.strip().isin(allowed_units)].copy()
        if rules.empty:
            return edges, remaining_source, remaining_target

    # Determine which columns to look at based on stages
    # Note: We include [M] in processing source and [C] in processing target to support integrated processing flows.
    # ADDED: 'Partner 1', 'Partner 2', 'Source', 'Target' as stage-agnostic aliases
    stage_to_cols = {
        "mining": ["[M]", "[MO]", "Partner 1", "Partner 2", "Source", "Target"],
        "processing": ["[M]", "[MO]", "[P]", "[PO]", "[C]", "Partner 1", "Partner 2", "Source", "Target"], 
        "cathode": ["[C]", "Partner 1", "Partner 2", "Source", "Target"],
        "battery": ["[B]", "Partner 1", "Partner 2", "Source", "Target"],
        "end_use": ["[E]", "Partner 1", "Partner 2", "Source", "Target"]
    }
    
    s_cols = [c for c in stage_to_cols.get(source_stage, []) if c in rules.columns]
    t_cols = [c for c in stage_to_cols.get(target_stage, []) if c in rules.columns]
    
    if not s_cols or not t_cols:
        return edges, remaining_source, remaining_target

    # Filter rules that have at least one valid source and one valid target from the allowed sets
    mask = rules[s_cols].notna().any(axis=1) & rules[t_cols].notna().any(axis=1)
    relevant_rules = rules[mask].copy()
    
    # Matching Report stats
    total_relevant = len(relevant_rules)
    matched_both = 0
    
    found_any = False
    for _, row in relevant_rules.iterrows():
        unit_type = str(row.get("Units", "")).strip()
        if unit_type.lower() in ["nan", "", "null", "ignore"]:
            continue
            
        # 1. Collect all valid Source and Target IDs for this rule
        all_s_ids_list = []
        for s_col in s_cols:
            s_val = row.get(s_col)
            if pd.isna(s_val) or str(s_val).strip().lower() == "nan":
                continue
            
            s_is_generic = s_col in ["Partner 1", "Partner 2", "Source", "Target"]
            s_is_owner = "O]" in s_col or s_is_generic
            
            s_found = find_nodes_by_identifier(s_val, nodes_df, source_stage, s_is_owner)
            if not s_found and s_is_generic:
                s_found = find_nodes_by_identifier(s_val, nodes_df, source_stage, False)
            
            all_s_ids_list.extend(s_found)
            
        all_t_ids_list = []
        for t_col in t_cols:
            t_val = row.get(t_col)
            if pd.isna(t_val) or str(t_val).strip().lower() == "nan":
                continue
            
            t_is_generic = t_col in ["Partner 1", "Partner 2", "Source", "Target"]
            t_is_owner = "O]" in t_col or t_is_generic
            
            t_found = find_nodes_by_identifier(t_val, nodes_df, target_stage, t_is_owner)
            if not t_found and t_is_generic:
                t_found = find_nodes_by_identifier(t_val, nodes_df, target_stage, False)
                
            all_t_ids_list.extend(t_found)

        # Uniquify and filter to active nodes
        group_s_ids = [s for s in sorted(list(set(all_s_ids_list))) if s in remaining_source.index and remaining_source.at[s, year] > 0.01]
        group_t_ids = [t for t in sorted(list(set(all_t_ids_list))) if t in remaining_target.index and remaining_target.at[t, year] > 0.01]

        # ENFORCE TYPE MATCH: Filter nodes in the group that don't match the required material chemistry
        if ENFORCE_TYPE_MATCH and input_type_col and output_type_col:
            # We must find the common types that exist in both pools
            # This is tricky because a group can have multiple types.
            # We strictly only allow matches where source.type == target.feedstock
            s_nodes = nodes_df[nodes_df["node_id"].isin(group_s_ids)]
            t_nodes = nodes_df[nodes_df["node_id"].isin(group_t_ids)]
            
            s_types = s_nodes[input_type_col].apply(clean_type).unique()
            t_feedstocks = t_nodes[output_type_col].apply(clean_type).unique()
            
            common_types = set(s_types).intersection(set(t_feedstocks))
            if not common_types:
                # No compatible material types in these manually locked groups
                continue
            
            # Re-filter groups to only those that possess the common types
            group_s_ids = s_nodes[s_nodes[input_type_col].apply(clean_type).isin(common_types)]["node_id"].tolist()
            group_t_ids = t_nodes[t_nodes[output_type_col].apply(clean_type).isin(common_types)]["node_id"].tolist()

        if not group_s_ids or not group_t_ids:
            continue
            
        # 2. Calculate Group-Level Totals
        total_s_rem = sum(remaining_source.at[s, year] for s in group_s_ids)
        total_t_rem = sum(remaining_target.at[t, year] for t in group_t_ids)
        
        # 3. Determine the "Defined Total" for this specific rule group
        rule_vol = 0.0
        if unit_type == "VI":
            # VI logic: Maximize flow between these two groups
            rule_vol = min(total_s_rem, total_t_rem)
        elif unit_type == "LCETPA":
            # Fixed Tonnage logic: Cap at actual physical capacity
            target_flow = pd.to_numeric(row.get(str(year), 0), errors='coerce')
            if pd.isna(target_flow): target_flow = 0
            rule_vol = min(target_flow, total_s_rem, total_t_rem)
        elif unit_type == "%":
            # Percentage of original installed capacity (Summed across all sources in group)
            total_orig_cap = sum(nodes_df[nodes_df["node_id"] == s].iloc[0][year] for s in group_s_ids)
            percentage = pd.to_numeric(row.get(str(year), 0), errors='coerce')
            if pd.isna(percentage): percentage = 0
            target_flow = (percentage / 100.0) * total_orig_cap
            rule_vol = min(target_flow, total_s_rem, total_t_rem)
        
        if rule_vol <= 0.01:
            continue
            
        matched_both += 1
        if not found_any:
            print(f"  - Applying Manual {source_stage} -> {target_stage} Locks:")
            found_any = True
            
        # Log group summary
        if len(group_s_ids) > 1 or len(group_t_ids) > 1:
            print(f"    [Lock-Group] {len(group_s_ids)} Sources -> {len(group_t_ids)} Targets | {unit_type}: {rule_vol:,.0f} LCE (Proportional)")

        # 4. Proportional Distribution across the group
        # Flow(s,t) = rule_vol * (SourceShare) * (TargetShare)
        # where SourceShare = s_rem / total_s_rem and TargetShare = t_rem / total_t_rem
        
        for s_id in group_s_ids:
            s_rem = remaining_source.at[s_id, year]
            s_share = s_rem / total_s_rem if total_s_rem > 0 else 0
            
            for t_id in group_t_ids:
                # Block self-loops (e.g. Processing -> Processing same asset)
                if str(s_id) == str(t_id):
                    continue
                    
                t_rem = remaining_target.at[t_id, year]
                t_share = t_rem / total_t_rem if total_t_rem > 0 else 0
                
                # Proportional flow
                flow = rule_vol * s_share * t_share
                
                if flow > 0.01:
                    s_name = nodes_df[nodes_df["node_id"] == s_id].iloc[0]["name"]
                    t_name = nodes_df[nodes_df["node_id"] == t_id].iloc[0]["name"]
                    
                    # Only print individual links if it's a 1:1 match (Group summary printed above for N:M)
                    if len(group_s_ids) == 1 and len(group_t_ids) == 1:
                         print(f"    [Lock] {s_name} -> {t_name} | {unit_type}: {flow:,.0f} LCE")

                    new_edge = pd.DataFrame([{
                        "source": s_id, "target": t_id,
                        "flow_volume": flow, "tier": "Manual Lock",
                        "match_type": unit_type,
                        "source_ids": s_id, "target_ids": t_id
                    }])
                    edges = pd.concat([edges, new_edge], ignore_index=True)
                    
                    remaining_source.at[s_id, year] -= flow
                    remaining_target.at[t_id, year] -= flow

    if total_relevant > 0:
        print(f"  - Manual Matching Coverage ({source_stage}->{target_stage}): {matched_both}/{total_relevant} rules matched nodes on both sides.")

    return edges, remaining_source, remaining_target

def get_global_matching_stats(nodes_df):
    """
    Analyzes every rule in manual_flow_rules.csv and reports how many 
    successfully match nodes on both sides (Source AND Target).
    """
    rules = load_manual_flow_rules()
    if rules.empty:
        return

    stage_cols = {
        "[M]": "mining", "[MO]": "mining",
        "[P]": "processing", "[PO]": "processing",
        "[C]": "cathode",
        "[B]": "battery",
        "[E]": "end_use"
    }

    matched_count = 0
    total_count = 0

    for _, row in rules.iterrows():
        unit = str(row.get("Units", "")).strip().lower()
        if unit in ["ignore", "nan", ""]:
            continue
        
        total_count += 1
        
        # Find all columns that have nodes matched
        found_stages = []
        for col, stage in stage_cols.items():
            if col in row and pd.notna(row[col]):
                is_owner = "O]" in col
                ids = find_nodes_by_identifier(row[col], nodes_df, stage, is_owner)
                if ids:
                    found_stages.append(stage)
        
        # A rule matches if it has at least two distinct stages that match nodes
        # OR if it matches two different entities within the same stage (e.g. Proc to Proc)
        unique_stages = set(found_stages)
        if len(unique_stages) >= 2:
            matched_count += 1
        elif len(found_stages) >= 2:
            # Same stage (e.g. processing -> processing)
            matched_count += 1

    print(f"\n--- Global Manual Flow Matching Report ---")
    print(f"Total Rules in Spreadsheet: {len(rules)}")
    print(f"Active Rules (Not ignored): {total_count}")
    print(f"Rules with Valid Source & Target Matches: {matched_count} ({matched_count/total_count*100:.1f}%)")
    print(f"-------------------------------------------\n")

def load_all_partnership_data():
    """
    Consolidates partnership tracking data from various sources (API calls).
    Returns a unified DataFrame with normalized columns: [partner_1, partner_2, rank].
    """
    keys = ["api_lithium", "api_cathode", "api_battery"]
    all_dfs = []
    
    from locking_sankey.utils import pull_local_excel
    
    for key in keys:
        df = pull_local_excel(key)
        if df is not None:
            # Normalize column names for merging
            # We look for columns like 'Partner 1', 'Partner 2', 'Rank'
            p1_col = next((c for c in df.columns if "Partner 1" in c or "p1" in c.lower()), None)
            p2_col = next((c for c in df.columns if "Partner 2" in c or "p2" in c.lower()), None)
            rank_col = next((c for c in df.columns if "rank" in c.lower()), None)
            
            if p1_col and p2_col and rank_col:
                subset = df[[p1_col, p2_col, rank_col]].copy()
                subset.columns = ["partner_1", "partner_2", "rank"]
                all_dfs.append(subset)
                
    if not all_dfs:
        return pd.DataFrame()
        
    final = pd.concat(all_dfs, ignore_index=True)
    return final
