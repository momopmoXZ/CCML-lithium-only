import pandas as pd
import re
import json
import utils.antialiasing as aa
from locking_sankey.utils import ENFORCE_TYPE_MATCH

def safe_divide(a, b):
    return a / b if b != 0 else 0

def even_source_target_allocation(
    edges: pd.DataFrame,
    remaining_source_df: pd.DataFrame,
    remaining_target_df: pd.DataFrame,
    match_df: pd.DataFrame,
    year: str,
    tier_label: str,
    edge_type_col: str = "partnership",
    source_nodes: pd.DataFrame = None, 
    target_nodes: pd.DataFrame = None  
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Core allocation logic: Distributes flow proportionally across matching sources and targets
    within an isolated matching bucket, matching original 'paper' methodology dynamically.
    """
    if match_df.empty:
        return edges, remaining_source_df, remaining_target_df

    remaining_source_df = remaining_source_df.copy()
    remaining_source_df.index = remaining_source_df.index.astype(int)
    remaining_target_df = remaining_target_df.copy()
    remaining_target_df.index = remaining_target_df.index.astype(int)
    
    if source_nodes is not None:
        source_nodes["node_id"] = source_nodes["node_id"].astype(int)
    if target_nodes is not None:
        target_nodes["node_id"] = target_nodes["node_id"].astype(int)

    s_pool_df = source_nodes.set_index("node_id") if source_nodes is not None else remaining_source_df
    t_pool_df = target_nodes.set_index("node_id") if target_nodes is not None else remaining_target_df
    
    match_df["node_id"] = match_df["node_id"].astype(int)
    match_df["node_id_target"] = match_df["node_id_target"].astype(int)

    all_s_ids = set(match_df["node_id"])
    all_t_ids = set(match_df["node_id_target"])

    # Filter available nodes
    active_src = [s for s in all_s_ids if s in remaining_source_df.index and remaining_source_df.loc[s, year].sum() > 0.01 and s_pool_df.loc[s, year].sum() > 0.01]
    active_tgt = [t for t in all_t_ids if t in remaining_target_df.index and remaining_target_df.loc[t, year].sum() > 0.01 and t_pool_df.loc[t, year].sum() > 0.01]

    if not active_src or not active_tgt:
        return edges, remaining_source_df, remaining_target_df
        
    # Calculate group-level pool totals exactly for this subset
    available_total = sum(s_pool_df.loc[s, year].sum() for s in active_src)
    target_total = sum(t_pool_df.loc[t, year].sum() for t in active_tgt)
    
    source_utilisation_ratio = min(1, safe_divide(target_total, available_total))
    
    pool_matches = match_df[
        match_df["node_id"].isin(active_src) & 
        match_df["node_id_target"].isin(active_tgt)
    ]
    
    allocated_total = 0
    new_edges_list = []
    
    for _, row in pool_matches.iterrows():
        s_id, t_id = int(row["node_id"]), int(row["node_id_target"])
        s_pool_vol = s_pool_df.loc[s_id, year].sum()
        t_pool_vol = t_pool_df.loc[t_id, year].sum()
        
        phys_s_vol = remaining_source_df.loc[s_id, year].sum()
        phys_t_vol = remaining_target_df.loc[t_id, year].sum()
        
        flow = s_pool_vol * source_utilisation_ratio * safe_divide(t_pool_vol, target_total)
        flow = min(flow, phys_s_vol, phys_t_vol)
        
        if flow > 0.01:
            new_edges_list.append({
                "source": s_id, "target": t_id,
                "flow_volume": flow, "tier": tier_label,
                "type": edge_type_col,
                "match_type": "Automatic",
                "source_ids": s_id, "target_ids": t_id
            })
            allocated_total += flow
            remaining_source_df.at[s_id, year] -= flow
            remaining_target_df.at[t_id, year] -= flow

    if new_edges_list:
        if not edges.empty:
            edges = pd.concat([edges, pd.DataFrame(new_edges_list)], ignore_index=True)
        else:
            edges = pd.DataFrame(new_edges_list)

    if allocated_total > 0:
        pass # print(f"    - [{tier_label}] Allocated {allocated_total:,.0f} LCE across {len(new_edges_list)} links.")

    return edges, remaining_source_df, remaining_target_df

def apply_confidence_steps(
    source_nodes, target_nodes, 
    remaining_source, remaining_target, 
    all_edges, year, tier_type,
    input_type_col=None, output_type_col=None
):
    """
    Implements Confidence 3 (Strict) and Confidence 4 (Fuzzy).
    Matches nodes directly based on internal ownership/name columns.
    """
    src_df = source_nodes.copy()
    tgt_df = target_nodes.copy()
    
    owner_cols = ["name", "operation", "company", "Primary Project Owner", "Secondary Owner", "Third Owner"]
    suffixes_regex = re.compile(r'\b(inc|ltd|corp|co|gmbh|pty|plc|llc|limited|corporation)\b\.?', flags=re.IGNORECASE)
    punct_regex = re.compile(r'[^\w\s]')

    def clean_type(v):
        if pd.isna(v): return ""
        v = str(v).lower().strip()
        return re.sub(r'[^\w\s]', '', v).strip()

    def clean(v):
        if pd.isna(v): return ""
        v = str(v).lower().strip()
        v = suffixes_regex.sub('', v)
        v = punct_regex.sub('', v)
        return v.strip()

    def get_standardized(v):
        if pd.isna(v): return ""
        return aa.standardize_name(str(v)).lower().strip()

    # For speed, we can melt the dataframes to join on any owner column
    use_cols = [c for c in owner_cols if c in src_df.columns]
    src_melt = src_df.melt(id_vars=["node_id"], value_vars=use_cols, var_name="col", value_name="name_val")
    tgt_use_cols = [c for c in owner_cols if c in tgt_df.columns]
    tgt_melt = tgt_df.melt(id_vars=["node_id"], value_vars=tgt_use_cols, var_name="col", value_name="name_val")
    
    src_melt = src_melt[src_melt["name_val"].notna()]
    tgt_melt = tgt_melt[tgt_melt["name_val"].notna()]

    mode = "strict" if tier_type.lower() == "apply 3" else "fuzzy"

    if mode == "strict":
        src_melt["match_key"] = src_melt["name_val"].astype(str).str.lower().str.strip()
        tgt_melt["match_key"] = tgt_melt["name_val"].astype(str).str.lower().str.strip()
        match_df = src_melt.merge(tgt_melt, on="match_key", suffixes=("", "_target"))
    else:
        # Fuzzy does both clean and standardized
        src_melt["clean"] = src_melt["name_val"].apply(clean)
        src_melt["alias"] = src_melt["name_val"].apply(get_standardized)
        tgt_melt["clean"] = tgt_melt["name_val"].apply(clean)
        tgt_melt["alias"] = tgt_melt["name_val"].apply(get_standardized)
        
        m1 = src_melt.merge(tgt_melt, on="clean", suffixes=("", "_target"))
        m2 = src_melt.merge(tgt_melt, on="alias", suffixes=("", "_target"))
        match_df = pd.concat([m1[["node_id", "node_id_target"]], m2[["node_id", "node_id_target"]]]).drop_duplicates()

    # ENFORCE TYPE MATCH: Filter by product-feedstock compatibility
    if ENFORCE_TYPE_MATCH and input_type_col and output_type_col and not match_df.empty:
        # Join matching nodes back to node DataFrames to check their types
        node_matches = match_df.merge(src_df[["node_id", input_type_col]], on="node_id")
        node_matches = node_matches.merge(tgt_df[["node_id", output_type_col]], left_on="node_id_target", right_on="node_id", suffixes=("", "_tgt_table"))
        
        # Exact match (lowercase + punct removed)
        node_matches["s_type_clean"] = node_matches[input_type_col].apply(clean_type)
        node_matches["t_type_clean"] = node_matches[output_type_col].apply(clean_type)
        
        match_df = node_matches[node_matches["s_type_clean"] == node_matches["t_type_clean"]][["node_id", "node_id_target"]]

    if match_df.empty:
        return all_edges, remaining_source, remaining_target
        
    match_df = match_df[["node_id", "node_id_target"]].drop_duplicates()
    return even_source_target_allocation(all_edges, remaining_source, remaining_target, match_df, year, tier_type.title(),
                                         source_nodes=source_nodes, target_nodes=target_nodes)

def apply_greedy_match(source_nodes, target_nodes, remaining_source, remaining_target, all_edges, year, left_cols, right_cols, label):
    """
    Helper for Apply Company Country, Apply Company, etc.
    Groups matched sets strictly by their distinct matching categories to prevent component pooling.
    """
    s_df = source_nodes.copy()
    t_df = target_nodes.copy()
    
    for c in left_cols:
        s_df[c] = s_df[c].fillna("").astype(str).apply(aa._norm)
    for c in right_cols:
        t_df[c] = t_df[c].fillna("").astype(str).apply(aa._norm)
    
    match_df = s_df.merge(t_df, left_on=left_cols, right_on=right_cols, suffixes=("", "_target"))
    if match_df.empty:
        return all_edges, remaining_source, remaining_target
        
    from locking_sankey.utils import PAPER_MODE
    if PAPER_MODE:
        # Group by the matched columns to ensure buckets are processed independently, as in the paper
        grouped = match_df.groupby(left_cols)
        matched_total_edges = 0
        allocated_total = 0
        
        for group_keys, bucket_df in grouped:
            unique_matches = bucket_df[["node_id", "node_id_target"]].drop_duplicates()
            original_len = len(all_edges)
            all_edges, remaining_source, remaining_target = even_source_target_allocation(
                all_edges, remaining_source, remaining_target, unique_matches, year, label,
                source_nodes=source_nodes, target_nodes=target_nodes
            )
            # Track newly added edges for diagnostic log
            new_edges = len(all_edges) - original_len
            matched_total_edges += new_edges
            if new_edges > 0:
                allocated_total += all_edges.iloc[-new_edges:]["flow_volume"].sum()
                
        if allocated_total > 0:
            print(f"    - [{label}] Expected Paper Bucket Behaviour: Allocated {allocated_total:,.0f} LCE across {matched_total_edges} links.")
        return all_edges, remaining_source, remaining_target
    else:
        # Standard behaviour: dump all into a single match frame and allocate dynamically.
        match_df = match_df[["node_id", "node_id_target"]].drop_duplicates()
        return even_source_target_allocation(all_edges, remaining_source, remaining_target, match_df, year, label,
                                             source_nodes=source_nodes, target_nodes=target_nodes)
