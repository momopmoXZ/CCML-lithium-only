import pandas as pd
import numpy as np
from pathlib import Path

def identify_critical_nodes(trace_enriched_df, year="2023", top_n=10, verbose=True):
    """
    Identifies 'Critical Nodes' (Foci) for a specific supply chain trace.
    A node is critical if it represents a significant share of the procurement baseline.
    """
    if trace_enriched_df.empty:
        if verbose: print("Empty trace provided. Cannot identify critical nodes.")
        return None

    vol_col = year if year in trace_enriched_df.columns else "flow_volume"
    
    # 1. Calculate Total Traced Volume at the battery stage (The Baseline)
    total_traced = trace_enriched_df[trace_enriched_df["stage_target"] == "battery"][vol_col].sum()
    if total_traced == 0:
        total_traced = trace_enriched_df[vol_col].sum() # Fallback to total flow if battery stage missing

    # 2. Aggregate Mass by Source Node
    # We aggregate by node_id to identify specific facilities
    node_importance = trace_enriched_df.groupby([
        "source", "stage_source", "type_source", "country_source", "company_src"
    ])[vol_col].sum().reset_index()

    # 3. Calculate Procurement Share (%)
    node_importance["share_pct"] = (node_importance[vol_col] / total_traced) * 100
    
    # Sort by importance
    node_importance = node_importance.sort_values("share_pct", ascending=False)

    if verbose:
        print(f"\n--- CRITICAL NODE ANALYSIS (Top {top_n} by Procurement Share) ---")
        print(f"Total Trace Baseline: {total_traced:,.0f} LCE")
    
    # Format for display
    display_df = node_importance.head(top_n).copy()
    display_df["share_pct"] = display_df["share_pct"].round(1).astype(str) + "%"
    
    # 4. Stage-specific Hubs
    stages = ["mining", "processing", "cathode"]
    reports = {}
    
    for stage in stages:
        stage_df = node_importance[node_importance["stage_source"] == stage].head(5)
        if not stage_df.empty:
            reports[stage] = stage_df
            if verbose:
                print(f"\nTop {stage.title()} Hubs:")
                for _, row in stage_df.iterrows():
                    print(f"  - {row['company_src']} ({row['country_source']}): {row['share_pct']:.1f}%")
                    # Highlight "Single Point of Failure" Risk (>40%)
                    if row['share_pct'] >= 40:
                        print(f"    [!] WARNING: High Concentration Risk (>{row['share_pct']:.0f}%)")

    return node_importance

if __name__ == "__main__":
    print("This module is intended to be imported and called with a trace dataframe.")
