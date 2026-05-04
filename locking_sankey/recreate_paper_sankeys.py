import pandas as pd
import numpy as np
import sys
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from locking_sankey.utils import load_local_csv, pull_local_excel, DEFAULT_YEAR, AGGREGATE_BY, DEFAULT_COUNTRY_COLORS
from locking_sankey.graph_assembly import graph_assembly
from locking_sankey.country_trace_analysis import recursive_trace_back

def generate_sankey_diagram(nodes, edges, output_name, title, stats_str=""):
    """
    Generates a Plotly HTML Sankey diagram using the EXACT styling from sankey_gen.py
    but using a filtered/attributed set of edges.
    """
    if edges.empty:
        print(f"Skipping {title}: No edges provided.")
        return

    # Load optional end use nodes
    end_use_nodes = pd.DataFrame()
    end_use_path = Path(__file__).parent / "data" / "benchmark_end_use.csv"
    if end_use_path.exists():
        end_use_nodes = pd.read_csv(end_use_path)

    unit_conversion = pull_local_excel("unit_conversion")

    edges = edges.loc[:, ~edges.columns.duplicated()]
    edges["source"] = pd.to_numeric(edges["source"], errors='coerce')
    edges["target"] = pd.to_numeric(edges["target"], errors='coerce')

    volume_col = DEFAULT_YEAR 
    if volume_col not in edges.columns:
        volume_col = "flow_volume" if "flow_volume" in edges.columns else "2024"

    full_nodes = nodes.copy()
    if not end_use_nodes.empty:
        full_nodes = pd.concat([nodes, end_use_nodes], ignore_index=True)

    stage_prefix = {
        "mining": "[M]", "processing": "[P]", "cathode": "[C]", "battery": "[B]", "end_use": "[E]"
    }

    cols_to_pull = ["type", "stage", "name", "company", "country"]
    edge_cols_to_drop = [c for c in cols_to_pull if c in edges.columns]
    edges_clean = edges.drop(columns=edge_cols_to_drop)

    inputs = edges_clean.merge(
        full_nodes[["node_id"] + cols_to_pull],
        left_on="source",
        right_on="node_id",
        how="inner"
    )
    
    outputs = inputs.merge(
        full_nodes[["node_id"] + cols_to_pull],
        left_on="target",
        right_on="node_id",
        how="inner",
        suffixes=("_source", "_target")
    )

    agg_map = {"type": "type", "company": "company", "country": "country", "asset": "name"}
    group_field = agg_map.get(AGGREGATE_BY.lower(), "name")
    
    group_cols = [f"stage_source", f"{group_field}_source", f"stage_target", f"{group_field}_target", "country_source"]
    if "edge_type" in outputs.columns: group_cols.append("edge_type")
    
    outputs[f"{group_field}_source"] = outputs[f"{group_field}_source"].fillna("Unknown").astype(str)
    outputs[f"{group_field}_target"] = outputs[f"{group_field}_target"].fillna("Unknown").astype(str)
    
    all_flows = outputs.groupby(group_cols)[volume_col].sum().reset_index()
    
    def get_prefixed_label(row, side):
        stage = row[f"stage_{side}"]
        val = row[f"{group_field}_{side}"]
        prefix = stage_prefix.get(stage, "[?]")
        return f"{prefix} {val}"
        
    all_flows["label_source"] = all_flows.apply(lambda r: get_prefixed_label(r, "source"), axis=1)
    all_flows["label_target"] = all_flows.apply(lambda r: get_prefixed_label(r, "target"), axis=1)
    if "edge_type" not in all_flows.columns: all_flows["edge_type"] = "flow"
    
    if unit_conversion is not None and "edge_conversion" in unit_conversion.columns:
        all_flows = all_flows.merge(
            unit_conversion[["type", "edge_conversion"]],
            left_on="edge_type",
            right_on="type",
            how="left"
        )
        all_flows["edge_conversion"] = all_flows["edge_conversion"].fillna(1)
        all_flows[volume_col] = all_flows[volume_col] * all_flows["edge_conversion"]
    

    unique_countries = sorted(list(set(all_flows["country_source"])))
    cmap = plt.get_cmap("tab20")
    country_colors = {}
    for i, c in enumerate(unique_countries):
        if c in DEFAULT_COUNTRY_COLORS:
            country_colors[c] = DEFAULT_COUNTRY_COLORS[c]
        else:
            country_colors[c] = mcolors.to_hex(cmap(i % 20))
            
    def hex_to_rgba(hex_color, opacity=0.45):
        try:
            rgb = mcolors.to_rgb(hex_color)
            return f"rgba({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)}, {opacity})"
        except:
            return f"rgba(128, 128, 128, {opacity})"

    try:
        import plotly.graph_objects as go
        all_labels = sorted(list(set(all_flows["label_source"]).union(set(all_flows["label_target"]))))
        label_to_idx = {label: i for i, label in enumerate(all_labels)}
        
        fig = go.Figure(data=[go.Sankey(
            node = dict(pad = 15, thickness = 20, line = dict(color = "black", width = 0.5), label = all_labels),
            link = dict(
                source = all_flows["label_source"].map(label_to_idx).tolist(),
                target = all_flows["label_target"].map(label_to_idx).tolist(),
                value = all_flows[volume_col].tolist(),
                color = [hex_to_rgba(country_colors.get(row["country_source"], "#888888"), 0.5) for _, row in all_flows.iterrows()]
            )
        )])
        fig.update_layout(
            title_text=f"{title}<br><sub>{stats_str}</sub>",
            font_size=10
        )
        output_html = Path(__file__).parent / output_name
        fig.write_html(str(output_html))
        print(f"Success! Sankey HTML saved to: {output_html}")
    except ImportError:
        print("Warning: 'plotly' module not found.")


def main():
    print(f"--- Running Paper Sankey Suite | Year: {DEFAULT_YEAR} ---")
    
    # 1. Ensure latest graph is built with all match algorithms (including Rank 5)
    print("Rebuilding supply graph to ensure latest data (incorporating Rank 5 Customs)...")
    graph_assembly()
    
    # 2. Load the resulting nodes and edges
    nodes = load_local_csv("benchmark_nodes.csv")
    edges = load_local_csv("benchmark_edges.csv")
    
    if nodes is None or edges is None or edges.empty:
        print("Error loading node or edge data. Aborting.")
        return
        
    # Standardize column types
    if "source" not in edges.columns and "source_ids" in edges.columns:
        edges = edges.rename(columns={"source_ids": "source"})
    if "target" not in edges.columns and "target_ids" in edges.columns:
        edges = edges.rename(columns={"target_ids": "target"})
        
    edges["source"] = pd.to_numeric(edges["source"], errors='coerce')
    edges["target"] = pd.to_numeric(edges["target"], errors='coerce')
    nodes["country"] = nodes["country"].fillna("").astype(str)

    # ---------------------------------------------------------
    # 1. Global Sankey (Full Trace)
    # ---------------------------------------------------------
    print("\n--- Generating Global Sankey ---")
    generate_sankey_diagram(
        nodes, 
        edges, 
        output_name="global_sankey.html", 
        title="Global Lithium Supply Chain",
        stats_str=f"Aggregated by: {AGGREGATE_BY.capitalize()}"
    )
    
    # ---------------------------------------------------------
    # 2. China-based Manufacturers Sankey
    # ---------------------------------------------------------
    print("\n--- Generating China-based Manufacturers Sankey ---")
    # Find all battery factories located in China
    china_batteries = nodes[(nodes["stage"] == "battery") & (nodes["country"].str.upper() == "CHN")]
    
    if china_batteries.empty:
        print("Warning: No battery manufacturers found in China (CHN).")
    else:
        print(f"Found {len(china_batteries)} battery manufacturers in China. Tracing upstream...")
        china_edges = recursive_trace_back(edges, nodes, china_batteries, DEFAULT_YEAR)
        generate_sankey_diagram(
            nodes, 
            china_edges, 
            output_name="china_manufacturers_sankey.html", 
            title="China-based Battery Manufacturers - Supply Chain Trace",
            stats_str=f"Proportional Attributed Flow | Aggregated by: {AGGREGATE_BY.capitalize()}"
        )

    # ---------------------------------------------------------
    # 3. UK-based Manufacturers Sankey
    # ---------------------------------------------------------
    print("\n--- Generating UK-based Manufacturers Sankey ---")
    # Note: the country code for UK in the data varies ("GBR" or "UK"). We check both.
    uk_batteries = nodes[(nodes["stage"] == "battery") & ((nodes["country"].str.upper() == "GBR") | (nodes["country"].str.upper() == "UK"))]
    
    if uk_batteries.empty:
        print("Warning: No battery manufacturers found in UK/GBR.")
    else:
        print(f"Found {len(uk_batteries)} battery manufacturers in the UK. Tracing upstream...")
        uk_edges = recursive_trace_back(edges, nodes, uk_batteries, DEFAULT_YEAR)
        generate_sankey_diagram(
            nodes, 
            uk_edges, 
            output_name="uk_manufacturers_sankey.html", 
            title="UK-based Battery Manufacturers - Supply Chain Trace",
            stats_str=f"Proportional Attributed Flow | Aggregated by: {AGGREGATE_BY.capitalize()}"
        )
        
    print("\n--- Sankey Suite Generation Complete ---")

if __name__ == "__main__":
    main()
