import pandas as pd
import numpy as np
import sys
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from pathlib import Path

# Line 9: Add the project root to sys.path so we can import internal modules like 'locking_sankey.utils'.
sys.path.append(str(Path(__file__).parent.parent))

# Line 11: Import standard utilities, data paths, and global settings (like DEFAULT_YEAR = "2024").
from locking_sankey.utils import load_local_csv, pull_local_excel, FILE_PATHS, DEFAULT_YEAR, AGGREGATE_BY
from locking_sankey.graph_assembly import graph_assembly

def sankey_gen():
    """
    This function generates a Sankey diagram (HTML) and a text output (SankeyMatic) 
    representing the lithium supply chain flow for a specific year.
    """
    # Line 18: Print the start status of the generation process using global configuration variables.
    print(f"--- Starting Sankey Generation | Year: {DEFAULT_YEAR} | Aggregate By: {AGGREGATE_BY} ---")
    
    # Line 20: Run the allocation pipeline automatically.
    # Why: This ensures that any changes to manual rules or raw data are reflected in the Sankey immediately.
    print(f"Running Asset Assembly & Matching Pipeline...")
    graph_assembly()
    
    # Line 21: Load the node data (assets) and edge data (links) created by the assembly step.
    # Why: graph_assembly.py prepares these files with standardized columns and matching.
    nodes = load_local_csv("benchmark_nodes.csv")
    edges = load_local_csv("benchmark_edges.csv")
    
    # Line 25: Safety check. If edges are missing, the visualization cannot proceed.
    if edges is None or edges.empty:
        print("Error: No edges found. Please run graph_assembly.py first.")
        return

    # Line 29-33: Load optional 'End Use' nodes (e.g. EV manufacturers) if the file exists.
    # Why: This allows the sankey to extend beyond batteries into final sectors.
    end_use_nodes = pd.DataFrame()
    end_use_path = FILE_PATHS.get("end_use_nodes")
    if end_use_path and end_use_path.exists():
        end_use_nodes = pd.read_csv(end_use_path)
    
    # Line 36: Load unit conversion factors from Excel.
    # Why: Necessary if inputs are in Lithium Carbonate Equivalent (LCE) and outputs need different units.
    unit_conversion = pull_local_excel("unit_conversion")
    
    # Line 39-44: Standardize column names for 'source' and 'target' node IDs.
    # Why: Ensures compatibility between different versions of the graph assembly logic.
    if "source" not in edges.columns and "source_ids" in edges.columns:
        edges = edges.rename(columns={"source_ids": "source"})
    if "target" not in edges.columns and "target_ids" in edges.columns:
        edges = edges.rename(columns={"target_ids": "target"})
    
    # Line 46-52: Clean up edges and ensure the volume column is correctly set to the chosen year (defaulting to 2024).
    # Why: This aligns the code with the actual data structure where volume is stored in the year's title (e.g. '2024').
    edges = edges.loc[:, ~edges.columns.duplicated()]
    edges["source"] = pd.to_numeric(edges["source"], errors='coerce')
    edges["target"] = pd.to_numeric(edges["target"], errors='coerce')
    
    # Line 54: We use the volume column that matches our current perspective (e.g., '2024').
    # Why: The previous '2023_volume' was an internal placeholder. This is now mapped to the real data column.
    volume_col = DEFAULT_YEAR 
    if volume_col not in edges.columns:
        # Fallback to 'flow_volume' if the specific year column hasn't been generated yet for edges.
        volume_col = "flow_volume" if "flow_volume" in edges.columns else "2024"
    
    # Line 61: Create a unified node pool for lookup.
    full_nodes = nodes.copy()
    if not end_use_nodes.empty:
        full_nodes = pd.concat([nodes, end_use_nodes], ignore_index=True)
    
    # Line 65: Define prefixes for stage labels (e.g. [M] for Mining). 
    # Why: This makes the resulting diagram much easier to scan visually.
    stage_prefix = {
        "mining": "[M]", "processing": "[P]", "cathode": "[C]", "battery": "[B]", "end_use": "[E]"
    }

    # Line 71: Merge the edges with the node data to get attributes for the 'source' nodes.
    # Why: Edges only contain IDs; we need 'name', 'company', etc., for labels and aggregation.
    cols_to_pull = ["type", "stage", "name", "company", "country"]
    edge_cols_to_drop = [c for c in cols_to_pull if c in edges.columns]
    edges_clean = edges.drop(columns=edge_cols_to_drop)

    inputs = edges_clean.merge(
        full_nodes[["node_id"] + cols_to_pull],
        left_on="source",
        right_on="node_id",
        how="inner"
    )
    
    # Line 83: Merge again to get attributes for the 'target' nodes.
    # Why: Same as above, but for the destination end of each flow link.
    outputs = inputs.merge(
        full_nodes[["node_id"] + cols_to_pull],
        left_on="target",
        right_on="node_id",
        how="inner",
        suffixes=("_source", "_target")
    )
    
    # Line 92: Choose the field for aggregation based on user settings (default is 'asset' -> 'name').
    # Why: Allows high-level views (by company/country) or detailed views (by asset name).
    print(f"Aggregating Sankey by: {AGGREGATE_BY}...")
    agg_map = {"type": "type", "company": "company", "country": "country", "asset": "name"}
    group_field = agg_map.get(AGGREGATE_BY.lower(), "name")
    
    # Line 97: Construct the grouping list. We group by stage and the chosen field for both ends.
    group_cols = [f"stage_source", f"{group_field}_source", f"stage_target", f"{group_field}_target"]
    if "edge_type" in outputs.columns: group_cols.append("edge_type")
    
    # Line 101-102: Fill missing values to avoid issues during the groupby sum operation.
    outputs[f"{group_field}_source"] = outputs[f"{group_field}_source"].fillna("Unknown").astype(str)
    outputs[f"{group_field}_target"] = outputs[f"{group_field}_target"].fillna("Unknown").astype(str)
    
    # Line 105: Perform the aggregation. Sum all individual asset flows into the grouped buckets.
    # Why: This reduces hundreds of tiny lines into manageable thematic flows.
    all_flows = outputs.groupby(group_cols)[volume_col].sum().reset_index()
    
    # Line 108: Define a helper for generating prefixed labels (e.g. '[M] Albemarle').
    def get_prefixed_label(row, side):
        stage = row[f"stage_{side}"]
        val = row[f"{group_field}_{side}"]
        prefix = stage_prefix.get(stage, "[?]")
        return f"{prefix} {val}"
        
    # Line 115-117: Apply label generation and ensure an 'edge_type' exists for coloring.
    all_flows["label_source"] = all_flows.apply(lambda r: get_prefixed_label(r, "source"), axis=1)
    all_flows["label_target"] = all_flows.apply(lambda r: get_prefixed_label(r, "target"), axis=1)
    if "edge_type" not in all_flows.columns: all_flows["edge_type"] = "flow"
    
    # Line 120-129: Apply unit conversions if defined (e.g. Tonnes -> KT).
    if unit_conversion is not None and "edge_conversion" in unit_conversion.columns:
        all_flows = all_flows.merge(
            unit_conversion[["type", "edge_conversion"]],
            left_on="edge_type",
            right_on="type",
            how="left"
        )
        all_flows["edge_conversion"] = all_flows["edge_conversion"].fillna(1)
        all_flows[volume_col] = all_flows[volume_col] * all_flows["edge_conversion"]
    
    # Line 132: Map colors to supply chain stages (Mining = Blue, Processing = Orange, etc.).
    # Why: Using consistent colors per stage allows the eye to quickly interpret the supply chain structure.
    unique_stages = set(all_flows["stage_source"]).union(set(all_flows["stage_target"]))
    cmap = plt.get_cmap("tab10")
    stage_colors = {s: cmap(i % 10)[:3] for i, s in enumerate(unique_stages)}
    
    # Line 137-139: Helper to adjust brightness for different edge types within a stage.
    def adjust_color(rgb, amount=1.2):
        r, g, b = rgb
        return (min(1, max(0, r*amount)), min(1, max(0, g*amount)), min(1, max(0, b*amount)))
        
    # Line 142-152: Assign final hex colors to each flow link.
    color_map = {}
    for stage in unique_stages:
        base = stage_colors.get(stage, (0.5, 0.5, 0.5))
        edges_in_stage = all_flows.loc[all_flows["stage_source"] == stage, "edge_type"].unique()
        amounts = np.linspace(0.8, 1.2, len(edges_in_stage)) if len(edges_in_stage) > 0 else [1.0]
        for e, amt in zip(edges_in_stage, amounts):
            color_map[(stage, e)] = mcolors.to_hex(adjust_color(base, amt))
            
    all_flows["color_hex"] = [
        color_map.get((row["stage_source"], row["edge_type"]), "#888888")
        for _, row in all_flows.iterrows()
    ]
    
    # Line 155-163: Calculate coverage and efficiency statistics for validation.
    # Why: If 'Flow Eff' is low, it means we are losing too much mass in the matching heuristic.
    mine_nodes = full_nodes[full_nodes["stage"] == "mining"]
    total_mine_ids = mine_nodes["node_id"].unique()
    flow_sources = outputs["node_id_source"].unique()
    mines_in_flow = [m for m in total_mine_ids if m in flow_sources]
    total_mined_capacity = mine_nodes[DEFAULT_YEAR].sum()
    captured_mined_vol = outputs[outputs["stage_source"] == "mining"][volume_col].sum()
    efficiency = (captured_mined_vol / total_mined_capacity * 100) if total_mined_capacity > 0 else 0
    coverage_pct = (len(mines_in_flow) / len(total_mine_ids) * 100) if len(total_mine_ids) > 0 else 0
    stats_str = f"Mines: {len(mines_in_flow)}/{len(total_mine_ids)} ({coverage_pct:.1f}%) | Flow Eff: {efficiency:.1f}%"
    print(f"\n--- Summary Statistics ---\n{stats_str}")
    
    # Line 166-173: Generate 'SankeyMatic' compatible string and save to text file.
    # Why: SankeyMatic is the industry standard for high-quality static diagram generation.
    print("Generating SankeyMatic string...")
    all_flows["SankeyMatic"] = all_flows.apply(
        lambda row: f"{row['label_source']} [{row[volume_col]:.1f}] {row['label_target']} {row['color_hex']}",
        axis=1
    )
    output_txt = Path(__file__).parent / "sankey_output.txt"
    with open(output_txt, "w") as f:
        f.write("\n".join(all_flows["SankeyMatic"].tolist()))
    
    # Line 176-196: Generate interactive Plotly HTML diagram.
    # Why: Plotly allows the user to hover and click to explore complex relationships locally.
    print("Generating Plotly Sankey diagram...")
    try:
        import plotly.graph_objects as go
        all_labels = sorted(list(set(all_flows["label_source"]).union(set(all_flows["label_target"]))))
        label_to_idx = {label: i for i, label in enumerate(all_labels)}
        # Helper to convert hex to RGBA string for Plotly opacity support
        def hex_to_rgba(hex_color, opacity=0.65):
            rgb = mcolors.to_rgb(hex_color)
            return f"rgba({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)}, {opacity})"

        fig = go.Figure(data=[go.Sankey(
            node = dict(pad = 15, thickness = 20, line = dict(color = "black", width = 0.5), label = all_labels),
            link = dict(
                source = all_flows["label_source"].map(label_to_idx).tolist(),
                target = all_flows["label_target"].map(label_to_idx).tolist(),
                value = all_flows[volume_col].tolist(),
                color = [hex_to_rgba(c, 0.65) for c in all_flows["color_hex"]]
            )
        )])
        fig.update_layout(
            title_text=f"Lithium Supply Chain - {DEFAULT_YEAR} (Aggregated by {AGGREGATE_BY.capitalize()})<br><sub>{stats_str}</sub>",
            font_size=10
        )
        output_html = Path(__file__).parent / "sankey_diagram.html"
        fig.write_html(str(output_html))
        print(f"Success! Sankey HTML saved to: {output_html}")
    except ImportError:
        print("Warning: 'plotly' module not found.")

if __name__ == "__main__":
    sankey_gen()
