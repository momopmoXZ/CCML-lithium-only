import pandas as pd
import numpy as np
import sys
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to sys.path
# Script is in new_figures/stage_grouped_sankey/
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from locking_sankey.utils import load_local_csv, DEFAULT_YEAR

# Standardized Color Map
USER_COLOR_MAP = {
    'ARG': '#4C8CC0', 'AUS': '#BCCFEC', 'BOL': '#F7912C', 'BRA': '#FAC58A',
    'CAN': '#5CAE47', 'CHL': '#AFE499', 'CHN': '#D34647', 'DEU': '#F32CFF',
    'GBR': '#F8A7A6', 'JPN': '#A17FC8', 'KOR': '#996F66', 'NAM': '#CAABA4',
    'NGA': '#E08BCC', 'POL': '#FCDC0C', 'PRT': '#F3C1D9', 'RUS': '#929292',
    'RWA': '#CFCFCF', 'TWN': '#3E9393', 'USA': '#C6C63C', 'VNM': '#622896',
    'ZAF': '#E0E09C', 'ZWE': '#58C8D6', 'Global': '#cccccc'
}

STAGE_X_POS = {
    'mining': 0.05,
    'processing': 0.35,
    'cathode': 0.65,
    'battery': 0.95,
    'stock': 0.1,
    'losses': 0.95,
    'end_use': 1.0,
    'Unknown': 0.5
}

def generate_stage_sankey(year="2023"):
    print(f"--- Generating Stage-Grouped Global Sankey | Year: {year} ---")
    
    # 1. Load Data
    nodes = load_local_csv("benchmark_nodes.csv")
    edges = load_local_csv("benchmark_edges.csv")
    
    if nodes is None or edges is None:
        print("Error: benchmark data missing.")
        return

    # 2. Standardize
    if "source" not in edges.columns: edges = edges.rename(columns={"source_ids": "source"})
    if "target" not in edges.columns: edges = edges.rename(columns={"target_ids": "target"})
    
    volume_col = year if year in edges.columns else "flow_volume"
    LCE_TO_LI = 0.187883
    CONV_BASE = {
        'brine': 0.187883, 'spodumene': 0.187883, 'mica': 0.187883, 'pegmatite': 0.187883,
        'lithium carbonate': 0.187883, 'lithium hydroxide': 0.165, 'lithium chloride': 0.187883, 'lithium sulfate': 0.187883,
        'ncm mid nickel': 0.07, 'lfp': 0.044, 'nca': 0.07, 'ncm high nickel': 0.07,
        'lco': 0.07, 'ncm low nickel': 0.07, '5v mn based': 0.07, '4v ni or mn based': 0.07,
        'lmfp': 0.044, 'na ion': 0.01
    }

    # 3. Join Metadata
    node_meta = nodes[["node_id", "stage", "type", "country"]].copy()
    node_meta["stage"] = node_meta["stage"].fillna("Unknown").str.lower()
    node_meta["material"] = node_meta["type"].fillna("Unknown")
    node_meta["country"] = node_meta["country"].fillna("Unknown")

    enriched = edges.merge(node_meta, left_on="source", right_on="node_id")
    enriched = enriched.rename(columns={"stage": "stage_src", "material": "material_src", "country": "country_src"}).drop(columns="node_id")
    
    enriched = enriched.merge(node_meta, left_on="target", right_on="node_id")
    enriched = enriched.rename(columns={"stage": "stage_tgt", "material": "material_tgt", "country": "country_tgt"}).drop(columns="node_id")

    # 4. Convert to Li units
    def get_li_vol(row):
        vol = row[volume_col]
        mat = str(row["material_src"]).lower()
        conv = CONV_BASE.get(mat, 0.187883)
        return vol * conv

    enriched["vol_li"] = enriched.apply(get_li_vol, axis=1)

    # Filter out loops and losses/stock (we will aggregate them)
    # Actually, keep them but we will use the aggregated view.
    
    # 5. Mass Balance Injection (Optional but recommended for consistency)
    # We aggregate flows to check balance at stage level
    agg_flows = enriched.groupby([
        "stage_src", "material_src", "stage_tgt", "material_tgt", "country_src"
    ])["vol_li"].sum().reset_index()

    # Carbonate Balance (Processing)
    processing_carb_in = agg_flows[
        (agg_flows["stage_tgt"] == "processing") & 
        (agg_flows["material_tgt"].str.contains("Carbonate", case=False))
    ]["vol_li"].sum()
    processing_carb_out = agg_flows[
        (agg_flows["stage_src"] == "processing") & 
        (agg_flows["material_src"].str.contains("Carbonate", case=False))
    ]["vol_li"].sum()

    carb_diff = processing_carb_out - processing_carb_in
    if abs(carb_diff) > 100:
        is_draw = carb_diff > 0
        new_row = {
            "stage_src": "stock" if is_draw else "processing",
            "material_src": "Carbonate Stock Draw" if is_draw else "Lithium Carbonate",
            "stage_tgt": "processing" if is_draw else "losses",
            "material_tgt": "Lithium Carbonate" if is_draw else "Carbonate Losses & Stock",
            "country_src": "Global",
            "vol_li": abs(carb_diff)
        }
        agg_flows = pd.concat([agg_flows, pd.DataFrame([new_row])], ignore_index=True)

    # 6. Define Nodes and Layout
    all_node_keys = set(zip(agg_flows["stage_src"], agg_flows["material_src"])).union(
                     set(zip(agg_flows["stage_tgt"], agg_flows["material_tgt"])))
    
    # Sort nodes to have a deterministic order
    sorted_nodes = sorted(list(all_node_keys), key=lambda x: (STAGE_X_POS.get(x[0], 0.5), x[1]))
    node_to_idx = {node: i for i, node in enumerate(sorted_nodes)}
    
    labels = []
    x_pos = []
    y_pos = [] # We'll let plotly calculate y if we don't provide it, or we can try to spread them.
    
    for stage, mat in sorted_nodes:
        # Calculate throughput for label
        vol_in = agg_flows[(agg_flows["stage_tgt"] == stage) & (agg_flows["material_tgt"] == mat)]["vol_li"].sum()
        vol_out = agg_flows[(agg_flows["stage_src"] == stage) & (agg_flows["material_src"] == mat)]["vol_li"].sum()
        vol_max = max(vol_in, vol_out) / 1000.0
        labels.append(f"<b>{mat}</b><br>{vol_max:.1f} kt Li")
        x_pos.append(STAGE_X_POS.get(stage, 0.5))

    # 7. Colors
    def hex_to_rgba(hex_color, opacity=0.5):
        rgb = mcolors.to_rgb(hex_color)
        return f"rgba({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)}, {opacity})"

    link_colors = []
    for _, row in agg_flows.iterrows():
        c = row["country_src"]
        color = USER_COLOR_MAP.get(c, "#cccccc")
        link_colors.append(hex_to_rgba(color, 0.5))

    # 8. Generation
    try:
        import plotly.graph_objects as go
        fig = go.Figure(data=[go.Sankey(
            node=dict(
                pad=20,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=labels,
                x=x_pos, # Manual X positioning groups by stage
                color="lightgray"
            ),
            link=dict(
                source=[node_to_idx[(s, m)] for s, m in zip(agg_flows["stage_src"], agg_flows["material_src"])],
                target=[node_to_idx[(s, m)] for s, m in zip(agg_flows["stage_tgt"], agg_flows["material_tgt"])],
                value=agg_flows["vol_li"],
                color=link_colors,
                hovertemplate="From: %{source.label}<br>To: %{target.label}<br>Country of Origin: %{customdata}<br>Value: %{value:,.0f} t Li<extra></extra>",
                customdata=agg_flows["country_src"]
            )
        )])
        
        fig.update_layout(
            title_text=f"Global Lithium Supply Chain - Stage Grouped & Country Colored ({year})",
            font=dict(size=12, color="black"),
            paper_bgcolor="white",
            height=1000
        )
        
        output_path = Path(__file__).parent / "global_sankey_stage_country.html"
        fig.write_html(str(output_path))
        print(f"Success! Global Sankey saved to: {output_path}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    generate_stage_sankey()
