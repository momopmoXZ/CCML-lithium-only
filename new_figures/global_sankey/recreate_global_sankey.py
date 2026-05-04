import pandas as pd
import numpy as np
import sys
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to sys.path
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from locking_sankey.utils import load_local_csv, pull_local_excel, FILE_PATHS, DEFAULT_YEAR
from locking_sankey.graph_assembly import graph_assembly

# Output goes to the same folder as this script (new_figures/global_sankey/)
OUTPUT_DIR = Path(__file__).parent

def recreate_global_sankey(year="2023"):
    """
    Recreates the global lithium supply chain Sankey diagram with:
    - Material Type aggregation ("one flow being one thing")
    - Visible 'kt' tags on flows
    - Stage-based tab10 coloring
    - Output to 'new_figures/global_sankey/'
    """
    print(f"--- Recreating Global Sankey Diagram | Year: {year} ---")

    # 1. Load Data
    nodes = load_local_csv("benchmark_nodes.csv")
    edges = load_local_csv("benchmark_edges.csv")

    if nodes is None or edges is None:
        print("Running full graph assembly first...")
        graph_assembly(year=year)
        nodes = load_local_csv("benchmark_nodes.csv")
        edges = load_local_csv("benchmark_edges.csv")

    if edges is None or edges.empty:
        print("Error: No edges found. Visualization cancelled.")
        return

    # 2. Standardize Units & Columns
    if "source" not in edges.columns: edges = edges.rename(columns={"source_ids": "source"})
    if "target" not in edges.columns: edges = edges.rename(columns={"target_ids": "target"})
    edges["source"] = pd.to_numeric(edges["source"], errors='coerce')
    edges["target"] = pd.to_numeric(edges["target"], errors='coerce')

    volume_col = year if year in edges.columns else "flow_volume"
    LCE_TO_LI = 0.187883  # Ratio of Li to Li2CO3 (13.88 / 73.89)

    # 3. Enrich with Node Metadata
    node_meta = nodes[["node_id", "stage", "type", "country", "company"]].copy()

    # Apply Li conversion to the underlying edges before enrichment
    edges[volume_col] = edges[volume_col] * LCE_TO_LI
    enriched = edges.merge(
        node_meta, left_on="source", right_on="node_id", suffixes=('', '_src_meta')
    ).rename(columns={
        "stage": "stage_src", "type_src_meta": "material_src",
        "country": "country_src", "company": "company_src"
    }).drop(columns="node_id")

    # Target enrichment
    enriched = enriched.merge(
        node_meta, left_on="target", right_on="node_id", suffixes=('', '_tgt_meta')
    ).rename(columns={
        "stage": "stage_tgt", "type_tgt_meta": "material_tgt",
        "country": "country_tgt", "company": "company_tgt"
    }).drop(columns="node_id")

    if "material_src" not in enriched.columns and "type_src_meta" not in enriched.columns:
        if "type" in enriched.columns:
            enriched = enriched.rename(columns={"type": "material_src"})
    if "stage_src" not in enriched.columns:
        if "stage" in enriched.columns:
            enriched = enriched.rename(columns={"stage": "stage_src"})

    # 4. Normalize 4V/5V cathode types
    cat_mask_src = enriched["material_src"].str.contains("v Ni", case=False, na=False)
    enriched.loc[cat_mask_src, "material_src"] = "4V Ni or Mn Based"
    cat_mask_tgt = enriched["material_tgt"].str.contains("v Ni", case=False, na=False)
    enriched.loc[cat_mask_tgt, "material_tgt"] = "4V Ni or Mn Based"

    # 5. Filter out Losses/Stock and Circular Flows (INITIAL CLEANUP)
    # We drop the existing generic losses to calculate our own definitive Carbonate losses
    drop_mask = (
        enriched["material_src"].str.contains("Stock|Losses|S/U/L", case=False, na=False) |
        enriched["material_tgt"].str.contains("Stock|Losses|S/U/L", case=False, na=False) |
        (enriched["stage_src"].isin(["stock", "losses"])) |
        (enriched["stage_tgt"].isin(["stock", "losses"])) |
        (enriched["source"] == enriched["target"]) |
        ((enriched["stage_src"] == enriched["stage_tgt"]) & (enriched["material_src"] == enriched["material_tgt"]))
    )
    enriched = enriched[~drop_mask].copy()

    agg_flows = enriched.groupby([
        "stage_src", "material_src", "stage_tgt", "material_tgt"
    ])[volume_col].sum().reset_index()

    # --- CARBONATE & CATHODE MASS BALANCE INJECTION ---
    # Goal: Account for missing flow OF CARBONATE and CATHODE stages.
    
    # 1. Carbonate Balance (Processing)
    processing_carb_in = agg_flows[
        (agg_flows["stage_tgt"] == "processing") & 
        (agg_flows["material_tgt"].str.contains("Carbonate", case=False))
    ][volume_col].sum()
    processing_carb_out = agg_flows[
        (agg_flows["stage_src"] == "processing") & 
        (agg_flows["material_src"].str.contains("Carbonate", case=False))
    ][volume_col].sum()
    carb_diff = processing_carb_out - processing_carb_in # Positive if draw (out > in)
    if abs(carb_diff) > 100:
        if carb_diff > 0:
            print(f"Injecting Carbonate S/U/L Draw: {carb_diff/1000.0:.2f} kt Li on LEFT")
            new_row = {
                "stage_src": "stock",
                "material_src": "Carbonate S/U/L",
                "stage_tgt": "processing",
                "material_tgt": "Lithium Carbonate",
                volume_col: carb_diff
            }
        else:
            print(f"Injecting Carbonate S/U/L Losses: {abs(carb_diff)/1000.0:.2f} kt Li on RIGHT")
            new_row = {
                "stage_src": "processing",
                "material_src": "Lithium Carbonate",
                "stage_tgt": "losses",
                "material_tgt": "Carbonate S/U/L",
                volume_col: abs(carb_diff)
            }
        agg_flows = pd.concat([agg_flows, pd.DataFrame([new_row])], ignore_index=True)

    # 1b. Hydroxide Balance (Processing)
    processing_hyd_in = agg_flows[
        (agg_flows["stage_tgt"] == "processing") & 
        (agg_flows["material_tgt"].str.contains("Hydroxide", case=False))
    ][volume_col].sum()
    processing_hyd_out = agg_flows[
        (agg_flows["stage_src"] == "processing") & 
        (agg_flows["material_src"].str.contains("Hydroxide", case=False))
    ][volume_col].sum()

    hyd_diff = processing_hyd_out - processing_hyd_in
    if abs(hyd_diff) > 100:
        if hyd_diff > 0:
            print(f"Injecting Lithium Hydroxide S/U/L Draw: {hyd_diff/1000.0:.2f} kt Li on LEFT")
            new_row = {
                "stage_src": "stock",
                "material_src": "Lithium Hydroxide S/U/L",
                "stage_tgt": "processing",
                "material_tgt": "Lithium Hydroxide",
                volume_col: hyd_diff
            }
        else:
            print(f"Injecting Lithium Hydroxide S/U/L Losses: {abs(hyd_diff)/1000.0:.2f} kt Li on RIGHT")
            new_row = {
                "stage_src": "processing",
                "material_src": "Lithium Hydroxide",
                "stage_tgt": "losses",
                "material_tgt": "Lithium Hydroxide S/U/L",
                volume_col: abs(hyd_diff)
            }
        agg_flows = pd.concat([agg_flows, pd.DataFrame([new_row])], ignore_index=True)

    # 2. Cathode Balance (Stage: 'cathode')
    cathode_nodes = set(agg_flows[agg_flows["stage_tgt"] == "cathode"]["material_tgt"]).union(
                    set(agg_flows[agg_flows["stage_src"] == "cathode"]["material_src"]))
    
    for mat in sorted(list(cathode_nodes)):
        c_in = agg_flows[(agg_flows["stage_tgt"] == "cathode") & (agg_flows["material_tgt"] == mat)][volume_col].sum()
        c_out = agg_flows[(agg_flows["stage_src"] == "cathode") & (agg_flows["material_src"] == mat)][volume_col].sum()
        c_diff = c_out - c_in # Positive if Draw (out > in), Negative if Loss (in > out)
        
        if abs(c_diff) > 100:
            if c_diff > 0:
                print(f"Injecting Cathode S/U/L Draw for {mat}: {c_diff/1000.0:.2f} kt Li on LEFT")
                new_row = {
                    "stage_src": "stock",
                    "material_src": "Cathode S/U/L",
                    "stage_tgt": "cathode",
                    "material_tgt": mat,
                    volume_col: c_diff
                }
            else:
                print(f"Injecting Cathode S/U/L Losses for {mat}: {abs(c_diff)/1000.0:.2f} kt Li on RIGHT")
                new_row = {
                    "stage_src": "cathode",
                    "material_src": mat,
                    "stage_tgt": "losses",
                    "material_tgt": "Cathode S/U/L",
                    volume_col: abs(c_diff)
                }
            agg_flows = pd.concat([agg_flows, pd.DataFrame([new_row])], ignore_index=True)

    # 3. Mining Balance (Stage: 'mining')
    mining_nodes = nodes[nodes["stage"] == "mining"].copy()
    for mat in mining_nodes["type"].unique():
        if "Stock" in str(mat) or "Loss" in str(mat) or pd.isna(mat): continue
        mat_prod_lce = mining_nodes[mining_nodes["type"] == mat][year].sum()
        mat_prod_li = mat_prod_lce * LCE_TO_LI
        mat_out_li = agg_flows[(agg_flows["stage_src"] == "mining") & (agg_flows["material_src"] == mat)][volume_col].sum()
        m_diff = mat_prod_li - mat_out_li
        
        if m_diff > 10: # Only draw visibly significant differences (e.g. >10 tonnes Li)
            print(f"Injecting Non-Battery Uses & Losses for {mat}: {m_diff/1000.0:.2f} kt Li on RIGHT")
            new_row = {
                "stage_src": "mining",
                "material_src": mat,
                "stage_tgt": "losses",
                "material_tgt": "Non-Battery Uses & Losses",
                volume_col: m_diff
            }
            agg_flows = pd.concat([agg_flows, pd.DataFrame([new_row])], ignore_index=True)

    # 6. Node Labeling with kt Li throughput
    src_vols = agg_flows.groupby(["stage_src", "material_src"])[volume_col].sum()
    tgt_vols = agg_flows.groupby(["stage_tgt", "material_tgt"])[volume_col].sum()

    all_nodes_set = set(zip(agg_flows["stage_src"], agg_flows["material_src"])).union(
                    set(zip(agg_flows["stage_tgt"], agg_flows["material_tgt"])))

    node_labels = {}
    node_vols_kt = {}

    for stage, mat in all_nodes_set:
        vol = max(src_vols.get((stage, mat), 0), tgt_vols.get((stage, mat), 0))
        vol_kt = vol / 1000.0
        node_vols_kt[(stage, mat)] = vol_kt
        # Use simple text for maximum parity, 2x font handled in layout
        node_labels[(stage, mat)] = f"<b>{mat}</b><br>{vol_kt:,.1f} kt Li"

    # 7. Custom Color Scheme (Transition-Based)
    def get_flow_color(row):
        src = row["stage_src"]
        tgt = row["stage_tgt"]
        m_src = str(row["material_src"])
        m_tgt = str(row["material_tgt"])

        # Mining -> processing
        if src == "mining" and tgt == "processing":
            return "#9FCBF3"   # pale blue

        # Processing internals
        if src == "processing" and tgt == "processing":
            if "Hydroxide" in m_src or "Hydroxide" in m_tgt:
                return "#93E38A"   # bright green
            return "#91B88A"       # muted carbonate green

        # Processing -> cathode
        if src == "processing" and tgt == "cathode":
            if "Hydroxide" in m_src:
                return "#93E38A"
            return "#91B88A"

        # Cathode -> battery
        if src == "cathode" and tgt == "battery":
            return "#B99AD9"

        # Battery -> losses
        if src == "battery" and tgt == "losses":
            return "#F1B6E8"

        # Battery -> end use
        if src == "battery" and tgt == "end_use":
            return "#E9A4DD"

        # End-use stock if present
        if tgt == "end_use":
            return "#E9A4DD"

        # Stock and Losses (Gray) - Highest priority for balanced flows
        if any(kw in m_src or kw in m_tgt for kw in ["Stock", "Losses"]):
            return "#A9A9A9"

        # Generic stock fallback
        if src == "stock":
            return "#D9D9D9"

        # Fallbacks by target
        if tgt == "processing":
            return "#B7D8F5"
        if tgt == "cathode":
            return "#C7B0E3"
        if tgt == "battery":
            return "#E2D2F0"

        return "#D3D3D3"

    def hex_to_rgba(hex_color, opacity=0.45):
        rgb = mcolors.to_rgb(hex_color)
        return f"rgba({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)}, {opacity})"

    # 8. Build Labels and Colors
    agg_flows["src_key"] = list(zip(agg_flows["stage_src"], agg_flows["material_src"]))
    agg_flows["tgt_key"] = list(zip(agg_flows["stage_tgt"], agg_flows["material_tgt"]))
    
    # Use direct list comprehension for maximum reliability
    agg_flows["label_src"] = [node_labels.get(k, f"ERR:{k}") for k in agg_flows["src_key"]]
    agg_flows["label_tgt"] = [node_labels.get(k, f"ERR:{k}") for k in agg_flows["tgt_key"]]
    
    if any(l.startswith("ERR:") for l in agg_flows["label_src"]):
        print("Warning: Some src_key mapping failed!")
    
    agg_flows["vol_kt"] = agg_flows[volume_col].astype(float) / 1000.0
    agg_flows["color_hex"] = agg_flows.apply(get_flow_color, axis=1)

    # 10. Plotly Interactive HTML
    try:
        import plotly.graph_objects as go
        all_keys = sorted(list(all_nodes_set), key=lambda k: (k[0], str(k[1])))
        key_to_idx = {k: i for i, k in enumerate(all_keys)}
        all_labels = [node_labels[k] for k in all_keys]
        node_colors = ["#9A9A9A"] * len(all_keys)

        hover_texts = [
            f"From: {row['label_src']}<br>To: {row['label_tgt']}<br>Volume: {row['vol_kt']:.2f} kt Li"
            for _, row in agg_flows.iterrows()
        ]

        fig = go.Figure(data=[go.Sankey(
            node=dict(
                pad=30,
                thickness=15,
                line=dict(color="black", width=0.5),
                label=all_labels,
                color=node_colors
            ),
            link=dict(
                source=[key_to_idx[k] for k in agg_flows["src_key"]],
                target=[key_to_idx[k] for k in agg_flows["tgt_key"]],
                value=agg_flows[volume_col].astype(float).tolist(),
                color=[hex_to_rgba(c, 0.55) for c in agg_flows["color_hex"]],
                customdata=hover_texts,
                hovertemplate="%{customdata}<extra></extra>"
            )
        )])
        fig.update_layout(
            title_text="",
            font=dict(size=13, color="black", family="Arial"),
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(l=5, r=5, t=5, b=5),
            autosize=True,
            minreducedwidth=250,
            minreducedheight=250
        )
        output_html = OUTPUT_DIR / f"global_sankey_{year}.html"
        if output_html.exists(): output_html.unlink()
        fig.write_html(str(output_html))
        print(f"Interactive HTML saved to: {output_html}")

    except Exception as e:
        print(f"Warning: error during Plotly generation: {e}")


if __name__ == "__main__":
    year = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_YEAR
    recreate_global_sankey(year=year)
