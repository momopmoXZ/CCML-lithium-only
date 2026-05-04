import pandas as pd
import numpy as np
import sys
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to sys.path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from locking_sankey.utils import load_local_csv, pull_local_excel, FILE_PATHS, DEFAULT_YEAR
from locking_sankey.graph_assembly import graph_assembly

def recreate_global_sankey(year="2023"):
    """
    Recreates the global lithium supply chain Sankey diagram with:
    - Material Type aggregation ("one flow being one thing")
    - Visible 'kt' tags on flows
    - Stage-based tab10 coloring
    - Output to 'new_figures/'
    """
    print(f"--- Recreating Global Sankey Diagram | Year: {year} ---")
    
    # Setup Output Directory
    output_dir = Path("new_figures")
    output_dir.mkdir(exist_ok=True)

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
    LCE_TO_LI = 0.187883 # Ratio of Li to Li2CO3 (13.88 / 73.89)
    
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

    # If 'stage_src' or 'material_src' are still missing due to no collision (no 'type' in edges),
    # handle both cases.
    if "material_src" not in enriched.columns and "type_src_meta" not in enriched.columns:
        if "type" in enriched.columns:
            enriched = enriched.rename(columns={"type": "material_src"})
    if "stage_src" not in enriched.columns:
        if "stage" in enriched.columns:
            enriched = enriched.rename(columns={"stage": "stage_src"})

    # 4. Filter and Rename specialized nodes
    # 'Stock' and 'Battery Stock' are conceptually 'Losses' in the final diagram
    # Normalize 4V/5V first
    cat_mask_src = enriched["material_src"].str.contains("v Ni", case=False, na=False)
    enriched.loc[cat_mask_src, "material_src"] = "4V Ni or Mn Based"
    cat_mask_tgt = enriched["material_tgt"].str.contains("v Ni", case=False, na=False)
    enriched.loc[cat_mask_tgt, "material_tgt"] = "4V Ni or Mn Based"

    # 5. Filter out Stock/Losses and Circular Flows
    # Drop all flows involving Stock or Losses to focus solely on primary value chain
    # Also drop circular flows (Same stage and same material type)
    drop_mask = (
        enriched["material_src"].str.contains("Stock|Losses", case=False, na=False) |
        enriched["material_tgt"].str.contains("Stock|Losses", case=False, na=False) |
        (enriched["stage_src"].isin(["stock", "losses"])) |
        (enriched["stage_tgt"].isin(["stock", "losses"])) |
        ((enriched["stage_src"] == enriched["stage_tgt"]) & (enriched["material_src"] == enriched["material_tgt"]))
    )
    enriched = enriched[~drop_mask].copy()

    agg_flows = enriched.groupby([
        "stage_src", "material_src", "stage_tgt", "material_tgt"
    ])[volume_col].sum().reset_index()
    
    # 6. Node Labeling and Throughput calculation
    # We remove the [M], [P] etc. prefixes.
    # We also calculate the total kt throughput for each unique node.
    
    # Calculate throughput (Max of incoming vs outgoing to handle start/end nodes)
    src_vols = agg_flows.groupby(["stage_src", "material_src"])[volume_col].sum()
    tgt_vols = agg_flows.groupby(["stage_tgt", "material_tgt"])[volume_col].sum()
    
    # Merge them into a single node stats dictionary
    all_nodes_set = set(zip(agg_flows["stage_src"], agg_flows["material_src"])).union(
                    set(zip(agg_flows["stage_tgt"], agg_flows["material_tgt"])))
    
    node_labels = {}
    node_vols_kt = {}
    
    for stage, mat in all_nodes_set:
        vol = max(src_vols.get((stage, mat), 0), tgt_vols.get((stage, mat), 0))
        vol_kt = vol / 1000.0
        node_vols_kt[(stage, mat)] = vol_kt
        # The user wants nodes to show "Name\nXXXX.Xkt Li"
        node_labels[(stage, mat)] = f"{mat}<br>{vol_kt:,.1f} kt Li"

    # 7. Define Custom Color Hierarchy (Transition Based)
    def get_flow_color(row):
        src = row["stage_src"]
        tgt = row["stage_tgt"]
        m_tgt = str(row["material_tgt"]).lower()
        
        # M -> P (Mining to Processing) -> Green
        if src == "mining" and tgt == "processing":
            if "carbonate" in m_tgt: return "#228B22" # Forest Green
            if "hydroxide" in m_tgt: return "#32CD32" # Lime Green
            return "#2CA02C" # Base Green
            
        # P -> C (Processing to Cathode) -> Blue
        if src == "processing" and tgt == "cathode":
            return "#1F77B4" # Steel Blue
            
        # C -> B (Cathode to Battery) -> Purple
        if src == "cathode" and tgt == "battery":
            return "#9467BD" # Muted Purple
        
        # P -> P (Reprocessing Carbonate to Hydroxide) -> Teal
        if src == "processing" and tgt == "processing":
            return "#008080" # Teal
        
        # B -> E (Battery to End Use) -> Light Red
        if src == "battery" and tgt == "end_use":
            return "#FF7F7F" # Light Red
        
        # Fallbacks for other transitions involving these stages
        if tgt == "processing": return "#90EE90" # Light Green
        if tgt == "cathode": return "#ADD8E6" # Light Blue
        if tgt == "battery": return "#D8BFD8" # Thistle
        if tgt == "end_use": return "#FFA07A" # Light Salmon
            
        return "#D3D3D3" # Default gray

    def hex_to_rgba(hex_color, opacity=0.45):
        rgb = mcolors.to_rgb(hex_color)
        return f"rgba({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)}, {opacity})"

    # 8. Formatting for Output
    agg_flows["label_src"] = agg_flows.apply(lambda r: node_labels[(r['stage_src'], r['material_src'])], axis=1)
    agg_flows["label_tgt"] = agg_flows.apply(lambda r: node_labels[(r['stage_tgt'], r['material_tgt'])], axis=1)
    agg_flows["vol_kt"] = agg_flows[volume_col] / 1000.0
    agg_flows["color_hex"] = agg_flows.apply(get_flow_color, axis=1)
    
    def get_matic_string(row):
        # SankeyMatic uses ":" for color and doesn't natively support multi-line node labels with <br> 
        # so we normalize the label for the text export to be "Name" but keep the flow volume.
        clean_src = str(row['material_src']).strip()
        clean_tgt = str(row['material_tgt']).strip()
        return f"{clean_src} [{row[volume_col]:.0f}] {clean_tgt} {row['color_hex']}"

    agg_flows["SankeyMatic"] = agg_flows.apply(get_matic_string, axis=1)

    # Write Outputs
    output_txt = output_dir / f"global_sankey_{year}_matic.txt"
    # Note: SankeyMatic doesn't show <br> but we include kt in the flow volume.
    # We add label setting specifically.
    with open(output_txt, "w") as f:
        # Add SankeyMatic settings for white background boxes
        f.write("# SankeyMatic Settings\n")
        f.write("labelpos: r\n") # Labels on right
        f.write("labelbg: #FFFFFF\n") # White box behind labels
        f.write("node_color: #BDC3C7\n") # Light Gray nodes
        f.write("\n".join(agg_flows["SankeyMatic"].tolist()))
    print(f"SankeyMatic text saved to: {output_txt}")

    # 9. Plotly Interactive Diagram
    try:
        import plotly.graph_objects as go
        all_labels = sorted(list(set(agg_flows["label_src"]).union(set(agg_flows["label_tgt"]))))
        label_to_idx = {label: i for i, label in enumerate(all_labels)}
        
        link_colors = [hex_to_rgba(c, 0.5) for c in agg_flows["color_hex"]]
        
        # Node colors: Fixed to Gray per user requirement ("only the flows between them should be coloured")
        node_colors = ["#808080"] * len(all_labels)

        hover_texts = [
            f"From: {row['label_src']}<br>To: {row['label_tgt']}<br>Volume: {row['vol_kt']:.2f} kt LCE" 
            for _, row in agg_flows.iterrows()
        ]

        fig = go.Figure(data=[go.Sankey(
            node = dict(pad = 15, thickness = 20, line = dict(color = "black", width = 0.5), label = all_labels, color = node_colors),
            link = dict(
                source = agg_flows["label_src"].map(label_to_idx).tolist(),
                target = agg_flows["label_tgt"].map(label_to_idx).tolist(),
                value = agg_flows[volume_col].tolist(),
                color = link_colors,
                customdata=hover_texts,
                hovertemplate="%{customdata}<extra></extra>"
            )
        )])
        
        fig.update_layout(
            title_text=f"Global Lithium Supply Chain - {year} (Total: {agg_flows[agg_flows['stage_src']=='mining'][volume_col].sum()/1000.0:,.1f} kt LCE)",
            font_size=10, paper_bgcolor="white"
        )
        
        output_html = output_dir / f"global_sankey_{year}.html"
        fig.write_html(str(output_html))
        print(f"Interactive HTML saved to: {output_html}")
    except Exception as e:
        print(f"Warning: error during Plotly generation: {e}")

    # Export specific manuscript claims
    export_graph_1_claims(enriched, agg_flows, volume_col, year)


def export_graph_1_claims(enriched, agg_flows, volume_col, year):
    output_path = Path("new_figures/claims_export/graph_1_claims.txt")
    output_path.parent.mkdir(exist_ok=True)
    
    with open(output_path, "w") as f:
        f.write(f"GRAPH: 1 — global lithium flow Sankey\n\n")
        
        # 1. Total Mined
        total_mined = agg_flows[agg_flows['stage_src'] == 'mining'][volume_col].sum()
        f.write(f"CLAIM: In 2023, total lithium mined.\n")
        f.write(f"* value 1: {total_mined / 1000.0:.2f} kt Li\n\n")
        
        # 2. Total End-Use
        total_end_use = agg_flows[agg_flows['stage_tgt'] == 'end_use'][volume_col].sum()
        f.write(f"CLAIM: In 2023, total lithium incorporated into end-use products.\n")
        f.write(f"* value 1: {total_end_use / 1000.0:.2f} kt Li\n\n")
        
        # 3. Share Incorporated
        share_inc = total_end_use / total_mined if total_mined > 0 else 0
        f.write(f"CLAIM: Share incorporated into end-use products.\n")
        f.write(f"* value 1: {total_end_use / 1000.0:.2f} kt Li (numerator)\n")
        f.write(f"* value 2: {total_mined / 1000.0:.2f} kt Li (denominator)\n")
        f.write(f"* value 3: {share_inc * 100:.1f}%\n\n")
        
        # 4. Share Not Incorporated
        f.write(f"CLAIM: Share not incorporated into end-use products.\n")
        f.write(f"* value 1: {(total_mined - total_end_use) / 1000.0:.2f} kt Li (lost/stock/unaccounted)\n")
        f.write(f"* value 2: {total_mined / 1000.0:.2f} kt Li (denominator)\n")
        f.write(f"* value 3: {(1 - share_inc) * 100:.1f}%\n\n")
        
        # 5. Prismatic batteries
        batt_flows = agg_flows[agg_flows['stage_tgt'] == 'battery']
        total_batt = batt_flows[volume_col].sum()
        prismatic_vol = batt_flows[batt_flows['material_tgt'].str.contains('Prismatic', case=False, na=False)][volume_col].sum()
        f.write(f"CLAIM: Prismatic batteries dominate the battery stage with 60% of manufactured batteries.\n")
        f.write(f"* prismatic amount: {prismatic_vol / 1000.0:.2f} kt Li\n")
        f.write(f"* total battery amount: {total_batt / 1000.0:.2f} kt Li\n")
        f.write(f"* prismatic share: {prismatic_vol / total_batt * 100 if total_batt > 0 else 0:.1f}%\n\n")
        
        # 6. EVs
        eu_flows = agg_flows[agg_flows['stage_tgt'] == 'end_use']
        total_eu = eu_flows[volume_col].sum()
        ev_vol = eu_flows[eu_flows['material_tgt'] == 'EV'][volume_col].sum()
        f.write(f"CLAIM: EVs dominate end-use demand with a 79% share of end-uses.\n")
        f.write(f"* EV amount: {ev_vol / 1000.0:.2f} kt Li\n")
        f.write(f"* total end-use amount: {total_eu / 1000.0:.2f} kt Li\n")
        f.write(f"* EV share: {ev_vol / total_eu * 100 if total_eu > 0 else 0:.1f}%\n\n")
        
        # 7. LFP
        cath_flows = agg_flows[agg_flows['stage_tgt'] == 'cathode']
        total_cath = cath_flows[volume_col].sum()
        lfp_vol = cath_flows[cath_flows['material_tgt'] == 'LFP'][volume_col].sum()
        f.write(f"CLAIM: LFP cathodes represent 33% of cathode production.\n")
        f.write(f"* LFP amount: {lfp_vol / 1000.0:.2f} kt Li\n")
        f.write(f"* total cathode amount: {total_cath / 1000.0:.2f} kt Li\n")
        f.write(f"* LFP share: {lfp_vol / total_cath * 100 if total_cath > 0 else 0:.1f}%\n\n")
        
        # 8. NCM
        ncm_total = cath_flows[cath_flows['material_tgt'].str.contains('NCM', case=False, na=False)][volume_col].sum()
        f.write(f"CLAIM: NCM cathodes of all nickel contents represent 39%, mainly mid- and high-nickel.\n")
        f.write(f"* total NCM amount: {ncm_total / 1000.0:.2f} kt Li\n")
        f.write(f"* total cathode amount: {total_cath / 1000.0:.2f} kt Li\n")
        f.write(f"* NCM share: {ncm_total / total_cath * 100 if total_cath > 0 else 0:.1f}%\n")
        # NCM breakdowns
        for variant in ['Low', 'Mid', 'High']:
            v_vol = cath_flows[cath_flows['material_tgt'].str.contains(f'NCM {variant}', case=False, na=False)][volume_col].sum()
            f.write(f"* {variant}-nickel NCM amount: {v_vol / 1000.0:.3f} kt Li\n")
        f.write("\n")
        
        # 9. Spodumene and Brine
        min_flows = agg_flows[agg_flows['stage_src'] == 'mining']
        spod_vol = min_flows[min_flows['material_src'] == 'Spodumene'][volume_col].sum()
        brine_vol = min_flows[min_flows['material_src'] == 'Brine'][volume_col].sum()
        f.write(f"CLAIM: Spodumene and brine represent 47% and 43% of mined lithium mass.\n")
        f.write(f"* spodumene amount: {spod_vol / 1000.0:.2f} kt Li\n")
        f.write(f"* brine amount: {brine_vol / 1000.0:.2f} kt Li\n")
        f.write(f"* total mined amount: {total_mined / 1000.0:.2f} kt Li\n")
        f.write(f"* spodumene share: {spod_vol / total_mined * 100 if total_mined > 0 else 0:.1f}%\n")
        f.write(f"* brine share: {brine_vol / total_mined * 100 if total_mined > 0 else 0:.1f}%\n\n")
        
        # 10. Origin Australia/Chile
        # Need enriched for country info
        origin_m_flows = enriched[enriched['stage_src'] == 'mining']
        aus_spod = origin_m_flows[(origin_m_flows['country_src'] == 'AUS') & (origin_m_flows['material_src'] == 'Spodumene')][volume_col].sum()
        chl_brine = origin_m_flows[(origin_m_flows['country_src'] == 'CHL') & (origin_m_flows['material_src'] == 'Brine')][volume_col].sum()
        f.write(f"CLAIM: These upstream sources largely originate in Australia and Chile respectively.\n")
        f.write(f"* Australia contribution to spodumene: {aus_spod / 1000.0:.2f} kt Li (of {spod_vol / 1000.0:.2f} kt total, {aus_spod / spod_vol * 100 if spod_vol > 0 else 0:.1f}%)\n")
        f.write(f"* Chile contribution to brine: {chl_brine / 1000.0:.2f} kt Li (of {brine_vol / 1000.0:.2f} kt total, {chl_brine / brine_vol * 100 if brine_vol > 0 else 0:.1f}%)\n")


if __name__ == "__main__":
    year = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_YEAR
    recreate_global_sankey(year=year)



