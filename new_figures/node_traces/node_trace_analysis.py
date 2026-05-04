import pandas as pd
import numpy as np
import sys
import os
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import plotly.graph_objects as go

# Standard projection root setup
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from locking_sankey.utils import load_local_csv, DEFAULT_YEAR, DEFAULT_COUNTRY_COLORS
def recursive_trace_back(edges, nodes, target_nodes, year):
    col_vol = year if year in edges.columns else "flow_volume"
    node_stages = nodes.set_index("node_id")["stage"]
    current_requirements = {}
    for nid in target_nodes["node_id"]:
        matched_in = edges[edges["target"] == nid][col_vol].sum()
        if matched_in > 0:
            current_requirements[nid] = matched_in
    collected_attributed_edges = []
    iteration = 0
    max_iterations = 15
    while iteration < max_iterations:
        iteration += 1
        targets_in_layer = [nid for nid, vol in current_requirements.items() if vol > 0.01 and node_stages.get(nid) != "mining"]
        if not targets_in_layer: break
        layer_edges = edges[edges["target"].isin(targets_in_layer)].copy()
        if layer_edges.empty: break
        next_requirements = {}
        for nid in targets_in_layer:
            req = current_requirements[nid]
            incoming = layer_edges[layer_edges["target"] == nid]
            total_incoming = incoming[col_vol].sum()
            if total_incoming > 0:
                scale = min(1.0, req / total_incoming)
                for idx, edge in incoming.iterrows():
                    scaled_vol = edge[col_vol] * scale
                    collected_attributed_edges.append({"source": edge["source"], "target": edge["target"], col_vol: scaled_vol})
                    src_id = edge["source"]
                    next_requirements[src_id] = next_requirements.get(src_id, 0) + scaled_vol
        current_requirements = next_requirements
    return pd.DataFrame(collected_attributed_edges)

def generate_node_trace(node_ids, year=DEFAULT_YEAR, output_name="node_trace_sankey.html", title_override=None):
    if isinstance(node_ids, (int, str)):
        node_ids = [int(node_ids)]
    nodes = load_local_csv("benchmark_nodes.csv")
    edges = load_local_csv("benchmark_edges.csv")
    if nodes is None or edges is None: return
    
    if "source" not in edges.columns: edges = edges.rename(columns={"source_ids": "source"})
    if "target" not in edges.columns: edges = edges.rename(columns={"target_ids": "target"})
    edges = edges[edges["source"] != edges["target"]]
    
    target_nodes = nodes[nodes["node_id"].isin(node_ids)]
    if target_nodes.empty: return

    volume_col = year if year in edges.columns else "flow_volume"
    trace_edges = recursive_trace_back(edges, nodes, target_nodes, year)
    if trace_edges.empty: return

    node_meta = nodes[["node_id", "stage", "type", "country", "company"]].copy()
    trace_enriched = trace_edges.merge(node_meta, left_on="source", right_on="node_id")
    trace_enriched = trace_enriched.rename(columns={"stage": "stage_source", "type": "type_source", "country": "country_source", "company": "company_src"}).drop(columns="node_id")
    trace_enriched = trace_enriched.merge(node_meta, left_on="target", right_on="node_id")
    trace_enriched = trace_enriched.rename(columns={"stage": "stage_target", "type": "type_target", "country": "country_target", "company": "company_tgt"}).drop(columns="node_id")

    # STAGE PREFIXES
    stage_prefix = {"mining": "[M]", "processing": "[P]", "cathode": "[C]", "battery": "[B]"}

    def determine_node_label(row, is_source=True):
        stage = row["stage_source"] if is_source else row["stage_target"]
        m_type = row["type_source"] if is_source else row["type_target"]
        company = row["company_src"] if is_source else row["company_tgt"]
        country = row["country_source"] if is_source else row["country_target"]
        
        prefix = stage_prefix.get(stage, "[?]")
        
        return f"{m_type}"

    trace_enriched["label_source"] = trace_enriched.apply(lambda r: determine_node_label(r, True), axis=1)
    trace_enriched["label_target"] = trace_enriched.apply(lambda r: determine_node_label(r, False), axis=1)

    # Aggregating for Edges (Preserving Source Country for color ribbons)
    agg_flows = trace_enriched.groupby(["label_source", "label_target", "country_source"])[volume_col].sum().reset_index()

    try:
        import plotly.graph_objects as go
        # Unique labels = Just the Chemical types
        all_labels = sorted(list(set(agg_flows["label_source"]).union(set(agg_flows["label_target"]))))
        label_to_idx = {label: i for i, label in enumerate(all_labels)}
        
        unique_countries = sorted(list(set(agg_flows["country_source"])))
        cmap = plt.get_cmap("tab20")
        country_colors = {c: DEFAULT_COUNTRY_COLORS.get(c, mcolors.to_hex(cmap(i % 20))) for i, c in enumerate(unique_countries)}
        
        def hex_to_rgba(hex_color, opacity=0.4):
            rgb = mcolors.to_rgb(hex_color)
            return f"rgba({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)}, {opacity})"

        fig = go.Figure(data=[go.Sankey(
            node = dict(pad = 30, thickness = 20, label = all_labels, color = "#cccccc"),
            link = dict(
                source = agg_flows["label_source"].map(label_to_idx).tolist(),
                target = agg_flows["label_target"].map(label_to_idx).tolist(),
                value = agg_flows[volume_col].tolist(),
                # These links go from the same source to the same target node, but have different colors
                color = [hex_to_rgba(country_colors.get(c, "#888888"), 0.5) for c in agg_flows["country_source"]]
            )
        )])
        title = title_override if title_override else f"Material Trace: {target_nodes['company'].iloc[0]} ({year})"
        fig.update_layout(title_text=title, font_size=24)
        output_path = Path(__file__).parent / output_name
        fig.write_html(str(output_path))
        print(f"Success! Saved to: {output_path}")
    except Exception as e: print(f"Error: {e}")
    return trace_enriched

def compute_focal_edges(trace_enriched: pd.DataFrame, volume_col: str) -> pd.DataFrame:
    """
    Focal edge = exact source->target facility pair in the traced upstream supply chain,
    ranked by summed attributed traced volume for the chosen downstream manufacturer.
    """
    return (
        trace_enriched.groupby(
            [
                "source", "target",
                "company_src", "company_tgt",
                "stage_source", "stage_target",
                "type_source", "type_target",
                "country_source", "country_target"
            ],
            dropna=False
        )[volume_col]
        .sum()
        .reset_index()
        .sort_values(volume_col, ascending=False)
    )

def compute_focal_nodes(trace_enriched: pd.DataFrame, volume_col: str) -> pd.DataFrame:
    # Focal node = exact upstream source facility in the traced upstream supply chain,
    # ranked by summed attributed traced volume for the chosen downstream manufacturer.
    return (
        trace_enriched.groupby(
            [
                "source",
                "company_src",
                "stage_source",
                "type_source",
                "country_source"
            ],
            dropna=False
        )[volume_col]
        .sum()
        .reset_index()
        .sort_values(volume_col, ascending=False)
    )

def compute_country_focal_node_summary(facility_focal_nodes: pd.DataFrame, volume_col: str) -> pd.DataFrame:
    """
    Derived country-level summary of facility-level focal nodes.
    """
    return (
        facility_focal_nodes.groupby(
            ["country_source"],
            dropna=False
        )[volume_col]
        .sum()
        .reset_index()
        .sort_values(volume_col, ascending=False)
    )

def export_graph_3_claims(trace_enriched, mfr_type, year):
    """
    Exports specific manuscript claims for Graph 3.
    mfr_type: 'CATL' or 'Envision'
    """
    output_path = project_root / "new_figures" / "claims_export" / "graph_3_claims.txt"
    output_path.parent.mkdir(exist_ok=True)
    
    # Append or create
    mode = "a" if output_path.exists() else "w"
    
    with open(output_path, mode) as f:
        f.write(f"GRAPH: 3 — UK vs China upstream tree ({mfr_type})\n\n")
        
        volume_col = year if year in trace_enriched.columns else "flow_volume"
        
        if mfr_type == 'CATL':
            # 1. Cathode internal to China
            cath_in = trace_enriched[trace_enriched['stage_target'] == 'cathode']
            total_cath = cath_in[volume_col].sum()
            internal_cath = cath_in[cath_in['country_source'] == 'CHN'][volume_col].sum()
            f.write(f"CLAIM: For the Chinese manufacturer, 95% of cathode flows are internal to China.\n")
            f.write(f"* internal-China cathode flow: {internal_cath:.2f}\n")
            f.write(f"* total cathode flow: {total_cath:.2f}\n")
            f.write(f"* share: {internal_cath / total_cath * 100 if total_cath > 0 else 0:.1f}%\n\n")
            
            # 2. Hydroxide internal to China
            hyd_in = trace_enriched[trace_enriched['type_target'] == 'Lithium Hydroxide']
            total_hyd = hyd_in[volume_col].sum()
            internal_hyd = hyd_in[hyd_in['country_source'] == 'CHN'][volume_col].sum()
            f.write(f"CLAIM: For the Chinese manufacturer, 99% of lithium hydroxide flows are internal to China.\n")
            f.write(f"* internal-China hydroxide flow: {internal_hyd:.2f}\n")
            f.write(f"* total hydroxide flow: {total_hyd:.2f}\n")
            f.write(f"* share: {internal_hyd / total_hyd * 100 if total_hyd > 0 else 0:.1f}%\n\n")
            
            # 3. Carbonate internal to China
            carb_in = trace_enriched[trace_enriched['type_target'] == 'Lithium Carbonate']
            total_carb = carb_in[volume_col].sum()
            internal_carb = carb_in[carb_in['country_source'] == 'CHN'][volume_col].sum()
            f.write(f"CLAIM: For the Chinese manufacturer, internal flows account for 65% of lithium carbonate flows.\n")
            f.write(f"* internal-China carbonate flow: {internal_carb:.2f}\n")
            f.write(f"* total carbonate flow: {total_carb:.2f}\n")
            f.write(f"* share: {internal_carb / total_carb * 100 if total_carb > 0 else 0:.1f}%\n\n")
            
            # 4. Mined materials internal to China
            min_in = trace_enriched[trace_enriched['stage_source'] == 'mining']
            total_min = min_in[volume_col].sum()
            internal_min = min_in[min_in['country_source'] == 'CHN'][volume_col].sum()
            f.write(f"CLAIM: For the Chinese manufacturer, internal flows account for 13% of raw mined materials.\n")
            f.write(f"* internal-China mined-material flow: {internal_min:.2f}\n")
            f.write(f"* total mined-material flow: {total_min:.2f}\n")
            f.write(f"* share: {internal_min / total_min * 100 if total_min > 0 else 0:.1f}%\n\n")
            
            # 5. Top 6 focal nodes outside China
            # Focal node = exact upstream source facility in the traced upstream supply chain,
            # ranked by summed attributed traced volume for the chosen downstream manufacturer.
            facility_focal_nodes = compute_focal_nodes(trace_enriched, volume_col)
            top_6 = facility_focal_nodes.head(6)
            outside_count = len(top_6[top_6['country_source'] != 'CHN'])
            f.write(f"CLAIM: Five of the top six focal nodes lie outside China.\n")
            f.write(f"* count outside China: {outside_count}\n")
            for _, row in top_6.iterrows():
                f.write(f"  - {row['company_src']} ({row['type_source']}) in {row['country_source']}: {row[volume_col]:.2f}\n")
            f.write("\n")

        elif mfr_type == 'Envision':
            # 6. No internal flows
            # UK manufacturer has no internal flows (Sunderland to Sunderland?)
            # Actually, check if any source country is GBR
            internal_flows = trace_enriched[trace_enriched['country_source'] == 'GBR'][volume_col].sum()
            f.write(f"CLAIM: The UK manufacturer has no internal flows of its own.\n")
            f.write(f"* UK internal-flow total: {internal_flows:.2f}\n\n")
            
            # 7. 1 out of 10 focal nodes in China
            facility_focal_nodes = compute_focal_nodes(trace_enriched, volume_col)
            top_10 = facility_focal_nodes.head(10)
            in_china = len(top_10[top_10['country_source'] == 'CHN'])
            f.write(f"CLAIM: Only 1 out of the 10 focal nodes in the UK battery manufacturer’s supply chain is in China.\n")
            f.write(f"* count in China: {in_china}\n")
            for _, row in top_10.iterrows():
                f.write(f"  - {row['company_src']} ({row['type_source']}) in {row['country_source']}: {row[volume_col]:.2f}\n")
            f.write("\n")
            
            # 8. Chinese hydroxide facility 9%
            total_batt_vol = trace_enriched[trace_enriched['stage_target'] == 'battery'][volume_col].sum()
            cn_hyd = trace_enriched[(trace_enriched['country_source'] == 'CHN') & (trace_enriched['type_source'] == 'Lithium Hydroxide')]
            # If there's one specific facility, we take the max one or sum if they are same
            cn_hyd_vol = cn_hyd.groupby('source')[volume_col].sum().max()
            f.write(f"CLAIM: That Chinese hydroxide facility is responsible for 9% of total lithium content for final battery production.\n")
            f.write(f"* facility contribution: {cn_hyd_vol:.2f}\n")
            f.write(f"* total: {total_batt_vol:.2f}\n")
            f.write(f"* share: {cn_hyd_vol / total_batt_vol * 100 if total_batt_vol > 0 else 0:.1f}%\n\n")
            
            # 9. 70% of UK focal nodes in Chile and Australia
            # Focal nodes = all unique sources in the top tier of exposure? Or just all sources in trace weighted?
            # User says "70% of UK focal nodes are in Chile and Australia"
            # We'll use the top 10 as the baseline for "focal nodes"
            top_10_countries = top_10['country_source'].value_counts()
            chl_aus_count = top_10_countries.get('CHL', 0) + top_10_countries.get('AUS', 0)
            f.write(f"CLAIM: 70% of UK focal nodes are in Chile and Australia.\n")
            f.write(f"* total focal nodes in top 10: 10\n")
            f.write(f"* count in CHL/AUS: {chl_aus_count}\n")
            f.write(f"* share: {chl_aus_count / 10 * 100:.1f}%\n\n")
            
            # 10. Three of top 10 focal edges internal to Chile
            # Focal edge = exact source->target facility pair in the traced upstream supply chain,
            # ranked by summed attributed traced volume for the chosen downstream manufacturer.
            facility_focal_edges = compute_focal_edges(trace_enriched, volume_col)
            top_10_edges = facility_focal_edges.head(10)

            # Country-level summary is derived from the facility-level focal edges
            country_focal_edge_summary = (
                facility_focal_edges.groupby(["country_source", "country_target"], dropna=False)[volume_col]
                .sum()
                .reset_index()
                .sort_values(volume_col, ascending=False)
            )

            chl_internal = len(top_10_edges[(top_10_edges['country_source'] == 'CHL') & (top_10_edges['country_target'] == 'CHL')])
            f.write(f"CLAIM: Three of the top 10 focal edges are internal to Chile.\n")
            f.write(f"* Chile-internal count: {chl_internal}\n")
            for _, row in top_10_edges.iterrows():
                f.write(f"  - {row['company_src']} ({row['type_source']}) -> {row['company_tgt']} ({row['type_target']}) | {row['country_source']} -> {row['country_target']}: {row[volume_col]:.2f}\n")
            f.write("\n")
            
            # 11. None of the most focal edges involve China
            china_involve = len(top_10_edges[(top_10_edges['country_source'] == 'CHN') | (top_10_edges['country_target'] == 'CHN')])
            f.write(f"CLAIM: None of the most focal edges for the UK manufacturer involve China.\n")
            f.write(f"* involve China: {'Yes' if china_involve > 0 else 'No'} ({china_involve} edges)\n\n")
            
            # 12. 40% involve UK directly
            uk_involve_num = len(top_10_edges[(top_10_edges['country_source'] == 'GBR') | (top_10_edges['country_target'] == 'GBR')])
            f.write(f"CLAIM: Only 40% of the flows that the UK manufacturer is most exposed to involve the UK directly.\n")
            f.write(f"* numerator: {uk_involve_num}\n")
            f.write(f"* denominator: 10\n")
            f.write(f"* share: {uk_involve_num / 10 * 100:.1f}%\n\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=str, required=True)
    parser.add_argument("--year", type=str, default=DEFAULT_YEAR)
    parser.add_argument("--output", type=str, default="node_trace_sankey.html")
    parser.add_argument("--mfr", type=str, help="Manufacturer label for claims (e.g. CATL, Envision)")
    args = parser.parse_args()
    
    ids = [int(x.strip()) for x in args.nodes.split(",")]
    trace_enriched = generate_node_trace(ids, year=args.year, output_name=args.output)
    
    if args.mfr and trace_enriched is not None:
        export_graph_3_claims(trace_enriched, args.mfr, args.year)
