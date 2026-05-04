import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator
import os
import sys
from pathlib import Path
import networkx as nx

# Ensure project root is in path
project_root = os.getcwd()
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from locking_sankey.utils import load_local_csv

# Configuration
OUTPUT_DIR = os.path.join(project_root, 'new_figures', 'global_foci')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load Data
print("Loading current graph data (Tier 1-4 matching)...")
nodes_df = load_local_csv("benchmark_nodes.csv")
edges_df = load_local_csv("benchmark_edges.csv")

# Clean metadata - Ensure all IDs are strictly integers
nodes_df['node_id'] = pd.to_numeric(nodes_df['node_id'], errors='coerce').fillna(0).astype(int)
edges_df['source'] = pd.to_numeric(edges_df['source'], errors='coerce').fillna(0).astype(int)
edges_df['target'] = pd.to_numeric(edges_df['target'], errors='coerce').fillna(0).astype(int)

nodes_df['type'] = nodes_df['type'].fillna('Unknown')
nodes_df['country'] = nodes_df['country'].fillna('Unknown')
nodes_df['stage'] = nodes_df['stage'].fillna('Unknown').str.lower()

# 2. Trace-back Logic (Recursive Fractional Attribution)
def compute_flow_fractions(G, final_target, vol_attr='flow_volume'):
    G_rev = list(G.reverse(copy=False).edges()) # Check if valid
    G_rev = G.reverse(copy=False)
    
    fractions = {node: 0.0 for node in G.nodes()}
    if final_target in fractions:
        fractions[final_target] = 1.0
    else:
        return fractions
    
    try:
        topo_order = list(nx.topological_sort(G_rev))
    except nx.NetworkXUnfeasible:
        # If there's a cycle, we can't use simple top-sort. Fallback gracefully.
        print(f"Warning: Graph contains cycles. Cannot compute safe fractions for {final_target}")
        return fractions
        
    for node in topo_order:
        for pred in G.predecessors(node):
            out_edges = list(G.out_edges(pred, data=True))
            total_out = sum(edge_data[vol_attr] for _, _, edge_data in out_edges)
            if total_out > 0:
                flow_ratio = G[pred][node][vol_attr] / total_out
                fractions[pred] += fractions[node] * flow_ratio
    return fractions

def trace_with_networkx(edges, nodes, target_node_ids, volume_col="flow_volume"):
    node_metas = nodes.set_index("node_id")
    conv_base = {
        'brine': 0.187883, 'spodumene': 0.187883, 'mica': 0.187883, 'pegmatite': 0.187883,
        'lithium carbonate': 0.187883, 'lithium hydroxide': 0.165, 'lithium chloride': 0.187883, 'lithium sulfate': 0.187883,
        'ncm mid nickel': 0.07, 'lfp': 0.044, 'nca': 0.07, 'ncm high nickel': 0.07,
        'lco': 0.07, 'ncm low nickel': 0.07, '5v mn based': 0.07, '4v ni or mn based': 0.07,
        'lmfp': 0.044, 'na ion': 0.01, '5v ni or mn based': 0.07
    }
    
    # Pre-aggregate edges to prevent NetworkX overwrite from identical multi-edges
    agg_edges = edges.groupby(["source", "target"])[volume_col].sum().reset_index()
    G = nx.from_pandas_edgelist(agg_edges, source='source', target='target', edge_attr=volume_col, create_using=nx.DiGraph())
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    
    results = []
    print(f"Starting NetworkX trace for {len(target_node_ids)} battery manufacturers...")
    for idx, battery_id in enumerate(target_node_ids):
        if (idx+1) % 50 == 0: print(f"Processing manufacturer {idx+1}/{len(target_node_ids)}...")
        
        fractions = compute_flow_fractions(G, battery_id, vol_attr=volume_col)
        
        for u, v, data in G.edges(data=True):
            frac = fractions.get(v, 0.0)
            if frac > 0:
                adj_vol = data[volume_col] * frac
                src_type = str(node_metas.loc[u, "type"]).lower() if u in node_metas.index else "unknown"
                conv = conv_base.get(src_type, 0.187883)
                
                results.append({
                    "battery_node_id": battery_id,
                    "source": u,
                    "target": v,
                    "adj_vol": adj_vol,
                    "adj_vol_li": adj_vol * conv
                })
    return pd.DataFrame(results)

# 3. Generate the "Live" Tree Data (Using NetworkX)
battery_ids = nodes_df[nodes_df['stage'] == 'battery']['node_id'].unique()
all_trees = trace_with_networkx(edges_df, nodes_df, battery_ids)
if all_trees.empty: 
    print("Error: No trees generated. Check ID types."); sys.exit(1)

print(f"Recursion finished. Total attributed edge-rows: {len(all_trees)}")
print(f"Unique (Source, Target) pairs found: {all_trees.set_index(['source', 'target']).index.nunique()}")

all_trees = all_trees.merge(
    nodes_df[['node_id', 'stage', 'type', 'country', 'company']].rename(columns={
        'node_id': 'source', 'stage': 'stage_source', 'type': 'type_source', 'country': 'country_source'
    }), on='source', how='left'
)

all_trees = all_trees.merge(
    nodes_df[['node_id', 'stage', 'type']].rename(columns={
        'node_id': 'target', 'stage': 'stage_target', 'type': 'type_target'
    }), on='target', how='left'
)

# 4. MANUFACTURER REGION ENRICHMENT
china_codes = ["CHN", "China", "China (Mainland)"]
battery_meta = nodes_df[['node_id', 'country']].rename(columns={'node_id': 'battery_node_id', 'country': 'battery_country'})
all_trees = all_trees.merge(battery_meta, on='battery_node_id', how='left')
all_trees['is_china_manuf'] = all_trees['battery_country'].isin(china_codes)

# 5. METRIC CALCULATION HELPERS
def calculate_metrics(df, tot_batteries, title_context=None):
    if df.empty or tot_batteries == 0: return pd.DataFrame(), pd.DataFrame()
    
    # Node Metrics
    node_foci = df.groupby(["battery_node_id", "source", "stage_source", "type_source", "country_source"])["adj_vol_li"].sum().reset_index()
    node_foci["rank"] = node_foci.groupby("battery_node_id")["adj_vol_li"].rank(method="first", ascending=False)
    node_foci["is_top10"] = node_foci["rank"] <= 10
    
    nm = node_foci.groupby(["source", "stage_source", "type_source", "country_source"]).agg(total_flow_li=("adj_vol_li", "sum"), top10_count=("is_top10", "sum")).reset_index()
    nm["perc_top10"] = (nm["top10_count"] / tot_batteries) * 100
    
    # Global share
    total_type = nm.groupby(["stage_source", "type_source"])["total_flow_li"].sum().reset_index().rename(columns={"total_flow_li": "total_flow_type"})
    nm = nm.merge(total_type, on=["stage_source", "type_source"], how="left")
    nm["perc_flow"] = np.where(nm["total_flow_type"] > 0, (nm["total_flow_li"] / nm["total_flow_type"]) * 100, 0)
    
    # Edge Metrics: Group by Target's stage/type for the shape, but keep Source's country for color
    edge_foci = df.groupby(["battery_node_id", "source", "target", "stage_target", "type_target", "country_source"])["adj_vol_li"].sum().reset_index()
    edge_foci["rank"] = edge_foci.groupby("battery_node_id")["adj_vol_li"].rank(method="first", ascending=False)
    edge_foci["is_top10"] = edge_foci["rank"] <= 10
    
    em = edge_foci.groupby(["source", "target", "stage_target", "type_target", "country_source"]).agg(total_flow_li=("adj_vol_li", "sum"), top10_count=("is_top10", "sum")).reset_index()
    em["perc_top10"] = (em["top10_count"] / tot_batteries) * 100
    
    # Denominator for edges: total flow by target type
    total_edge_type = em.groupby("type_target")["total_flow_li"].sum().reset_index().rename(columns={"total_flow_li": "total_edge_type"})
    em = em.merge(total_edge_type, on="type_target")
    em["perc_flow"] = np.where(em["total_edge_type"] > 0, (em["total_flow_li"] / em["total_edge_type"]) * 100, 0)
    
    return nm, em

print("Calculating stratified metrics...")
gbid = all_trees["battery_node_id"].nunique()
nm_g, em_g = calculate_metrics(all_trees, gbid)

nc_trees = all_trees[~all_trees['is_china_manuf']]
ncid = nc_trees["battery_node_id"].nunique()
nm_nc, em_nc = calculate_metrics(nc_trees, ncid)

cn_trees = all_trees[all_trees['is_china_manuf']]
cnid = cn_trees["battery_node_id"].nunique()
nm_cn, em_cn = calculate_metrics(cn_trees, cnid)

# 6. PLOTTING CONFIG
MARKER_MAP = {
    ('mining', 'spodumene'): '^', ('mining', 'brine'): 'v', ('mining', 'mica'): '<', ('mining', 'pegmatite'): '>',
    ('processing', 'lithium carbonate'): '+', ('processing', 'lithium hydroxide'): 'x',
    ('processing', 'lithium chloride'): 'o', ('processing', 'lithium sulfate'): 'D',
    ('cathode', 'ncm mid nickel'): '.', ('cathode', 'lfp'): 'h', ('cathode', 'nca'): '8',
    ('cathode', 'ncm high nickel'): 'o', ('cathode', 'lco'): 's', ('cathode', 'ncm low nickel'): '*',
    ('cathode', '5v mn based'): 'D', ('cathode', '4v ni or mn based'): 'p', ('cathode', 'lmfp'): 'X'
}
COUNTRY_COLOR_MAP = {'ARG': '#1f77b4', 'AUS': '#aec7e8', 'CHL': '#98df8a', 'CHN': '#d62728', 'JPN': '#9467bd', 'KOR': '#8c564b', 'USA': '#bcbd22', 'ZWE': '#17becf', 'POL': '#ff9896'}
ISO3_MAP = {'Argentina': 'ARG', 'Australia': 'AUS', 'Chile': 'CHL', 'China': 'CHN', 'Japan': 'JPN', 'South Korea': 'KOR', 'USA': 'USA', 'Zimbabwe': 'ZWE', 'Poland': 'POL'}

def get_style(row, is_edge=False):
    s = str(row['stage_target'] if is_edge and 'stage_target' in row else row['stage_source']).lower()
    t = str(row['type_target'] if is_edge and 'type_target' in row else row['type_source']).lower()
    c = str(row['country_source'])
    mkr = MARKER_MAP.get((s, t), 'o')
    color = COUNTRY_COLOR_MAP.get(ISO3_MAP.get(c, c), '#c7c7c7')
    return mkr, color

def plot_scatter(ax, df, title, x_label="", y_label="", x_lim=(0.1, 100), is_edge=False):
    ax.set_title(title, loc='left', fontweight='bold', fontsize=12)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(x_lim); ax.set_ylim((1, 100))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f"{x:g}%"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f"{x:g}%"))
    ax.grid(True, linestyle=':', alpha=0.4)
    if x_label: ax.set_xlabel(x_label, fontsize=10)
    if y_label: ax.set_ylabel(y_label, fontsize=10)
    if df.empty: return
    
    # Plotting loop
    plot_df = df[(df['perc_top10'] >= 1.0) & (df['perc_flow'] >= x_lim[0])]
    for _, row in plot_df.iterrows():
        mkr, color = get_style(row, is_edge=is_edge)
        edge = 'black' if row['country_source'] == 'CHN' else color
        
        # Unfilled markers (+, x, etc) don't support facecolor/edgecolor natively in the same way.
        # So we branch the scatter call to ensure they appear and don't raise warnings.
        if mkr in ['+', 'x', '.', '*']:
            ax.scatter(row['perc_flow'], row['perc_top10'], marker=mkr, color=color, s=60, alpha=0.9, linewidths=1.5)
        else:
            ax.scatter(row['perc_flow'], row['perc_top10'], marker=mkr, facecolor=color, edgecolor=edge, s=60, alpha=0.9, linewidths=0.5)

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
plt.subplots_adjust(hspace=0.3, wspace=0.25)

# Row 1
plot_scatter(axes[0, 0], nm_g, "a. Focal nodes (global)", y_label="Frequency of Top 10 rank", x_lim=(1, 100))
plot_scatter(axes[0, 1], em_g, "b. Focal edges (global)", is_edge=True, x_lim=(0.1, 100))

# Row 2
plot_scatter(axes[1, 0], nm_nc, "c. Focal nodes (non-Chinese mfrs)", y_label="Frequency of Top 10 rank", x_label="Global stage share (%)", x_lim=(1, 100))
plot_scatter(axes[1, 1], nm_cn, "d. Focal nodes (Chinese mfrs)", x_label="Global stage share (%)", x_lim=(1, 100))

# Custom Legends
from matplotlib.lines import Line2D
# Bulletproof legend loop searching MARKER_MAP directly
legend_markers = []
for k, m in MARKER_MAP.items():
    label = k[1].title()
    # Use dimgray so markers are visible, and set markerfacecolor/color correctly for line-based markers (+, x)
    m_color = 'dimgray'
    legend_markers.append(Line2D([0], [0], marker=m, color=m_color, markerfacecolor=m_color, 
                                markeredgecolor=m_color, markersize=10, label=label, linestyle='None'))

# Sort alphabetically
legend_markers = sorted(legend_markers, key=lambda x: x.get_label())

legend_countries = [Line2D([0], [0], marker='s', color='w', markerfacecolor=v, markersize=10, label=k) for k, v in COUNTRY_COLOR_MAP.items()]

fig.legend(handles=legend_markers, title="Material Type", loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=4, fontsize=9)
fig.legend(handles=legend_countries, title="Region", loc='lower center', bbox_to_anchor=(0.5, -0.12), ncol=5, fontsize=9)

save_path = os.path.join(OUTPUT_DIR, "result_Node-edge_importance_final_2x2.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Success! Final 2x2 Figure 6 saved to {save_path}")

def export_graph_4_claims(nm_g, em_g, nm_cn, nm_nc, gbid, cnid, ncid, nodes_df):
    output_path = Path("new_figures/claims_export/graph_4_claims.txt")
    output_path.parent.mkdir(exist_ok=True)
    
    with open(output_path, "w") as f:
        f.write(f"GRAPH: 4 — global focal nodes / focal edges\n\n")
        
        # 1. Five upstream facilities in CHL/AUS in top 10 for >75%
        nm_filt = nm_g[(nm_g['perc_top10'] > 75) & (nm_g['country_source'].isin(['CHL', 'AUS'])) & (nm_g['stage_source'].isin(['mining', 'processing']))]
        f.write(f"CLAIM: Five upstream mining and processing facilities in Chile and Australia are in the top 10 focal nodes for over 75% of LIB manufacturers globally.\n")
        f.write(f"* facilities: {len(nm_filt)}\n")
        for _, row in nm_filt.iterrows():
            f.write(f"  - {row['type_source']} in {row['country_source']}: {row['perc_top10']:.1f}%\n")
        f.write("\n")
        
        # 2. Two Chilean brine-to-carbonate flows in top 10 for >90%
        em_filt = em_g[(em_g['perc_top10'] > 90) & (em_g['country_source'] == 'CHL') & (em_g['type_target'] == 'Lithium Carbonate')]
        f.write(f"CLAIM: Two Chilean brine-mine to lithium-carbonate-processing flows are in the top 10 focal edges for over 90% of LIB manufacturers globally.\n")
        f.write(f"* edges: {len(em_filt)}\n")
        for _, row in em_filt.iterrows():
            f.write(f"  - CHL -> {row['type_target']}: {row['perc_top10']:.1f}%\n")
        f.write("\n")
        
        # 3. One equivalent flow in China for 69%
        em_cn_filt = em_g[(em_g['perc_top10'] > 60) & (em_g['country_source'] == 'CHN')]
        f.write(f"CLAIM: One equivalent flow in China is represented for 69% of LIB manufacturers.\n")
        for _, row in em_cn_filt.iterrows():
            f.write(f"  - {row['country_source']} flow: {row['perc_top10']:.1f}%\n")
        f.write("\n")
        
        # 4. Chilean brine mine 51%
        chl_brine = nm_g[(nm_g['country_source'] == 'CHL') & (nm_g['type_source'] == 'Brine')]
        if not chl_brine.empty:
            max_chl_brine = chl_brine.sort_values('perc_flow', ascending=False).iloc[0]
            f.write(f"CLAIM: A Chilean brine mine accounts for 51% of brine used for LIB production globally.\n")
            f.write(f"* mine brine amount: {max_chl_brine['total_flow_li']:.2f} t Li\n")
            f.write(f"* total global brine for LIBs: {max_chl_brine['total_flow_type']:.2f} t Li\n")
            f.write(f"* share: {max_chl_brine['perc_flow']:.1f}%\n\n")
            
        # 5. Australian spodumene mine 41%
        aus_spod = nm_g[(nm_g['country_source'] == 'AUS') & (nm_g['type_source'] == 'Spodumene')]
        if not aus_spod.empty:
            max_aus_spod = aus_spod.sort_values('perc_flow', ascending=False).iloc[0]
            f.write(f"CLAIM: An Australian spodumene mine accounts for 41% of spodumene used for LIBs globally.\n")
            f.write(f"* mine spodumene amount: {max_aus_spod['total_flow_li']:.2f} t Li\n")
            f.write(f"* total global spodumene for LIBs: {max_aus_spod['total_flow_type']:.2f} t Li\n")
            f.write(f"* share: {max_aus_spod['perc_flow']:.1f}%\n\n")
            
        # 6. Japanese NCM low-nickel 36%
        jpn_ncm = nm_g[(nm_g['country_source'] == 'JPN') & (nm_g['type_source'] == 'NCM low nickel')]
        if not jpn_ncm.empty:
            max_jpn_ncm = jpn_ncm.sort_values('perc_flow', ascending=False).iloc[0]
            f.write(f"CLAIM: A Japanese NCM low-nickel manufacturer accounts for 36% of that cathode type’s production.\n")
            f.write(f"* facility output: {max_jpn_ncm['total_flow_li']:.2f} t Li\n")
            f.write(f"* total NCM low-nickel output: {max_jpn_ncm['total_flow_type']:.2f} t Li\n")
            f.write(f"* share: {max_jpn_ncm['perc_flow']:.1f}%\n\n")
            
        # 7. China hosts 47% of top focal nodes
        top_foci = nm_g[nm_g['perc_top10'] > 0]
        total_top = len(top_foci)
        china_top = len(top_foci[top_foci['country_source'] == 'CHN'])
        f.write(f"CLAIM: China hosts 47% of the facilities that feature in the top focal nodes globally.\n")
        f.write(f"* count in China: {china_top}\n")
        f.write(f"* total count: {total_top}\n")
        f.write(f"* share: {china_top / total_top * 100 if total_top > 0 else 0:.1f}%\n\n")
        
        # 8. 77% of operating battery facilities in China
        batt_nodes = nodes_df[nodes_df['stage'] == 'battery']
        total_batt = len(batt_nodes)
        china_batt = len(batt_nodes[batt_nodes['country'].isin(['CHN', 'China'])])
        f.write(f"CLAIM: 77% of operating battery manufacturing facilities in 2023 are in China.\n")
        f.write(f"* China battery-facility count: {china_batt}\n")
        f.write(f"* total battery-facility count: {total_batt}\n")
        f.write(f"* share: {china_batt / total_batt * 100 if total_batt > 0 else 0:.1f}%\n\n")
        
        # 9. 74% of regular focal nodes for Chinese manufacturers are in China
        nm_cn_top = nm_cn[nm_cn['perc_top10'] > 0]
        f.write(f"CLAIM: 74% of the most regular focal nodes for Chinese manufacturers are within China.\n")
        f.write(f"* numerator: {len(nm_cn_top[nm_cn_top['country_source'] == 'CHN'])}\n")
        f.write(f"* denominator: {len(nm_cn_top)}\n")
        f.write(f"* share: {len(nm_cn_top[nm_cn_top['country_source'] == 'CHN']) / len(nm_cn_top) * 100 if not nm_cn_top.empty else 0:.1f}%\n\n")
        
        # 10. 6% for manufacturers elsewhere are in China
        nm_nc_top = nm_nc[nm_nc['perc_top10'] > 0]
        f.write(f"CLAIM: Only 6% of the most focal nodes for manufacturers elsewhere are in China.\n")
        f.write(f"* numerator: {len(nm_nc_top[nm_nc_top['country_source'] == 'CHN'])}\n")
        f.write(f"* denominator: {len(nm_nc_top)}\n")
        f.write(f"* share: {len(nm_nc_top[nm_nc_top['country_source'] == 'CHN']) / len(nm_nc_top) * 100 if not nm_nc_top.empty else 0:.1f}%\n")

export_graph_4_claims(nm_g, em_g, nm_cn, nm_nc, gbid, cnid, ncid, nodes_df)
