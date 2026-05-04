import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import os
import sys

# Ensure project root is in path for relative imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from locking_sankey.utils import load_local_csv

# User-provided specific color map
USER_COLOR_MAP = {
    'ARG': '#4C8CC0', 'AUS': '#BCCFEC', 'BOL': '#F7912C', 'BRA': '#FAC58A',
    'CAN': '#5CAE47', 'CHL': '#AFE499', 'CHN': '#D34647', 'DEU': '#F32CFF',
    'GBR': '#F8A7A6', 'JPN': '#A17FC8', 'KOR': '#996F66', 'NAM': '#CAABA4',
    'NGA': '#E08BCC', 'POL': '#FCDC0C', 'PRT': '#F3C1D9', 'RUS': '#929292',
    'RWA': '#CFCFCF', 'TWN': '#3E9393', 'USA': '#C6C63C', 'VNM': '#622896',
    'ZAF': '#E0E09C', 'ZWE': '#58C8D6'
}

# Paths
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load Data
nodes_df = load_local_csv('benchmark_nodes.csv')
edges_df = load_local_csv('benchmark_edges.csv')

# Country Normalization Map
COUNTRY_MAP = {
    'China': 'CHN', 'Japan': 'JPN', 'USA': 'USA', 'United States': 'USA',
    'South Korea': 'KOR', 'Korea, Republic of': 'KOR', 'Poland': 'POL',
    'Hungary': 'HUN', 'Germany': 'DEU', 'UK': 'GBR', 'Great Britain': 'GBR',
    'United Kingdom': 'GBR', 'Taiwan, Province of China': 'TWN', 'Taiwan': 'TWN',
    'Czechia': 'CZE', 'Czech Republic': 'CZE', 'France': 'FRA',
    'Turkey': 'TUR', 'Sweden': 'SWE', 'Malaysia': 'MYS', 'Thailand': 'THA',
    'Singapore': 'SGP', 'India': 'IND', 'Italy': 'ITA'
}

def normalize_country(c):
    if pd.isna(c): return c
    c_str = str(c).strip()
    return COUNTRY_MAP.get(c_str, c_str)

# Apply Normalization
nodes_df['country'] = nodes_df['country'].apply(normalize_country)

# Clean up
nodes_df['node_id'] = nodes_df['node_id'].astype(int)
node_info = nodes_df.set_index('node_id')[['country', 'stage', 'type', '2023']].to_dict('index')

edges_df['source'] = edges_df['source'].astype(int)
edges_df['target'] = edges_df['target'].astype(int)
edges_df['flow_volume'] = pd.to_numeric(edges_df['flow_volume'], errors='coerce').fillna(0)

# LCE to Li conversion and Material Intensities
CONV_BASE = {
    'brine': 0.187883, 'spodumene': 0.187883, 'mica': 0.187883, 'pegmatite': 0.187883,
    'lithium carbonate': 0.187883, 'lithium hydroxide': 0.165, 'lithium chloride': 0.187883, 'lithium sulfate': 0.187883,
    'ncm mid nickel': 0.07, 'lfp': 0.044, 'nca': 0.07, 'ncm high nickel': 0.07,
    'lco': 0.07, 'ncm low nickel': 0.07, '5v mn based': 0.07, '4v ni or mn based': 0.07,
    'lmfp': 0.044, 'na ion': 0.01
}
DEFAULT_CONV = 0.05 # Default blended intensity for unknown battery types
LCE_CONV = 0.187883 # For mining/processing

# 2. Stage Mapping Helper & DAG Construction
def map_stage(s):
    s = str(s).lower()
    if 'mining' in s: return 'mining'
    if 'processing' in s or 'carbonate' in s or 'hydroxide' in s: return 'processing'
    if 'cathode' in s: return 'cathode'
    if 'battery' in s or 'li-ion' in s: return 'battery'
    return None

# Build strictly layered DAG for Flow Fractions
stages_dict = {
    'mining': ['brine', 'spodumene', 'mica', 'pegmatite'],
    'carbonate': ['lithium carbonate'],
    'hydroxide': ['lithium hydroxide', 'lithium chloride', 'lithium sulfate'],
    'cathode': ['ncm mid nickel', 'lfp', '4v ni or mn based', 'nca', 'ncm high nickel', 'lco', 'ncm low nickel', '5v mn based', '5v ni or mn based', 'lmfp', 'other', 'na ion'],
    'battery': ['cylindrical', 'pouch', 'cylindrical, pouch', 'pouch, prismatic', 'prismatic', 'cylindrical, prismatic', 'cylindrical, pouch, prismatic', 'blade', 'solid state'],
    'end_use': ['ev', 'ess', 'portable', 'ev hub', 'ess hub', 'portable hub']
}
stages_arr = ['mining', 'carbonate', 'hydroxide', 'cathode', 'battery', 'end_use']
next_stage_map = {stages_arr[i]: stages_arr[i+1] for i in range(len(stages_arr) - 1)}

nodes_df['stage_detailed'] = nodes_df["type"].astype(str).str.lower().map({item.lower(): cat for cat, items in stages_dict.items() for item in items})

outputs = edges_df.merge(nodes_df[['node_id', 'type', 'stage_detailed', 'country']].add_suffix('_target'), left_on='target', right_on='node_id_target', how='left')
outputs = outputs.merge(nodes_df[['node_id', 'type', 'stage_detailed', 'country']].add_suffix('_source'), left_on='source', right_on='node_id_source', how='left')

real_flows = outputs[outputs['source'] != outputs['target']].copy()

print("Building NetworkX DAG for Upstream Trace...")
G = nx.from_pandas_edgelist(real_flows, source='source', target='target', edge_attr='flow_volume', create_using=nx.DiGraph())

while True:
    try:
        cycle = nx.find_cycle(G, orientation='original')
        G.remove_edge(cycle[0][0], cycle[0][1])
    except nx.NetworkXNoCycle:
        break

def compute_flow_fractions(G, target, topo_order_reversed, vol_attr='flow_volume'):
    fractions = {node: 0.0 for node in G.nodes()}
    fractions[target] = 1.0
    for node in topo_order_reversed:
        if fractions[node] == 0:
            continue
        for pred in G.predecessors(node):
            if 'flow_ratio' in G[pred][node]:
                flow_ratio = G[pred][node]['flow_ratio']
                fractions[pred] += fractions[node] * flow_ratio
    return fractions

print("Precomputing node ratios and topological order...")
for node in G.nodes():
    in_edges = list(G.in_edges(node, data=True))
    total_in = sum(edge_data.get('flow_volume', 0) for u, v, edge_data in in_edges if not pd.isna(edge_data.get('flow_volume', 0)))
    for u, v, edge_data in in_edges:
        if total_in > 0:
            G[u][node]['flow_ratio'] = edge_data.get('flow_volume', 0) / total_in
        else:
            G[u][node]['flow_ratio'] = 0.0

topo_order_reversed = list(nx.topological_sort(G))
topo_order_reversed.reverse()

# 3. Compute Layered Country Attribution
print("Calculating topological multi-stage country attribution...")
battery_node_ids = nodes_df[nodes_df['stage_detailed'] == 'battery']['node_id'].unique()

attr_mining = {}
attr_processing = {}
attr_cathode = {}

for battery_node_id in battery_node_ids:
    if battery_node_id not in G.nodes:
        continue
    fractions = compute_flow_fractions(G, battery_node_id, topo_order_reversed)
    
    a_m, a_p, a_c = {}, {}, {}
    for node, prob in fractions.items():
        if prob <= 0: continue
        info = node_info.get(node)
        if not info: continue
        
        sm = map_stage(info['stage'])
        c = info['country']
        if sm == 'mining':
            a_m[c] = a_m.get(c, 0) + prob
        elif sm == 'processing':
            a_p[c] = a_p.get(c, 0) + prob
        elif sm == 'cathode':
            a_c[c] = a_c.get(c, 0) + prob
            
    # Scaling: ensure identified countries sum to 100% of tracked flow
    total_m = sum(a_m.values())
    if total_m > 0: a_m = {c: p/total_m for c, p in a_m.items()}
    total_p = sum(a_p.values())
    if total_p > 0: a_p = {c: p/total_p for c, p in a_p.items()}
    total_c = sum(a_c.values())
    if total_c > 0: a_c = {c: p/total_c for c, p in a_c.items()}
        
    attr_mining[battery_node_id] = a_m
    attr_processing[battery_node_id] = a_p
    attr_cathode[battery_node_id] = a_c

# 4. Aggregation (Battery-Centric focal point)
print("Aggregating data for redefined panels (Target = Battery Production)...")
panels = ['mining', 'processing', 'cathode', 'total']
focal_data = {p: {} for p in panels}

EXCLUDE_COUNTRIES = ['Global', 'Various']

node_ids = nodes_df['node_id'].unique()
for nid in node_ids:
    info = node_info.get(nid)
    if not info: continue
    s_mapped = map_stage(info['stage'])
    c_focal = info['country']
    if s_mapped != 'battery': continue
    if c_focal in EXCLUDE_COUNTRIES: continue
    
    mass = pd.to_numeric(info['2023'], errors='coerce')
    if pd.isna(mass) or mass <= 0: continue
    
    # Unit logic: Battery/Cathode are GWh, Mining/Processing are t LCE.
    # We use intensity lookups to get t Li, then divide by 1000 for kt Li.
    m_type = str(info.get('type', '')).lower()
    conv = CONV_BASE.get(m_type, LCE_CONV if s_mapped in ['mining', 'processing'] else DEFAULT_CONV)
    mass_li = (mass * conv) / 1000.0
    
    if c_focal not in focal_data['total']:
        for p in panels: focal_data[p][c_focal] = {}
        
    focal_data['total'][c_focal]['Total'] = focal_data['total'][c_focal].get('Total', 0) + mass_li
    
    for p, attr_target in [('mining', attr_mining), ('processing', attr_processing), ('cathode', attr_cathode)]:
        mix = attr_target.get(nid, {})
        if not mix: mix = {'Unknown': 1.0}
        for origin, prop in mix.items():
            focal_data[p][c_focal][origin] = focal_data[p][c_focal].get(origin, 0) + mass_li * prop

# 5. Global Aggregation
for p in panels:
    global_mix = {}
    for c, mix in focal_data[p].items():
        if c in EXCLUDE_COUNTRIES: continue
        for origin, m_val in mix.items():
            global_mix[origin] = global_mix.get(origin, 0) + m_val
    focal_data[p]['Global'] = global_mix

# 6. Rows
rows = ['Global', 'CHN', 'USA', 'KOR', 'POL', 'JPN', 'HUN', 'MYS', 'DEU', 'SGP', 'CZE', 'TWN', 'GBR', 'SWE', 'THA', 'FRA', 'TUR']

# 7. Plotting Figure 7
print("Plotting Figure 7...")
fig, axs = plt.subplots(1, 4, figsize=(36, 16))

titles = [
    '(a) Mining origins', 
    '(b) Processing origins', 
    '(c) Cathode manufacturing', 
    '(d) Total Battery production'
]

y_pos = np.arange(len(rows))[::-1] 

for i, p in enumerate(panels):
    ax = axs[i]
    if p == 'total':
        vals = [focal_data[p].get(c, {}).get('Total', 0) for c in rows]
        bar_colors = [USER_COLOR_MAP.get(c, '#888888') for c in rows]
        plot_vals = [max(v, 0.11) for v in vals] 
        ax.barh(y_pos, plot_vals, color=bar_colors, edgecolor='black', alpha=0.9, height=0.7)
        for j, (v, r) in enumerate(zip(vals, rows)):
            if v > 0:
                text_x = max(v, 0.11) * 1.2  # Align text with the visual bar end
                ax.text(text_x, y_pos[j], f'{v:,.1f}', va='center', fontsize=12, fontweight='bold')
        ax.set_xscale('log')
        ax.set_xlim(0.1, 1000)
        ax.set_xlabel('Total Battery Output (kt Li) - Log Scale', fontsize=15)
        ax.grid(True, which='both', axis='x', linestyle='--', alpha=0.3)
    else:
        left = np.zeros(len(rows))
        row_list = [focal_data[p].get(c, {}) for c in rows]
        panel_origins = set()
        for c_mix in row_list: panel_origins.update(c_mix.keys())
        
        # ALPHABETICAL SORTING as requested by user
        sorted_p_origins = sorted(list(panel_origins))
        
        for origin in sorted_p_origins:
            row_vals = np.array([(row_list[j].get(origin, 0) / sum(row_list[j].values()) * 100) if row_list[j] and sum(row_list[j].values()) > 0 else 0 for j in range(len(rows))])
            color = USER_COLOR_MAP.get(origin, '#ddd')
            ax.barh(y_pos, row_vals, left=left, color=color, edgecolor='none', alpha=0.9, height=0.7)
            left += row_vals
        ax.set_xlim(0, 100)
        ax.set_xlabel('Upstream Source Country (%)', fontsize=15)

    ax.set_yticks(y_pos)
    if i == 0:
        ax.set_yticklabels(rows, fontsize=14)
    else:
        ax.set_yticklabels([])
    ax.set_title(titles[i], fontsize=18, fontweight='bold', pad=25)
    ax.grid(True, axis='x', linestyle='--', alpha=0.3)

# Legend (Alphabetical)
all_source_countries = set()
for p in ['mining', 'processing', 'cathode']:
    for c in focal_data[p]: all_source_countries.update(focal_data[p][c].keys())
sorted_all = sorted(list(all_source_countries))

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=USER_COLOR_MAP.get(o, '#ddd'), edgecolor='black', label=o) 
                  for o in sorted_all if o in USER_COLOR_MAP or any(focal_data[p]['Global'].get(o,0) > 0.1 for p in ['mining','processing','cathode'])]

fig.legend(handles=legend_elements, loc='lower center', ncol=10, bbox_to_anchor=(0.5, -0.06), fontsize=12)

plt.tight_layout()
out_path = os.path.join(OUTPUT_DIR, 'Geopolitical_risk.png')
plt.savefig(out_path, dpi=300, bbox_inches='tight')
plt.savefig(out_path.replace('.png', '.pdf'), bbox_inches='tight')

print(f"Figure 7 updated with custom palette and alphabetical sorting at {out_path}")

def export_graph_5_claims(focal_data, attr_mining, attr_processing, attr_cathode, node_info, battery_node_ids, nodes_df):
    output_path = os.path.join(OUTPUT_DIR, '..', 'claims_export', 'graph_5_claims.txt')
    
    with open(output_path, "w") as f:
        f.write(f"GRAPH: 5 — geopolitical country-stage chart\n\n")
        
        # Non-China manufacturer dependence
        nc_mfrs = [nid for nid in battery_node_ids if node_info.get(nid, {}).get('country') != 'CHN']
        
        # 1. Processing dependence on China
        deps_p_chn = [mix.get('CHN', 0) for nid in nc_mfrs if (mix := attr_processing.get(nid, {}))]
        avg_p_chn = np.mean(deps_p_chn) * 100 if deps_p_chn else 0
        f.write(f"CLAIM: For non-China manufacturers, average upstream dependence on China at the processing stage is 42%.\n")
        f.write(f"* average: {avg_p_chn:.1f}%\n")
        f.write(f"* count: {len(deps_p_chn)}\n\n")
        
        # 2. Mining dependence on Chile
        deps_m_chl = [mix.get('CHL', 0) for nid in nc_mfrs if (mix := attr_mining.get(nid, {}))]
        avg_m_chl = np.mean(deps_m_chl) * 100 if deps_m_chl else 0
        f.write(f"CLAIM: At the mining stage, non-China manufacturers are on average dependent on Chile for 40% of required production.\n")
        f.write(f"* average: {avg_m_chl:.1f}%\n\n")
        
        # 3. Mining dependence on Australia
        deps_m_aus = [mix.get('AUS', 0) for nid in nc_mfrs if (mix := attr_mining.get(nid, {}))]
        avg_m_aus = np.mean(deps_m_aus) * 100 if deps_m_aus else 0
        f.write(f"CLAIM: At the mining stage, non-China manufacturers are on average dependent on Australia for 39% of required production.\n")
        f.write(f"* average: {avg_m_aus:.1f}%\n\n")
        
        # 4. Japan/Korea self-sufficiency
        f.write(f"CLAIM: Japan and Korea are entirely self-sufficient in cathode production for their battery industries.\n")
        for c in ['JPN', 'KOR']:
            mix = focal_data['cathode'].get(c, {})
            self_suff = mix.get(c, 0) / sum(mix.values()) * 100 if mix else 0
            f.write(f"* {c} self-sufficiency: {self_suff:.1f}%\n")
        f.write("\n")
        
        # 5. Japan/Korea responsibility for non-China dependence
        deps_c_jpn = [mix.get('JPN', 0) for nid in nc_mfrs if (mix := attr_cathode.get(nid, {}))]
        deps_c_kor = [mix.get('KOR', 0) for nid in nc_mfrs if (mix := attr_cathode.get(nid, {}))]
        f.write(f"CLAIM: Japan and Korea are each responsible for an average of 38% of upstream dependence on cathode manufacturers for non-China battery manufacturers.\n")
        f.write(f"* Japan average: {np.mean(deps_c_jpn)*100:.1f}%\n")
        f.write(f"* Korea average: {np.mean(deps_c_kor)*100:.1f}%\n\n")
        
        # 6. China produces 84% of batteries
        chn_batt = focal_data['total'].get('CHN', {}).get('Total', 0)
        glo_batt = focal_data['total'].get('Global', {}).get('Total', 0)
        f.write(f"CLAIM: China produces 84% of Li-ion batteries measured by total mass of lithium in 2023.\n")
        f.write(f"* China battery lithium mass: {chn_batt:.2f} kt Li\n")
        f.write(f"* global total: {glo_batt:.2f} kt Li\n")
        f.write(f"* share: {chn_batt / glo_batt * 100 if glo_batt > 0 else 0:.1f}%\n\n")
        
        # 7. Australia mines 39%
        aus_min = focal_data['mining']['Global'].get('AUS', 0)
        glo_min = sum(focal_data['mining']['Global'].values())
        f.write(f"CLAIM: Australia mines 39% of raw materials for LIBs globally.\n")
        f.write(f"* Australia mined amount: {aus_min:.2f} kt Li\n")
        f.write(f"* global total: {glo_min:.2f} kt Li\n")
        f.write(f"* share: {aus_min / glo_min * 100 if glo_min > 0 else 0:.1f}%\n\n")
        
        # 8. Australia processes < 1% of extracts
        aus_proc = focal_data['processing']['Global'].get('AUS', 0)
        f.write(f"CLAIM: Australia processes less than 1% of what it extracts.\n")
        f.write(f"* Australia mined amount: {aus_min:.2f} kt Li\n")
        f.write(f"* Australia processed amount: {aus_proc:.2f} kt Li\n")
        f.write(f"* processed/mined percentage: {aus_proc / aus_min * 100 if aus_min > 0 else 0:.2f}%\n\n")
        
        # 9. Australia no cathode/battery
        aus_cath = focal_data['cathode']['Global'].get('AUS', 0)
        aus_total = focal_data['total'].get('AUS', {}).get('Total', 0)
        f.write(f"CLAIM: Australia has no domestic cathode or battery production.\n")
        f.write(f"* Australia cathode amount: {aus_cath:.2f} kt Li\n")
        f.write(f"* Australia battery amount: {aus_total:.2f} kt Li\n\n")
        
        # 10. Chile raw materials 40%
        chl_min = focal_data['mining']['Global'].get('CHL', 0)
        f.write(f"CLAIM: Chile provides 40% of the raw materials for global production.\n")
        f.write(f"* Chile mined amount: {chl_min:.2f} kt Li\n")
        f.write(f"* global total: {glo_min:.2f} kt Li\n")
        f.write(f"* share: {chl_min / glo_min * 100 if glo_min > 0 else 0:.1f}%\n\n")
        
        # 11. Chile no cathode/battery
        chl_cath = focal_data['cathode']['Global'].get('CHL', 0)
        chl_total = focal_data['total'].get('CHL', {}).get('Total', 0)
        f.write(f"CLAIM: Chile has no domestic manufacture of cathodes or LIBs.\n")
        f.write(f"* Chile cathode amount: {chl_cath:.2f} kt Li\n")
        f.write(f"* Chile battery amount: {chl_total:.2f} kt Li\n\n")
        
        # 12. 99.6% East Asia Cathodes
        ea_cath = sum([focal_data['cathode']['Global'].get(c, 0) for c in ['CHN', 'JPN', 'KOR']])
        glo_cath = sum(focal_data['cathode']['Global'].values())
        f.write(f"CLAIM: 99.6% of cathodes are produced in China, Japan, and South Korea.\n")
        f.write(f"* three-country total: {ea_cath:.2f} kt Li\n")
        f.write(f"* global total: {glo_cath:.2f} kt Li\n")
        f.write(f"* share: {ea_cath / glo_cath * 100 if glo_cath > 0 else 0:.1f}%\n\n")
        
        # 13. 99.8% East Asia + Taiwan
        eat_cath = ea_cath + focal_data['cathode']['Global'].get('TWN', 0)
        f.write(f"CLAIM: 99.8% of cathodes are produced in China, Japan, South Korea, and Taiwan combined.\n")
        f.write(f"* four-country total: {eat_cath:.2f} kt Li\n")
        f.write(f"* global total: {glo_cath:.2f} kt Li\n")
        f.write(f"* share: {eat_cath / glo_cath * 100 if glo_cath > 0 else 0:.1f}%\n\n")
        
        # 14. Two facilities outside East Asia > 40t
        # This requires looking at the raw nodes data before aggregation
        ea_countries = ['CHN', 'JPN', 'KOR', 'TWN']
        others = nodes_df[(nodes_df['stage_detailed'] == 'cathode') & (~nodes_df['country'].isin(ea_countries))].copy()
        # Convert capacities to kt Li
        others['type_lower'] = others['type'].str.lower()
        others['conv'] = others['type_lower'].map(CONV_BASE).fillna(LCE_CONV)
        others['kt_li'] = (others['2023'] * others['conv']) / 1000.0
        # 40 tonnes = 0.04 kt Li
        big_others = others[others['kt_li'] > 0.04]
        f.write(f"CLAIM: Only two facilities outside East Asia produce more than 40 tonnes of cathodes in lithium-equivalent weight: one in Poland and one in the US.\n")
        f.write(f"* count extra: {len(big_others)}\n")
        for _, row in big_others.iterrows():
            f.write(f"  - {row['type']} facility in {row['country']}: {row['kt_li']*1000:.1f} tonnes Li\n")

export_graph_5_claims(focal_data, attr_mining, attr_processing, attr_cathode, node_info, battery_node_ids, nodes_df)
