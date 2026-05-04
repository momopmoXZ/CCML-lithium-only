import pandas as pd
import numpy as np
import networkx as nx
import os
import sys

project_root = r"c:\Users\momop\Documents\CCML Research\critical-minerals-tidy"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

DATA_DIR = os.path.join(project_root, 'locking_sankey', 'data')

nodes_df = pd.read_csv(os.path.join(DATA_DIR, 'benchmark_nodes.csv'), low_memory=False)
edges_df = pd.read_csv(os.path.join(DATA_DIR, 'benchmark_edges.csv'), low_memory=False)
unit_conversion = pd.read_excel(r'c:\Users\momop\Documents\CCML Research\Files_Locally\raw\mappings\Li_unit_conversion.xlsx')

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

nodes_df['country'] = nodes_df['country'].apply(normalize_country)
# removed type generation since it already exists
stages_dict = {
    'mining': ['brine', 'spodumene', 'mica', 'pegmatite'],
    'carbonate': ['lithium carbonate'],
    'hydroxide': ['lithium hydroxide', 'lithium chloride', 'lithium sulfate'],
    'cathode': ['ncm mid nickel', 'lfp', '4v ni or mn based', 'nca', 'ncm high nickel', 'lco', 'ncm low nickel', '5v mn based', 'lmfp', 'other', 'na ion'],
    'battery': ['cylindrical', 'pouch', 'cylindrical, pouch', 'pouch, prismatic', 'prismatic', 'cylindrical, prismatic', 'cylindrical, pouch, prismatic', 'blade', 'solid state'],
    'end_use': ['ev', 'ess', 'portable', 'ev hub', 'ess hub', 'portable hub']
}
stages = ['mining', 'carbonate', 'hydroxide', 'cathode', 'battery', 'end_use']
next_stage_map = {stages[i]: stages[i+1] for i in range(len(stages) - 1)}

nodes_df['stage'] = nodes_df["type"].astype(str).str.lower().map({item.lower(): cat for cat, items in stages_dict.items() for item in items})

edges_df['source'] = edges_df['source'].astype(int)
edges_df['target'] = edges_df['target'].astype(int)
edges_df['flow_volume'] = pd.to_numeric(edges_df['flow_volume'], errors='coerce').fillna(0)

outputs = edges_df.merge(nodes_df[['node_id', 'type', 'stage', 'country']].add_suffix('_target'), left_on='target', right_on='node_id_target', how='left')
outputs = outputs.merge(nodes_df[['node_id', 'type', 'stage', 'country']].add_suffix('_source'), left_on='source', right_on='node_id_source', how='left')

real_flows = pd.concat((
    outputs[outputs["stage_source"].map(next_stage_map) == outputs["stage_target"]],
    outputs[(outputs['stage_source'] == 'mining') & (outputs['stage_target'] == 'hydroxide')],
    outputs[(outputs['stage_source'] == 'carbonate') & (outputs['stage_target'] == 'cathode')]
))
real_flows = real_flows[real_flows['source'] != real_flows['target']]

# real_flows prefix removed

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

print("Building DAG...")
print("real_flows stage_target unique:", real_flows['stage_target'].unique())
print("outputs stage_target unique:", outputs['stage_target'].unique())

G = nx.from_pandas_edgelist(real_flows, source='source', target='target', edge_attr='flow_volume', create_using=nx.DiGraph())

print(f"Graph constructed with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
cycles_removed = 0
while True:
    try:
        cycle = nx.find_cycle(G, orientation='original')
        G.remove_edge(cycle[0][0], cycle[0][1])
        cycles_removed += 1
        if cycles_removed % 100 == 0:
            print(f"Removed {cycles_removed} cycles so far...")
    except nx.NetworkXNoCycle:
        print(f"Cycle removal complete. Total removed: {cycles_removed}")
        break

battery_node_ids = nodes_df[nodes_df['type'].astype(str).str.lower().isin(stages_dict['battery'])]['node_id'].unique()
print(f"Processing {len(battery_node_ids)} battery nodes...")
print(f"Number of battery nodes in DAG: {sum([1 for n in battery_node_ids if n in G.nodes])}")

print("Precomputing node ratios and topological order...")
for node in G.nodes():
    out_edges = list(G.out_edges(node, data=True))
    total_out = sum(edge_data.get('flow_volume', 0) for _, _, edge_data in out_edges if not pd.isna(edge_data.get('flow_volume', 0)))
    for _, v, edge_data in out_edges:
        if total_out > 0:
            G[node][v]['flow_ratio'] = edge_data.get('flow_volume', 0) / total_out
        else:
            G[node][v]['flow_ratio'] = 0.0

topo_order_reversed = list(nx.topological_sort(G))
topo_order_reversed.reverse()

tree_list = []
for battery_node_id in battery_node_ids:
    if battery_node_id not in G.nodes:
        continue
    fractions = compute_flow_fractions(G, battery_node_id, topo_order_reversed, vol_attr='flow_volume')
    adjusted_flows = real_flows.copy()
    fractions_series = pd.Series(fractions)
    adjusted_flows['adj_vol'] = adjusted_flows['flow_volume'] * adjusted_flows['target'].map(fractions_series).fillna(0)
    upstream_tree = adjusted_flows[adjusted_flows['adj_vol'] > 0].copy()
    upstream_tree['battery_node_id'] = battery_node_id
    tree_list.append(upstream_tree)

all_trees = pd.concat(tree_list)
print(f"Generated {len(all_trees)} fraction rows. Computing percentages...")

converted_tree = all_trees.merge(unit_conversion[['type', 'edge_conversion']], left_on='type_source', right_on='type', how='left')
converted_tree['adj_vol_lithium'] = converted_tree['adj_vol'] * converted_tree['edge_conversion']
converted_tree['stage_source'] = converted_tree['stage_source'].astype(str).str.lower()
converted_tree = converted_tree.rename(columns={'source':'Node ID', 'country_source':'Country', 'stage_source':'Supply stage', 'type_source':'Type', 'edge_type':'Product', 'adj_vol':'Product mass (t)', 'adj_vol_lithium': 'Lithium equivalent (t)'})

manufacturer_total = converted_tree.groupby('battery_node_id')['Lithium equivalent (t)'].sum().reset_index()
manufacturer_total.rename(columns={'Lithium equivalent (t)': 'total_lithium'}, inplace=True)
percentage_df = converted_tree.merge(manufacturer_total, on='battery_node_id')

battery_reliance = percentage_df.merge(nodes_df[['node_id', 'name', 'country']], left_on='battery_node_id', right_on='node_id', how='left', suffixes=('', '_battery')).rename(columns={'name': 'battery_name', 'country': 'battery_country'})

print("DONE. Preview:")
print(battery_reliance.head())
