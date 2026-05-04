import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to sys.path (3 levels up: BACI/ -> new_figures/ -> project root)
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from locking_sankey.utils import load_local_csv

# Output goes to the same folder as this script (new_figures/BACI/)
OUTPUT_DIR = Path(__file__).parent

def recreate_baci_validation(year="2023"):
    print(f"--- Recreating BACI Validation Plot | Year: {year} ---")

    # Load Model Data
    nodes = load_local_csv("benchmark_nodes.csv")
    edges = load_local_csv("benchmark_edges.csv")

    if nodes is None or edges is None:
        print("Data files not found.")
        return

    # Country Normalization Map (Alignment between Model names and ISO-3)
    COUNTRY_MAP = {
        'Argentina': 'ARG', 'Australia': 'AUS', 'Bolivia': 'BOL', 'Brazil': 'BRA',
        'Canada': 'CAN', 'Chile': 'CHL', 'China': 'CHN', 'Germany': 'DEU',
        'United Kingdom': 'GBR', 'Japan': 'JPN', 'South Korea': 'KOR',
        'Namibia': 'NAM', 'Nigeria': 'NGA', 'Poland': 'POL', 'Portugal': 'PRT',
        'Russia': 'RUS', 'Rwanda': 'RWA', 'Taiwan': 'TWN', 'United States': 'USA',
        'USA': 'USA', 'Vietnam': 'VNM', 'South Africa': 'ZAF', 'Zimbabwe': 'ZWE',
        'Hungary': 'HUN', 'Malaysia': 'MYS', 'Singapore': 'SGP', 'Czechia': 'CZE',
        'Thailand': 'THA', 'France': 'FRA', 'Taiwan, Province of China': 'TWN',
        'Turkey': 'TUR', 'India': 'IND', 'Italy': 'ITA', 'Sweden': 'SWE',
        'Finland': 'FIN', 'Norway': 'NOR', 'Austria': 'AUT', 'Belgium': 'BEL',
        'Netherlands': 'NLD', 'Spain': 'ESP'
    }

    def normalize_country(c):
        if not isinstance(c, str): return c
        c = c.strip()
        # Handle some common variations
        if c == 'United States': return 'USA'
        if 'Taiwan' in c: return 'TWN'
        return COUNTRY_MAP.get(c, c)

    nodes['country'] = nodes['country'].apply(normalize_country)

    # Add endUse nodes to match the total flow
    endUse_nodes = load_local_csv("end_use_nodes.csv")
    if endUse_nodes is not None:
        endUse_nodes['country'] = endUse_nodes['country'].apply(normalize_country)
        nodes_df = pd.concat([nodes, endUse_nodes], ignore_index=True)
    else:
        nodes_df = nodes.copy()

    if "source" not in edges.columns: edges = edges.rename(columns={"source_ids": "source"})
    if "target" not in edges.columns: edges = edges.rename(columns={"target_ids": "target"})
    edges["source"] = pd.to_numeric(edges["source"], errors='coerce')
    edges["target"] = pd.to_numeric(edges["target"], errors='coerce')

    volume_col = year if year in edges.columns else "flow_volume"
    LCE_TO_LI = 0.187883

    # Convert Model Volume to Lithium Metal Weight (t Li)
    edges["2023_volume"] = edges[volume_col] * LCE_TO_LI

    stages_dict = {
        "mining": ["Brine", "Spodumene", "Mica", "Pegmatite"],
        "carbonate": ["Lithium Carbonate"],
        "hydroxide": ["Lithium Hydroxide"],
        "cathode": [
            "NCM mid nickel", "LFP", "4V Ni or Mn based", "NCA",
            "NCM high nickel", "LCO", "NCM low nickel", "5V Mn based",
        ],
        "battery": [
            "Cylindrical", "Pouch", "Cylindrical, Pouch", "Pouch, Prismatic",
            "Prismatic", "Cylindrical, Prismatic", "Cylindrical, Pouch, Prismatic",
        ],
        "end_use": ["EV", "ESS", "Portable"],
    }

    # Enrich with Node Metadata
    node_meta = nodes_df[["node_id", "stage", "type", "country", "company"]].copy()

    enriched = edges.merge(
        node_meta, left_on="source", right_on="node_id", suffixes=('', '_src_meta')
    ).rename(columns={
        "stage": "stage_src", "type_src_meta": "type_source",
        "country": "country_source", "company": "company_src"
    }).drop(columns="node_id")

    enriched = enriched.merge(
        node_meta, left_on="target", right_on="node_id", suffixes=('', '_tgt_meta')
    ).rename(columns={
        "stage": "stage_target", "type_tgt_meta": "type_target",
        "country": "country_target", "company": "company_tgt"
    }).drop(columns="node_id")

    if "type_source" not in enriched.columns and "type_src_meta" not in enriched.columns:
        if "type" in enriched.columns:
            enriched = enriched.rename(columns={"type": "type_source"})
    if "stage_src" not in enriched.columns:
        if "stage" in enriched.columns:
            enriched = enriched.rename(columns={"stage": "stage_src"})

    country_flows = (
        enriched[["stage_src", "type_source", "stage_target", "country_source", "country_target", "2023_volume"]]
        .groupby(["stage_src", "type_source", "stage_target", "country_source", "country_target"])
        .sum()
        .reset_index()
    )

    country_flows_filt = country_flows[
        [i in ["Lithium Carbonate", "Lithium Hydroxide"] for i in country_flows["type_source"]]
    ][["country_source", "country_target", "type_source", "stage_target", "2023_volume"]]

    country_flows_filt = country_flows_filt[country_flows_filt["2023_volume"] > 0.187883]

    # Load BACI data (Portable Lookup)
    def get_baci_root():
        # Find 'CCML Research' by climbing up from the current file's location
        curr = Path(__file__).resolve()
        for parent in curr.parents:
            if parent.name == "CCML Research":
                return parent / "Files_Locally" / "raw" / "baci"
        # Fallback to local sibling search if not in a folder named 'CCML Research'
        return Path(__file__).resolve().parent.parent.parent.parent / "Files_Locally" / "raw" / "baci"

    baci_dir = get_baci_root()
    baci_country_codes_path = baci_dir / "country_codes_V202501.csv"
    baci_data_path = baci_dir / "BACI_HS22_Y2023_V202501.csv"
    
    if not baci_dir.exists():
        print(f"Warning: BACI directory not found at {baci_dir}")
        return

    if not baci_country_codes_path.exists() or not baci_data_path.exists():
        print(f"Error: BACI data files not found locally at {baci_dir}")
        return

    baci_country_codes = pd.read_csv(baci_country_codes_path)
    baci_data = pd.read_csv(baci_data_path)

    hs_codes = {"Lithium Carbonate": 283691, "Lithium Hydroxide": 282520}
    baci_filt = baci_data[baci_data["t"] == int(year)]
    baci_filt = baci_filt[baci_filt["k"].isin(hs_codes.values())].copy()

    baci_filt = baci_filt.merge(
        baci_country_codes[["country_code", "country_iso3"]],
        left_on="i", right_on="country_code",
    ).rename(columns={"country_iso3": "country_source"})

    baci_filt = baci_filt.merge(
        baci_country_codes[["country_code", "country_iso3"]],
        left_on="j", right_on="country_code",
    ).rename(columns={"country_iso3": "country_target"})

    baci_filt["k"] = baci_filt["k"].map({v: k for k, v in hs_codes.items()})

    # Convert physical tonnes (q) to t Li
    baci_filt.loc[baci_filt["k"] == "Lithium Carbonate", "q"] = baci_filt["q"] * 0.187883
    baci_filt.loc[baci_filt["k"] == "Lithium Hydroxide",  "q"] = baci_filt["q"] * 0.165

    baci_filt = baci_filt[["country_source", "country_target", "k", "v", "q"]]

    unmatched_baci = country_flows_filt.merge(
        baci_filt,
        left_on=["country_source", "country_target", "type_source"],
        right_on=["country_source", "country_target", "k"],
        how="outer",
    )
    unmatched_baci = unmatched_baci[unmatched_baci["type_source"].isna()]

    direct_comparison = country_flows_filt.merge(
        baci_filt,
        left_on=["country_source", "country_target", "type_source"],
        right_on=["country_source", "country_target", "k"],
        how="left",
    )
    direct_comparison["flow_type"] = np.where(
        direct_comparison["country_source"] == direct_comparison["country_target"], 0, 1
    )

    df = direct_comparison.copy()
    df["label"] = df["country_source"] + " -> " + df["country_target"]
    df = df.sort_values(by="2023_volume", ascending=False)

    # --- Plotting ---
    fig, axes = plt.subplots(3, 1, figsize=(10, 15))
    stage_colors = {"hydroxide": "#4C72B0", "processing": "#4C72B0", "cathode": "#55A868"}

    def plot_subplot(ax, df_sub, title):
        df_sub = df_sub.copy()
        pivot_vol = df_sub.pivot_table(index="label", columns="stage_target", values="2023_volume", aggfunc="sum")
        pivot_vol = pivot_vol.fillna(0)
        q_vals = df_sub.groupby("label")["q"].first()
        agg = df_sub.groupby("label").agg(total_vol=("2023_volume", "sum"), flow_type=("flow_type", "first"))
        sorted_idx = agg.sort_values(by=["flow_type", "total_vol"], ascending=[True, False]).index
        pivot_vol = pivot_vol.reindex(sorted_idx, fill_value=0)
        q_vals = q_vals.reindex(sorted_idx).fillna(0)
        x = np.arange(len(sorted_idx))
        bar_width = 0.35
        bottoms = np.zeros(len(sorted_idx))
        for stage in pivot_vol.columns:
            ax.bar(x - bar_width / 2, pivot_vol[stage].values, bar_width, bottom=bottoms,
                   label=stage, color=stage_colors.get(stage, "lightgray"))
            bottoms += pivot_vol[stage].values
        ax.bar(x + bar_width / 2, q_vals.values, bar_width, label="BACI", color="grey")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(sorted_idx, rotation=45, ha="right")
        ax.set_ylabel(f"{year} volume (t Li)")
        ax.set_yscale("log")
        ax.set_ylim(1, 1e6)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, which="major", linestyle="--", linewidth=0.5, color="black")
        ax.tick_params(axis="x", labelsize=8)
        ax.legend(loc="upper right")
        
        num_internal = sum(agg.loc[sorted_idx, "flow_type"] == 0)
        return num_internal

    df_hydroxide = df[df["type_source"] == "Lithium Hydroxide"].copy()
    num_internal_hydro = plot_subplot(axes[1], df_hydroxide, "Lithium Hydroxide")
    if num_internal_hydro > 0:
        axes[1].vlines(x=num_internal_hydro - 0.5, ymin=0, ymax=1e6, color="k", linestyle="--")

    # Export Lithium Hydroxide CSV
    hydro_export = df_hydroxide.groupby("label").agg(
        Measured_Volume_t_Li=("2023_volume", "sum"),
        BACI_q_t_Li=("q", "first"),
        flow_type=("flow_type", "first")
    ).sort_values(by=["flow_type", "Measured_Volume_t_Li"], ascending=[True, False]).drop(columns="flow_type").reset_index()
    hydro_export["Difference"] = hydro_export["BACI_q_t_Li"] - hydro_export["Measured_Volume_t_Li"]
    hydro_export.to_csv(OUTPUT_DIR / "Lithium_Hydroxide_BACI_Comparison.csv", index=False)

    df_carbonate = df[df["type_source"] == "Lithium Carbonate"].copy()
    num_internal_carb = plot_subplot(axes[0], df_carbonate, "Lithium Carbonate")
    if num_internal_carb > 0:
        axes[0].vlines(x=num_internal_carb - 0.5, ymin=0, ymax=1e6, color="k", linestyle="--")

    # Export Lithium Carbonate CSV
    carb_export = df_carbonate.groupby("label").agg(
        Measured_Volume_t_Li=("2023_volume", "sum"),
        BACI_q_t_Li=("q", "first"),
        flow_type=("flow_type", "first")
    ).sort_values(by=["flow_type", "Measured_Volume_t_Li"], ascending=[True, False]).drop(columns="flow_type").reset_index()
    carb_export["Difference"] = carb_export["BACI_q_t_Li"] - carb_export["Measured_Volume_t_Li"]
    carb_export.to_csv(OUTPUT_DIR / "Lithium_Carbonate_BACI_Comparison.csv", index=False)

    ub = unmatched_baci.sort_values("q", ascending=False).copy()
    ub["label"] = ub["country_source"] + " -> " + ub["country_target"]
    ub = ub[ub["q"] > 250 * 0.187883]
    pivot_q = ub.pivot(index="label", columns="k", values="q")
    for col in ["Lithium Carbonate", "Lithium Hydroxide"]:
        if col not in pivot_q.columns:
            pivot_q[col] = np.nan
    pivot_q = pivot_q.sort_values(by=["Lithium Carbonate", "Lithium Hydroxide"], ascending=False)
    x = np.arange(len(pivot_q))
    bar_width = 0.35
    axes[2].bar(x - bar_width / 2, pivot_q["Lithium Carbonate"], bar_width, label="Lithium Carbonate", color="#8B0000")
    axes[2].bar(x + bar_width / 2, pivot_q["Lithium Hydroxide"], bar_width, label="Lithium Hydroxide", color="#CD853F")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(pivot_q.index, rotation=45, ha="right")
    axes[2].set_ylabel(f"{year} volume (t Li)")
    axes[2].set_yscale("log")
    axes[2].set_ylim(1, 1e6)
    axes[2].set_axisbelow(True)
    axes[2].yaxis.grid(True, which="major", linestyle="--", linewidth=0.5, color="black")
    axes[2].tick_params(axis="x", labelsize=8)
    axes[2].set_title("Unmatched flows from BACI")
    axes[2].legend(loc="upper right")

    # Export Unmatched Flows CSV
    unmatched_export = pivot_q.reset_index().rename(columns={
        "Lithium Carbonate": "BACI_q_t_Li_Carbonate",
        "Lithium Hydroxide": "BACI_q_t_Li_Hydroxide"
    })
    unmatched_export["Measured_Volume_t_Li"] = 0
    unmatched_export["Difference_Carbonate"] = unmatched_export["BACI_q_t_Li_Carbonate"] - unmatched_export["Measured_Volume_t_Li"]
    unmatched_export["Difference_Hydroxide"] = unmatched_export["BACI_q_t_Li_Hydroxide"] - unmatched_export["Measured_Volume_t_Li"]
    unmatched_export.to_csv(OUTPUT_DIR / "Unmatched_Flows_BACI_Comparison.csv", index=False)

    plt.tight_layout()

    # Save all outputs to new_figures/BACI/
    fig.savefig(OUTPUT_DIR / "result_baci_validation_2023.png", bbox_inches="tight", dpi=300)
    fig.savefig(OUTPUT_DIR / "result_baci_validation_2023.pdf", format="pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUTPUT_DIR / "result_baci_validation_2023.eps", format="eps", bbox_inches="tight", dpi=300)

    print(f"Saved plots to {OUTPUT_DIR}")

    # Export specific manuscript claims
    export_graph_2_claims(direct_comparison, baci_filt, country_flows_filt, unmatched_baci, year)

def export_graph_2_claims(direct_comparison, baci_filt, country_flows_filt, unmatched_baci, year):
    output_path = Path("new_figures/claims_export/graph_2_claims.txt")
    output_path.parent.mkdir(exist_ok=True)
    
    with open(output_path, "w") as f:
        f.write(f"GRAPH: 2 — BACI validation figure\n\n")
        
        # Helper for common filters
        international = direct_comparison[direct_comparison["flow_type"] == 1]
        
        # 1. Carbonate Inter-country
        carb_intl = international[international["type_source"] == "Lithium Carbonate"]
        mapped_carb = carb_intl["2023_volume"].sum()
        baci_carb = carb_intl["q"].sum()
        f.write(f"CLAIM: For overlapping inter-country flows, mapped lithium carbonate flow is 17% greater than BACI.\n")
        f.write(f"* mapped carbonate total: {mapped_carb:.1f} t Li\n")
        f.write(f"* BACI carbonate total: {baci_carb:.1f} t Li\n")
        f.write(f"* absolute difference: {mapped_carb - baci_carb:.1f} t Li\n")
        f.write(f"* percentage difference: {(mapped_carb / baci_carb - 1) * 100 if baci_carb > 0 else 0:.1f}%\n\n")
        
        # 2. Hydroxide Inter-country
        hyd_intl = international[international["type_source"] == "Lithium Hydroxide"]
        mapped_hyd = hyd_intl["2023_volume"].sum()
        baci_hyd = hyd_intl["q"].sum()
        f.write(f"CLAIM: For overlapping inter-country flows, mapped lithium hydroxide flow is 56% lower than BACI.\n")
        f.write(f"* mapped hydroxide total: {mapped_hyd:.1f} t Li\n")
        f.write(f"* BACI hydroxide total: {baci_hyd:.1f} t Li\n")
        f.write(f"* absolute difference: {mapped_hyd - baci_hyd:.1f} t Li\n")
        f.write(f"* percentage difference: {(mapped_hyd / baci_hyd - 1) * 100 if baci_hyd > 0 else 0:.1f}%\n\n")
        
        # 3. China-to-Korea Hydroxide
        ck_hyd = baci_filt[(baci_filt["country_source"] == "CHN") & (baci_filt["country_target"] == "KOR") & (baci_filt["k"] == "Lithium Hydroxide")]
        baci_ck = ck_hyd["q"].sum()
        mapped_ck = country_flows_filt[(country_flows_filt["country_source"] == "CHN") & (country_flows_filt["country_target"] == "KOR") & (country_flows_filt["type_source"] == "Lithium Hydroxide")]["2023_volume"].sum()
        f.write(f"CLAIM: The hydroxide difference is largely associated with a greater China-to-Korea hydroxide flow in BACI.\n")
        f.write(f"* China->Korea hydroxide value in BACI: {baci_ck:.1f} t Li\n")
        f.write(f"* mapped value for that corridor: {mapped_ck:.1f} t Li\n\n")
        
        # 4. Russia Carbonate Sources
        rus_sources = baci_filt[(baci_filt["country_target"] == "RUS") & (baci_filt["k"] == "Lithium Carbonate")]
        f.write(f"CLAIM: In BACI, Russia sources lithium carbonate from Bolivia and Brazil exclusively and not Chile or Argentina.\n")
        for _, row in rus_sources.iterrows():
            f.write(f"* {row['country_source']} -> RUS: {row['q']:.1f} t Li\n")
        f.write("\n")
        
        # 5. Missing flows to Taiwan and Poland
        f.write(f"CLAIM: Some mapped country-pair flows do not appear in BACI, including flows to Taiwan and Poland.\n")
        missing = direct_comparison[direct_comparison["q"].isna() | (direct_comparison["q"] == 0)]
        for target in ["TWN", "POL"]:
            t_missing = missing[missing["country_target"] == target]
            for _, row in t_missing.iterrows():
                f.write(f"* mapped {row['country_source']} -> {target} ({row['type_source']}): {row['2023_volume']:.1f} t Li (missing in BACI)\n")
        f.write("\n")
        
        # 6. Internat vs Domestic Carbonate
        all_carb = country_flows_filt[country_flows_filt["type_source"] == "Lithium Carbonate"]
        global_carb = all_carb["2023_volume"].sum()
        internal_carb = all_carb[all_carb["country_source"] == all_carb["country_target"]]["2023_volume"].sum()
        f.write(f"CLAIM: 57% of lithium carbonate globally does not cross international borders.\n")
        f.write(f"* internal carbonate total: {internal_carb:.1f} t Li\n")
        f.write(f"* global carbonate total: {global_carb:.1f} t Li\n")
        f.write(f"* internal share: {internal_carb / global_carb * 100 if global_carb > 0 else 0:.1f}%\n\n")
        
        # 7. Internat vs Domestic Hydroxide
        all_hyd = country_flows_filt[country_flows_filt["type_source"] == "Lithium Hydroxide"]
        global_hyd = all_hyd["2023_volume"].sum()
        internal_hyd = all_hyd[all_hyd["country_source"] == all_hyd["country_target"]]["2023_volume"].sum()
        f.write(f"CLAIM: 70% of lithium hydroxide globally does not cross international borders.\n")
        f.write(f"* internal hydroxide total: {internal_hyd:.1f} t Li\n")
        f.write(f"* global hydroxide total: {global_hyd:.1f} t Li\n")
        f.write(f"* internal share: {internal_hyd / global_hyd * 100 if global_hyd > 0 else 0:.1f}%\n\n")
        
        # 8. China Internal Carbonate
        chn_int_carb = all_carb[(all_carb["country_source"] == "CHN") & (all_carb["country_target"] == "CHN")]["2023_volume"].sum()
        f.write(f"CLAIM: Internal flows in China alone represent 45% of all lithium carbonate flows globally.\n")
        f.write(f"* China internal carbonate total: {chn_int_carb:.1f} t Li\n")
        f.write(f"* global carbonate total: {global_carb:.1f} t Li\n")
        f.write(f"* China internal share: {chn_int_carb / global_carb * 100 if global_carb > 0 else 0:.1f}%\n\n")
        
        # 9. Europe flows in BACI but not mapped
        europe = ["AUT", "BEL", "BGR", "HRV", "CYP", "CZE", "DNK", "EST", "FIN", "FRA", "DEU", "GRC", "HUN", "IRL", "ITA", "LVA", "LTU", "LUX", "MLT", "NLD", "POL", "PRT", "ROU", "SVK", "SVN", "ESP", "SWE"]
        baci_only_eu = unmatched_baci[unmatched_baci["country_target"].isin(europe)].copy()
        f.write(f"CLAIM: Many flows to European countries are present in BACI but not in the facility-level mapping, although all are <4 kt.\n")
        f.write(f"* max of them: {baci_only_eu['q'].max():.1f} t Li\n")
        f.write(f"* count: {len(baci_only_eu)}\n")
        for _, row in baci_only_eu.sort_values("q", ascending=False).head(10).iterrows():
             f.write(f"  - {row['country_source']} -> {row['country_target']} ({row['k']}): {row['q']:.1f} t Li\n")
        f.write("\n")
        
        # 10. Chile->China Hydroxide BACI vs China total
        chl_chn_hyd = baci_filt[(baci_filt["country_source"] == "CHL") & (baci_filt["country_target"] == "CHN") & (baci_filt["k"] == "Lithium Hydroxide")]["q"].sum()
        chn_total_hyd = baci_filt[(baci_filt["country_target"] == "CHN") & (baci_filt["k"] == "Lithium Hydroxide")]["q"].sum()
        f.write(f"CLAIM: The Chile-to-China lithium hydroxide flow in BACI is <1% of total hydroxide used in China.\n")
        f.write(f"* Chile->China hydroxide BACI flow: {chl_chn_hyd:.1f} t Li\n")
        f.write(f"* total hydroxide used in China: {chn_total_hyd:.1f} t Li\n")
        f.write(f"* resulting share: {chl_chn_hyd / chn_total_hyd * 100 if chn_total_hyd > 0 else 0:.2f}%\n")

    print("\n--- Summary ---")
    carbs = direct_comparison[direct_comparison["type_source"] == "Lithium Carbonate"].dropna(subset=["q"]).copy()
    if not carbs.empty:
        diff_carb = abs(carbs["2023_volume"].sum() - carbs["q"].sum()) / carbs["2023_volume"].sum()
        print(f"Overall Carbonate Target Volume vs BACI Discrepancy: {diff_carb:.2%}")

    hydros = direct_comparison[direct_comparison["type_source"] == "Lithium Hydroxide"].dropna(subset=["q"]).copy()
    if not hydros.empty:
        diff_hydro = abs(hydros["2023_volume"].sum() - hydros["q"].sum()) / hydros["2023_volume"].sum()
        print(f"Overall Hydroxide Target Volume vs BACI Discrepancy: {diff_hydro:.2%}")

if __name__ == "__main__":
    recreate_baci_validation()
