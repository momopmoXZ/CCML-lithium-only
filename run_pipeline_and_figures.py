import subprocess
import os
import sys
from pathlib import Path

def run_script(script_path):
    """Executes a python script and handles errors."""
    script = Path(script_path)
    if not script.exists():
        print(f" [Error] Script not found: {script_path}")
        return False
    
    print(f"\n>>> Running: {script_path}")
    # We use sys.executable to ensure we use the same environment
    result = subprocess.run([sys.executable, str(script)], cwd=os.getcwd())
    
    if result.returncode == 0:
        print(f" [Success] {script_path} completed.")
        return True
    else:
        print(f" [Failed] {script_path} exited with code {result.returncode}")
        return False

def main():
    # --- CONFIGURATION TOGGLES ---
    PAPER_MODE = False        # Set to True to enable paper mode (restricted heuristics)
    ENFORCE_TYPE_MATCH = True # Set to True to enforce material compatibility in non-Luke stages
    # ----------------------------

    if PAPER_MODE:
        os.environ["CCML_PAPER_MODE"] = "1"
        print(">>> PAPER MODE: ACTIVE")
    else:
        os.environ["CCML_PAPER_MODE"] = "0"
        print(">>> PAPER MODE: DISABLED")

    if ENFORCE_TYPE_MATCH:
        os.environ["CCML_ENFORCE_TYPE"] = "1"
        print(">>> TYPE ENFORCEMENT: ACTIVE")
    else:
        os.environ["CCML_ENFORCE_TYPE"] = "0"
        print(">>> TYPE ENFORCEMENT: DISABLED")

    print("====================================================")
    print(" LITHIUM SUPPLY CHAIN: MASTER REGENERATION SCRIPT")
    print("====================================================\n")

    # 1. CORE PIPELINE (Data Restoration)
    # Why: These MUST run first to generate the node/edge tables.
    pipeline_scripts = [
        "locking_sankey/formatting.py",
        "locking_sankey/graph_assembly.py"
    ]

    # 2. KEY FIGURES & VISUALIZATIONS
    # Why: These use the data generated above to create PDFs, HTML, and PNGs.
    figure_scripts = [
        "new_figures/global_sankey/recreate_global_sankey.py",                 # Global 2023 Sankey
        "new_figures/geopolitical_risk/throughput_percentage.py",    # Geopolitical Risk Stacked Bars
        "new_figures/BACI/BACI.py",                                  # BACI Trade Validation
        "new_figures/global_sankey/country_colored/recreate_global_sankey_country.py", # Country-specific Sankeys
        "new_figures/node_traces/catl_china_trace.py"                # Specific Facility Traces
    ]

    # Step 1: Run Pipeline
    print("--- Phase 1: Rebuilding the Data Pipeline ---")
    for script in pipeline_scripts:
        if not run_script(script):
            print("\n!!! Pipeline failed at Step 1. Stopping execution to prevent invalid figures.")
            sys.exit(1)

    # Step 2: Run Figures
    print("\n--- Phase 2: Regenerating Figures ---")
    success_count = 0
    for script in figure_scripts:
        if run_script(script):
            success_count += 1

    print("\n====================================================")
    print(f" COMPLETED: {success_count}/{len(figure_scripts)} figures updated.")
    print("====================================================")

if __name__ == "__main__":
    main()
