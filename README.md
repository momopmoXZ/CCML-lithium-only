# Facility‑level Lithium Supply‑Chain Mapping

This repository accompanies the article

> **“Is the concentration of battery manufacturing in China an inevitable risk to global lithium‑ion battery supply?”**  
> *Luke Cullen, Baptiste Andrieu, Scott Jeen, André Cabrera Serrenho, Jonathan Cullen*  
> Department of Engineering, University of Cambridge — May 2025

We build the first **facility‑level map of the global lithium supply chain**, tracing material flows from mines to battery plants.  
Although 84 % of cells are assembled in China, our network analysis shows that the most critical disruption points are distributed across Chile, Australia, China and Japan.

---

## Repository layout

```
.
├── locking_sankey/         # Core localized pipeline (formatting + assembly)
│   ├── data/               # Generated node/edge CSVs
│   ├── formatting.py       # Step 1: Clean raw Excel into CSVs
│   └── graph_assembly.py   # Step 2: Build supply chain graph & heuristics
│
├── new_figures/            # Active research visualizations
│   ├── geopolitical_risk/  # Refactored attribution & scaling plots
│   └── BACI/               # Trade validation against UN BACI data
│
├── utils/                  # Name normalization, antialiasing, metadata
├── run_pipeline_and_figures.py # Master script to rerun everything
├── pyproject.toml          # Dependencies
└── .pre-commit-config.yaml # Linting (black, isort, etc.)
```

---

## Setting-up a development environment with **uv**

The project uses **[uv](https://github.com/astral-sh/uv)** — a fast, drop-in replacement for pip + virtualenv + poetry.

### 1 ) Create the virtual environment
```powershell
uv sync
```

### 2 ) Activate the venv
```powershell
.venv\Scripts\activate
```

---

## Running the pipeline

The entire model can be regenerated with a single command:

```powershell
python run_pipeline_and_figures.py
```

This master script executes the following sequence:

1.  **formatting.py** – Reads raw Benchmark Excel files from your local research directory and generates clean intermediate CSVs.
2.  **graph_assembly.py** – Performs multi-stage heuristic matching (Partnerships, Customs, Ownership, and Geographic priority) to build the 2023 global graph.
3.  **Visualization Phase** – Automatically reruns all core figures including the Global Sankey, Geopolitical Risk panels, and BACI validation.

### Customizing the Graph (Simple Mode)
You can manually force links or lock volumes by editing `locking_sankey/manual_flow_rules.csv`.
The system supports a **"Simple Mode"** where you can just specify `Partner 1`, `Partner 2`, and `Flow` without stage prefixes.

---

## Data Requirements

This repository is configured for **Portable Local Processing**. It dynamically finds the raw Benchmark Minerals Intelligence workbooks by looking for a parent folder named:
`CCML Research/Files_Locally/raw/benchmark/`

As long as the repository is kept within the `CCML Research` directory tree, the pipeline will automatically resolve the data paths regardless of the machine's drive name or username.

Required folders: `lithium/`, `cathode/`, `lithium_ion_batteries/`, and `recycling/`.

---

## Citing

If you use the code or methodology, please cite the article above and reference this repository.

---

## Licence

Code: MIT.  
Data: © Benchmark Minerals Intelligence, used under licence; not redistributed here.
