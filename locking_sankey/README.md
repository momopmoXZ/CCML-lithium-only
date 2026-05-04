# Locking Sankey Pipeline: Adding New Data

This guide explains how to integrate a new supply chain dataset (e.g., a new mineral or a new stage like "End-Use") into the localized `locking_sankey` pipeline.

---

## 1. Data Requirements
The pipeline expects your raw data to be in **Excel (.xlsx or .xlsm)** format. To be compatible with the existing heuristics, your table should ideally contain the following columns:

| Column | Purpose |
| :--- | :--- |
| **Asset Name** | Unique identifier for the facility/site. |
| **Operator** | The company running the site (used for matching). |
| **Primary Project Owner** | The parent company (used for high-confidence ownership matching). |
| **Country** | ISO3 or full name (standardized to ISO3 during preprocessing). |
| **[Year]** | e.g., `2023`, `2025`. Contains the production volume or capacity. |
| **Product Type** | (e.g., "Ore Type", "Category") Used to filter compatible flows. |

---

## 2. Adding Partnership Data & Manual Locks

There are two ways to add connection data (Partnerships) depending on whether you want a broad heuristic match or a precise, volume-locked link.

### Method 1: Manual Flow Rules (Highest Priority)
Use the `manual_flow_rules.csv` (or `.xlsx`) if you have specific data about a known trade link with a fixed volume or percentage.

1.  **Format**: The file uses a shorthand column system:
    *   `[M]`, `[P]`, `[B]`, etc.: Match by **Asset Name**.
    *   `[MO]`, `[PO]`, `[BO]`, etc.: Match by **Company/Owner Name**.
2.  **Units**:
    *   `VI`: (Vertical Integration) Matches 100% of available volume between the identified nodes.
    *   `LCETPA`: Matches a specific volume defined in the year column.
    *   `%`: Matches a percentage of the source's total production.
3.  **Implementation**: Added automatically during `apply_manual_locks()` in `locking.py`.

### Method 1b: The Simple Format (New!)
If you don't want to use the `[M]` / `[P]` stage-specific prefixes, you can use generic column names. The system will automatically search both the **Asset Name** and **Company Name** for a match.

1.  **Format**: Use these generic column headers:
    *   `Partner 1` or `Source`: The upstream facility or company.
    *   `Partner 2` or `Target`: The downstream facility or company.
2.  **Example**:
    | Partner 1 | Partner 2 | 2023 | Units |
    | :--- | :--- | :--- | :--- |
    | Greenbushes | Quinana | 5000 | LCETPA |
    | Albemarle | CHN Refinery | 100 | % |

---

## 5. Key Functions Reference

### `load_all_partnership_data()`
*   Defined in `locking.py`.
*   Reads the `api_` trackers and creates a unified dataframe of global partnerships.

### `apply_manual_locks(...)`
*   Defined in `locking.py`.
*   The first-priority matching logic. It scans `manual_flow_rules` and locks exactly the mass-flow requested before heuristics take over.

### `match_partnership_data(...)`
*   Defined in `graph_assembly.py`.
*   Applies the partnership tracker ranks ($1 \rightarrow 2 \rightarrow 3 \rightarrow 4$) using standardized name matching.
