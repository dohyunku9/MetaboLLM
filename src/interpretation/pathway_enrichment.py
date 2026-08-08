"""
Pathway Enrichment Analysis
============================
Uses GNNExplainer node importance rankings to identify pathways enriched
among top-ranked metabolites via permutation test.

Output (saved to gnn/explain/):
  pathway_enrichment.xlsx  — per-pathway enrichment statistics
"""

import os
import argparse
import random
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
TOP_K_LIST       = [50, 100]  # top-k values to evaluate
MIN_PATHWAY_SIZE = 5     # pathways with fewer data-metabolites are excluded
N_PERMUTATIONS   = 10000  # permutation test iterations

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# case-independent reference DBs
PATHWAYS_PATH  = os.path.join(BASE_DIR, "data", "metabolite_db", "combined_pathways_deduped.parquet")
COMPOUNDS_PATH = os.path.join(BASE_DIR, "data", "metabolite_db", "combined_compounds.parquet")
# case-dependent (resolved by configure())
EXPLAIN_DIR = DATASET_DIR = OUTPUT_DIR = None
NODE_CSV = PARQUET_PATH = None


def configure(case):
    """Resolve case-dependent input/output paths (case 1 or 2)."""
    global EXPLAIN_DIR, DATASET_DIR, OUTPUT_DIR, NODE_CSV, PARQUET_PATH
    tag = f"case{case}"
    EXPLAIN_DIR = os.path.join(BASE_DIR, "results", "gin", "explain", tag)
    DATASET_DIR = os.path.join(BASE_DIR, "data", "dataset", tag)
    OUTPUT_DIR = EXPLAIN_DIR
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    NODE_CSV = os.path.join(EXPLAIN_DIR, "gnnexplainer_node_importance.csv")
    PARQUET_PATH = os.path.join(DATASET_DIR, "final_input_df.parquet")


# ---------------------------------------------------------------------------
# Step 2: Build ID → compound row index lookup from combined_compounds
# ---------------------------------------------------------------------------

def build_id_lookup(compounds_path: str) -> dict:
    """Returns {any_database_id: row_index} for all IDs in combined_compounds."""
    cdf = pd.read_parquet(compounds_path, columns=["kegg_id", "pubchem_id", "hmdb_id"])
    id_to_cidx = {}

    for idx, row in cdf.iterrows():
        if pd.notna(row["kegg_id"]) and str(row["kegg_id"]) != "None":
            id_to_cidx[str(row["kegg_id"]).strip()] = idx
        if pd.notna(row["pubchem_id"]) and str(row["pubchem_id"]) != "None":
            id_to_cidx[str(row["pubchem_id"]).strip()] = idx
        hmdb_val = row["hmdb_id"]
        if hmdb_val is not None:
            ids = hmdb_val if hasattr(hmdb_val, "__iter__") and not isinstance(hmdb_val, str) else [hmdb_val]
            for hid in ids:
                if pd.notna(hid) and str(hid) not in ("None", "nan"):
                    id_to_cidx[str(hid).strip()] = idx

    return id_to_cidx


# ---------------------------------------------------------------------------
# Step 3: Map each node (from the node importance ranking) to combined-compound
# indices, using its own KEGG/HMDB/PubChem columns. Unit = node_index.
# ---------------------------------------------------------------------------

def map_nodes_to_compounds(node_df: pd.DataFrame, id_to_cidx: dict) -> dict:
    """Returns {node_index: set(compound_row_indices)}."""
    node_to_cset = {}
    for _, row in node_df.iterrows():
        cset = set()
        for db_col in ("kegg", "hmdb", "pubchem"):
            val = row.get(db_col)
            if val is None or (isinstance(val, float) and pd.isna(val)):
                continue
            raw_id = str(val).strip()
            if raw_id and raw_id not in ("None", "nan"):
                cidx = id_to_cidx.get(raw_id)
                if cidx is not None:
                    cset.add(cidx)
        node_to_cset[row["node_index"]] = cset
    return node_to_cset


# ---------------------------------------------------------------------------
# Step 4: Map each pathway to a set of mts (restricted to our data)
# mt is "in pathway" if any of its compound indices overlaps the pathway's compounds.
# Counting is purely in mt space so units are consistent throughout.
# ---------------------------------------------------------------------------

def map_pathways(
    pathways_path: str,
    id_to_cidx: dict,
    mt_to_cset: dict,
) -> pd.DataFrame:
    """
    Returns a DataFrame with columns:
      smpdb_id, kegg_map_id, name, pathway_mt_set
    pathway_mt_set: set of mt values (from our data) that belong to this pathway.
    Only pathways with pathway_size_in_data >= MIN_PATHWAY_SIZE are kept.
    """
    pdf = pd.read_parquet(pathways_path)

    records = []
    for _, row in pdf.iterrows():
        # Build the pathway's compound index set
        pcset = set()
        for col in ("kegg_id", "pubchem_id", "hmdb_id"):
            val = row[col]
            if val is None:
                continue
            ids = val if hasattr(val, "__iter__") and not isinstance(val, str) else [val]
            for raw_id in ids:
                if pd.notna(raw_id) and str(raw_id) not in ("None", "nan"):
                    cidx = id_to_cidx.get(str(raw_id).strip())
                    if cidx is not None:
                        pcset.add(cidx)

        # mt belongs to pathway if any of its compound indices is in the pathway
        mt_set = {mt for mt, cset in mt_to_cset.items() if cset & pcset}

        if len(mt_set) >= MIN_PATHWAY_SIZE:
            records.append({
                "smpdb_id":       row.get("smpdb_id"),
                "kegg_map_id":    row.get("kegg_map_id"),
                "name":           row.get("name"),
                "pathway_mt_set": mt_set,
            })

    print(f"  Pathways with size >= {MIN_PATHWAY_SIZE}: {len(records)}")

    # Deduplicate by mt_set: pathways that project to the same mts in our data
    # are indistinguishable in enrichment analysis and must be merged.
    mt_key_to_group: dict = {}
    for rec in records:
        key = frozenset(rec["pathway_mt_set"])
        mt_key_to_group.setdefault(key, []).append(rec)

    merged = []
    n_extra = 0
    for group in mt_key_to_group.values():
        if len(group) == 1:
            merged.append(group[0])
        else:
            n_extra += len(group) - 1
            # Flatten and sort all constituent names/ids (handles already-merged values from parquet dedup)
            all_names  = sorted({n for r in group for n in r["name"].split(" / ")})
            all_smpdb  = sorted({i for r in group for raw in [r.get("smpdb_id")]   if raw for i in raw.split(" / ")})
            all_kegg   = sorted({i for r in group for raw in [r.get("kegg_map_id")] if raw for i in raw.split(" / ")})
            rep = group[0].copy()
            rep["name"]        = " / ".join(all_names)
            rep["smpdb_id"]    = " / ".join(all_smpdb)  if all_smpdb else None
            rep["kegg_map_id"] = " / ".join(all_kegg)   if all_kegg  else None
            merged.append(rep)

    if n_extra:
        print(f"  mt_set duplicates removed: {n_extra} rows → {len(merged)} unique pathways")

    return pd.DataFrame(merged)


# ---------------------------------------------------------------------------
# Step 5-7: Compute enrichment metrics, permutation p-value, BH q-value
# All counts are in mt space: units are consistent throughout.
# ---------------------------------------------------------------------------

def compute_enrichment(
    pathway_df: pd.DataFrame,
    top_k_mts: list,
    all_mts: list,
    mt_to_score: dict,
) -> pd.DataFrame:

    top_k_set = set(top_k_mts)
    n_total   = len(all_mts)   # background = all ranked mts (590)

    results = []
    for _, row in pathway_df.iterrows():
        pmt_set = row["pathway_mt_set"]
        size    = len(pmt_set)

        overlap_mts  = pmt_set & top_k_set
        overlap      = len(overlap_mts)
        top_k_prop   = overlap / len(top_k_mts)
        bg_ratio     = size / n_total
        enrich_ratio = (top_k_prop / bg_ratio) if bg_ratio > 0 else 0.0

        all_scores     = [mt_to_score[mt] for mt in pmt_set if mt in mt_to_score]
        mean_score_all = float(np.mean(all_scores)) if all_scores else 0.0

        ovl_scores     = [mt_to_score[mt] for mt in overlap_mts if mt in mt_to_score]
        mean_score_ovl = float(np.mean(ovl_scores)) if ovl_scores else 0.0

        results.append({
            "name":                    row["name"],
            "smpdb_id":                row["smpdb_id"],
            "kegg_map_id":             row["kegg_map_id"],
            "pathway_size_in_data":    size,
            "overlap_with_top_k":      overlap,
            "enrichment_ratio":        enrich_ratio,
            "mean_importance_pathway": mean_score_all,
            "mean_importance_overlap": mean_score_ovl,
            "_pmt_set":                pmt_set,
        })

    # Permutation test: sample exactly len(top_k_mts) mts each time → same unit as observed
    k = len(top_k_mts)
    print(f"  Running {N_PERMUTATIONS} permutations (k={k}) for {len(results)} pathways...")
    random.seed(42)
    perm_counts = np.zeros(len(results), dtype=int)

    for _ in range(N_PERMUTATIONS):
        rand_set = set(random.sample(all_mts, k))
        for i, r in enumerate(results):
            if len(r["_pmt_set"] & rand_set) >= r["overlap_with_top_k"]:
                perm_counts[i] += 1

    for i, r in enumerate(results):
        r["p_value"] = (perm_counts[i] + 1) / (N_PERMUTATIONS + 1)

    out_df = pd.DataFrame(results).drop(columns=["_pmt_set"])
    out_df = out_df.sort_values(
        ["p_value", "enrichment_ratio"], ascending=[True, False]
    ).reset_index(drop=True)
    out_df.insert(0, "rank", out_df.index + 1)
    return out_df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Pathway enrichment from GIN node importance")
    ap.add_argument("--case", type=int, default=1, choices=[1, 2])
    args = ap.parse_args()
    configure(args.case)

    print("=== Pathway Enrichment Analysis ===")
    print(f"  TOP_K_LIST={TOP_K_LIST}, MIN_PATHWAY_SIZE={MIN_PATHWAY_SIZE}, N_PERMUTATIONS={N_PERMUTATIONS}\n")

    # Load node ranking (unit = node_index)
    node_df = pd.read_csv(NODE_CSV).sort_values("importance_mean", ascending=False)
    all_mts = node_df["node_index"].tolist()
    mt_to_score = dict(zip(node_df["node_index"], node_df["importance_mean"]))
    print(f"[1] Loaded {len(all_mts)} ranked nodes.")

    # Build ID lookup
    print("[2] Building compound ID lookup from combined_compounds...")
    id_to_cidx = build_id_lookup(COMPOUNDS_PATH)
    print(f"    Lookup size: {len(id_to_cidx):,} IDs")

    # Map nodes → combined-compound index sets (via their own KEGG/HMDB/PubChem)
    mt_to_cset = map_nodes_to_compounds(node_df, id_to_cidx)
    print(f"[3] Data nodes mapped to combined-compound indices.")

    # Map pathways → node sets (done once; independent of TOP_K)
    print("[4] Mapping pathways to node sets...")
    if not os.path.exists(PATHWAYS_PATH):
        raise SystemExit(
            f"Deduplicated pathways not found: {PATHWAYS_PATH}\n"
            "  Build it first: python src/interpretation/deduplicate_pathways.py\n"
            "  (that step needs the knowledge base: "
            "python src/llm/data/fetch_data.py --subset db)"
        )
    pathway_df = map_pathways(PATHWAYS_PATH, id_to_cidx, mt_to_cset)

    # Enrichment for each TOP_K value → one sheet each
    out_path = os.path.join(OUTPUT_DIR, "pathway_enrichment.xlsx")
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for k in TOP_K_LIST:
            print(f"\n[6] Computing enrichment for Top-{k}...")
            top_k_mts = all_mts[:k]
            result_df = compute_enrichment(pathway_df, top_k_mts, all_mts, mt_to_score)
            result_df.to_excel(writer, sheet_name=f"Top{k}", index=False)
            sig = (result_df["p_value"] < 0.05).sum()
            print(f"    Pathways: {len(result_df)}, significant (p < 0.05): {sig}")

    print(f"\n[7] Saved: {out_path}  ({len(TOP_K_LIST)} sheets: {', '.join(f'Top{k}' for k in TOP_K_LIST)})")


if __name__ == "__main__":
    main()
