"""
Pathway Deduplication
=====================
Groups pathways in combined_pathways.parquet that share the same canonical
compound set (mapped via combined_compounds.parquet) and merges their names.

Output: data/metabolite_db/combined_pathways_deduped.parquet
Run once after fetching the knowledge base; pathway_enrichment.py reads the output.
"""

import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR       = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REFERENCE_DIR  = os.path.join(BASE_DIR, "data", "metabolite_db")  # case-independent reference DBs
PATHWAYS_PATH  = os.path.join(REFERENCE_DIR, "combined_pathways.parquet")
COMPOUNDS_PATH = os.path.join(REFERENCE_DIR, "combined_compounds.parquet")
OUT_PATH       = os.path.join(REFERENCE_DIR, "combined_pathways_deduped.parquet")


def build_id_lookup(compounds_path: str) -> dict:
    """Same logic as pathway_enrichment.py — returns {any_db_id: row_index}."""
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


def pathway_compound_key(row: pd.Series, id_to_cidx: dict) -> frozenset:
    """Return the canonical compound frozenset for one pathway row."""
    cset = set()
    for col in ("kegg_id", "pubchem_id", "hmdb_id"):
        val = row[col]
        if val is None:
            continue
        ids = val if hasattr(val, "__iter__") and not isinstance(val, str) else [val]
        for raw_id in ids:
            if pd.notna(raw_id) and str(raw_id) not in ("None", "nan"):
                cidx = id_to_cidx.get(str(raw_id).strip())
                if cidx is not None:
                    cset.add(cidx)
    return frozenset(cset)


def first_notnull(series: pd.Series):
    vals = series.dropna()
    return vals.iloc[0] if len(vals) > 0 else None


def join_notnull_sorted(series: pd.Series) -> str:
    vals = sorted(series.dropna().astype(str).tolist())
    return " / ".join(vals) if vals else None


def merge_group(group: pd.DataFrame) -> dict:
    """Merge a group of pathways sharing the same compound set."""
    sorted_names = sorted(group["name"].dropna().tolist())
    return {
        "name":              " / ".join(sorted_names),
        "smpdb_id":          join_notnull_sorted(group["smpdb_id"]),
        "kegg_map_id":       join_notnull_sorted(group["kegg_map_id"]),
        "kegg_description":  first_notnull(group["kegg_description"]),
        "smpdb_description": first_notnull(group["smpdb_description"]),
        "kegg_id":           group["kegg_id"].iloc[0],
        "pubchem_id":        group["pubchem_id"].iloc[0],
        "hmdb_id":           group["hmdb_id"].iloc[0],
        "pathway_count":     len(group),
        "all_names":         sorted_names,
    }


def main():
    print("=== Pathway Deduplication ===")

    print("[1] Building compound ID lookup...")
    id_to_cidx = build_id_lookup(COMPOUNDS_PATH)
    print(f"    Lookup size: {len(id_to_cidx):,} IDs")

    print("[2] Loading pathways...")
    pdf = pd.read_parquet(PATHWAYS_PATH)
    print(f"    Original rows: {len(pdf)}")

    print("[3] Computing canonical compound key per pathway...")
    pdf["_compound_key"] = pdf.apply(pathway_compound_key, axis=1, id_to_cidx=id_to_cidx)

    # Pathways with an empty compound set get their own unique key so they aren't merged
    empty_mask = pdf["_compound_key"].apply(len) == 0
    n_empty = empty_mask.sum()
    if n_empty:
        print(f"    {n_empty} pathways have no mappable compounds — kept as-is.")
        pdf.loc[empty_mask, "_compound_key"] = [
            frozenset({f"__empty_{i}__"}) for i in range(n_empty)
        ]

    print("[4] Grouping and merging...")
    groups = pdf.groupby("_compound_key", sort=False)
    n_groups      = len(groups)
    n_merged      = (groups.size() > 1).sum()
    rows_affected = (groups.size()[groups.size() > 1]).sum()
    print(f"    Unique compound sets: {n_groups}")
    print(f"    Groups with duplicates: {n_merged} (covering {rows_affected} rows)")

    records = [merge_group(grp) for _, grp in groups]
    out_df = pd.DataFrame(records)

    # Column order: original columns first, new columns last
    orig_cols = ["smpdb_id", "kegg_map_id", "name", "kegg_description",
                 "smpdb_description", "kegg_id", "pubchem_id", "hmdb_id"]
    out_df = out_df[orig_cols + ["pathway_count", "all_names"]]

    print(f"[5] Saving → {OUT_PATH}")
    out_df.to_parquet(OUT_PATH, index=False)
    print(f"    Saved {len(out_df)} rows (reduced from {len(pdf)}).")

    # Show a few merged examples
    merged_ex = out_df[out_df["pathway_count"] > 1].sort_values("pathway_count", ascending=False)
    print(f"\nTop 5 merged groups:")
    for _, r in merged_ex.head(5).iterrows():
        print(f"  [{r['pathway_count']}] {r['name'][:100]}{'...' if len(r['name']) > 100 else ''}")


if __name__ == "__main__":
    main()
