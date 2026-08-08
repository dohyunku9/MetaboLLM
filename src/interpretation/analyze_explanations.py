"""
GNN Explanation Analysis
========================
Interprets GNNExplainer outputs by annotating metabolites (m/z_rt
identifiers) with KEGG, HMDB, PubChem, and LLM-generated descriptions.

Outputs (saved to gnn/explain/):
  1. gnnexplainer_top20_edges.xlsx     — GNNExplainer top 20 edges + annotation
"""

import os
import sys
import argparse
import warnings
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths (resolved per --case by configure()). BASE_DIR = MetaboLLM repo root.
#   importances + outputs : results/gin/explain/case<N>/
#   node annotation       : data/dataset/case<N>/final_input_df.parquet
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
from interpretation import annotate
EXPLAIN_DIR = DATASET_DIR = OUTPUT_DIR = None
GNN_EDGE_CSV = PARQUET_PATH = None


def configure(case):
    """Resolve all input/output paths for the given case (1 or 2)."""
    global EXPLAIN_DIR, DATASET_DIR, OUTPUT_DIR
    global GNN_EDGE_CSV, PARQUET_PATH
    tag = f"case{case}"
    EXPLAIN_DIR = os.path.join(BASE_DIR, "results", "gin", "explain", tag)
    DATASET_DIR = os.path.join(BASE_DIR, "data", "dataset", tag)
    OUTPUT_DIR = EXPLAIN_DIR
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    GNN_EDGE_CSV = os.path.join(EXPLAIN_DIR, "gnnexplainer_edge_importance.csv")
    PARQUET_PATH = os.path.join(DATASET_DIR, "final_input_df.parquet")

TOP_N_EDGES = 20

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_annotation(case: int) -> pd.DataFrame:
    """
    Node-indexed annotation (kegg/hmdb/pubchem/mt/generated_answer).
    node_index == final_input_df row, matching the importance CSV identity.
    """
    return annotate.load_node_annotation(case, BASE_DIR)


def annotate_edges(edge_df: pd.DataFrame, annot: pd.DataFrame) -> pd.DataFrame:
    """Attach mt/kegg/hmdb/pubchem/generated_answer for source & target nodes
    (by node index), so all edge outputs share one authoritative schema.
    """
    for side in ("source", "target"):
        col = f"{side}_node"
        if col not in edge_df.columns:
            continue
        for field in ("mt", "kegg", "hmdb", "pubchem", "generated_answer"):
            edge_df[f"{side}_{field}"] = edge_df[col].map(annot[field])
    return edge_df


def load_top_edges(csv_path: str, top_n: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.sort_values("importance_mean", ascending=False).head(top_n).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df


def save_excel(df: pd.DataFrame, path: str, sheet_name: str = "Sheet1") -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name, index=False)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# GNNExplainer top 20 edges
# ---------------------------------------------------------------------------

def analyze_gnnexplainer_edges(annot: pd.DataFrame) -> None:
    print("\nGNNExplainer — top 20 edges")
    df = load_top_edges(GNN_EDGE_CSV, TOP_N_EDGES)
    df = annotate_edges(df, annot)

    out_path = os.path.join(OUTPUT_DIR, "gnnexplainer_top20_edges.xlsx")
    save_excel(df, out_path, sheet_name="GNNExplainer_Top20")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Annotate GIN explainer edge/node outputs")
    ap.add_argument("--case", type=int, default=1, choices=[1, 2])
    args = ap.parse_args()
    configure(args.case)

    print("Loading node annotation table...")
    annot = load_annotation(args.case)
    print(f"  Loaded {len(annot)} nodes")

    analyze_gnnexplainer_edges(annot)

    print("\nDone. Output files in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
