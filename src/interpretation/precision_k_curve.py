"""
Precision@k curves for GNNExplainer edge rankings, evaluated on the top-100
edges (self-loops and duplicate node-pairs removed beforehand).

Two evaluation perspectives:
  * Reaction: both endpoints share a KEGG reaction (KEGG ID on both sides).
  * Pathway:  both endpoints share a KEGG pathway (KEGG ID on both sides) OR
              an SMPDB pathway (HMDB ID on both sides).

For each perspective, a graph_randomization_test builds a null distribution
by rewiring random graphs over the *same* fixed node set (the nodes that
appear in that perspective's top-100 edges) and comparing the observed
hit ratio against 10,000 such randomized graphs.
"""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # headless (cluster) rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]  # MetaboLLM repo root
TOP_N_EDGES = 100
N_PERMUTATIONS = 10000
SEED = 42


# ── ID helpers ────────────────────────────────────────────────────────────────

def _norm_id(v) -> Optional[str]:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip()
    if s in ("", "None", "nan", "NaN", "<NA>"):
        return None
    return s


def _is_empty(v) -> bool:
    if v is None:
        return True
    if hasattr(v, "__len__"):
        return len(v) == 0
    return False


# ── Edge cleaning: no self-loops, no duplicate node-pairs ────────────────────

def clean_edges(edges: pd.DataFrame) -> pd.DataFrame:
    """Drop self-loops (source_node == target_node) and, among duplicate
    unordered (source_node, target_node) pairs, keep only the highest-
    importance row."""
    df = edges[edges["source_node"] != edges["target_node"]].copy()
    df = df.sort_values("importance_mean", ascending=False)
    pair_key = df.apply(
        lambda r: tuple(sorted((r["source_node"], r["target_node"]))), axis=1
    )
    df = df.assign(_pair_key=pair_key)
    df = df.drop_duplicates(subset="_pair_key", keep="first")
    return df.drop(columns="_pair_key").reset_index(drop=True)


# ── Reaction: compound → reaction-index lookup (KEGG only) ───────────────────

def build_compound_to_reactions(reactions: pd.DataFrame) -> dict:
    """Returns dict: kegg_id -> set of reaction row indices."""
    c2r = defaultdict(set)
    for idx, row in reactions.iterrows():
        arr = row["kegg_id"]
        if arr is None:
            continue
        for cid in arr:
            if cid:
                c2r[cid.strip()].add(idx)
    return c2r


def filter_edges_reaction(edges: pd.DataFrame) -> pd.DataFrame:
    """Both endpoints need a distinct KEGG ID."""
    mask = edges["source_kegg"].notna() & edges["target_kegg"].notna()
    mask &= (edges["source_kegg"].astype(str).str.strip()
             != edges["target_kegg"].astype(str).str.strip())
    return edges[mask].sort_values(
        "importance_mean", ascending=False).reset_index(drop=True)


def compute_hits_reaction(edges: pd.DataFrame, c2r: dict) -> list:
    hits = []
    for _, row in edges.iterrows():
        src_rxns = c2r.get(str(row["source_kegg"]).strip(), set())
        tgt_rxns = c2r.get(str(row["target_kegg"]).strip(), set())
        hits.append(bool(src_rxns & tgt_rxns))
    return hits


def reaction_hit_pair(kegg_a: Optional[str], kegg_b: Optional[str], c2r: dict) -> bool:
    if not kegg_a or not kegg_b or kegg_a == kegg_b:
        return False
    return bool(c2r.get(kegg_a, set()) & c2r.get(kegg_b, set()))


# ── Pathway: compound → pathway-index lookup (KEGG + SMPDB) ────────────────────

def build_pathway_memberships(pathways: pd.DataFrame) -> Tuple[dict, dict]:
    """
    Returns (kegg_c2p, smpdb_c2p):
      kegg_c2p  : kegg compound ID -> set of KEGG-pathway row indices
      smpdb_c2p : hmdb compound ID  -> set of SMPDB-pathway row indices
    """
    has_keggmap = ~pathways["kegg_map_id"].apply(_is_empty)
    has_smpdb = ~pathways["smpdb_id"].apply(_is_empty)

    kegg_c2p = defaultdict(set)
    for idx, row in pathways[has_keggmap].iterrows():
        arr = row["kegg_id"]
        if arr is None:
            continue
        for cid in arr:
            if cid:
                kegg_c2p[str(cid).strip()].add(idx)

    smpdb_c2p = defaultdict(set)
    for idx, row in pathways[has_smpdb].iterrows():
        arr = row["hmdb_id"]
        if arr is None:
            continue
        for hid in arr:
            if hid:
                smpdb_c2p[str(hid).strip()].add(idx)

    return kegg_c2p, smpdb_c2p


def filter_edges_pathway(edges: pd.DataFrame) -> pd.DataFrame:
    """Evaluable if both KEGG IDs (distinct) OR both HMDB IDs (distinct)."""
    both_kegg = edges["source_kegg"].notna() & edges["target_kegg"].notna()
    both_kegg &= (edges["source_kegg"].astype(str).str.strip()
                  != edges["target_kegg"].astype(str).str.strip())
    both_hmdb = edges["source_hmdb"].notna() & edges["target_hmdb"].notna()
    both_hmdb &= (edges["source_hmdb"].astype(str).str.strip()
                  != edges["target_hmdb"].astype(str).str.strip())
    mask = both_kegg | both_hmdb
    return edges[mask].sort_values(
        "importance_mean", ascending=False).reset_index(drop=True)


def compute_hits_pathway(edges: pd.DataFrame, kegg_c2p: dict, smpdb_c2p: dict) -> list:
    hits = []
    for _, row in edges.iterrows():
        sk, tk = _norm_id(row["source_kegg"]), _norm_id(row["target_kegg"])
        sh, th = _norm_id(row["source_hmdb"]), _norm_id(row["target_hmdb"])
        hits.append(pathway_hit_pair(sk, tk, sh, th, kegg_c2p, smpdb_c2p))
    return hits


def pathway_hit_pair(kegg_a, kegg_b, hmdb_a, hmdb_b, kegg_c2p: dict, smpdb_c2p: dict) -> bool:
    kegg_hit = False
    if kegg_a and kegg_b and kegg_a != kegg_b:
        kegg_hit = bool(kegg_c2p.get(kegg_a, set()) & kegg_c2p.get(kegg_b, set()))
    smpdb_hit = False
    if hmdb_a and hmdb_b and hmdb_a != hmdb_b:
        smpdb_hit = bool(smpdb_c2p.get(hmdb_a, set()) & smpdb_c2p.get(hmdb_b, set()))
    return kegg_hit or smpdb_hit


# ── Precision@k ──────────────────────────────────────────────────────────────

def precision_at_k(hits: list) -> list:
    curve, cumulative = [], 0
    for k, h in enumerate(hits, start=1):
        cumulative += int(h)
        curve.append(cumulative / k)
    return curve


# ── Node-level ID lookup (built once from the full cleaned edge list) ────────

def build_node_id_maps(edges: pd.DataFrame) -> Tuple[dict, dict]:
    """node_index -> normalized kegg_id / hmdb_id, from whichever side of any
    edge that node appears on."""
    node_to_kegg, node_to_hmdb = {}, {}
    for _, row in edges.iterrows():
        for side in ("source", "target"):
            node = row[f"{side}_node"]
            if node not in node_to_kegg:
                node_to_kegg[node] = _norm_id(row[f"{side}_kegg"])
            if node not in node_to_hmdb:
                node_to_hmdb[node] = _norm_id(row[f"{side}_hmdb"])
    return node_to_kegg, node_to_hmdb


# ── Graph randomization test ──────────────────────────────────────────────────

def build_candidate_pairs(node_set: set) -> list:
    """All possible self-loop-free unordered pairs within a fixed node set."""
    return list(combinations(sorted(node_set), 2))


def graph_randomization_test(
    hit_pool: np.ndarray, n_edges: int, n_perms: int = N_PERMUTATIONS, seed: int = SEED
) -> np.ndarray:
    """Repeatedly build a random graph of n_edges edges (drawn without
    replacement from hit_pool, i.e. from all possible pairs on a fixed node
    set) and record the hit ratio of each randomized graph."""
    rng = np.random.default_rng(seed)
    n_pairs = len(hit_pool)
    ratios = np.empty(n_perms)
    for i in range(n_perms):
        idx = rng.choice(n_pairs, size=n_edges, replace=False)
        ratios[i] = hit_pool[idx].mean()
    return ratios


def empirical_pvalue(null_ratios: np.ndarray, observed_ratio: float) -> float:
    return float((np.sum(null_ratios >= observed_ratio) + 1) / (len(null_ratios) + 1))


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_combined(rxn_prec, pwy_prec, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 9))
    if rxn_prec:
        ax.plot(range(1, len(rxn_prec) + 1), rxn_prec, label="Reaction",
                color="steelblue", linewidth=2)
    if pwy_prec:
        ax.plot(range(1, len(pwy_prec) + 1), pwy_prec, label="Pathway",
                color="darkorange", linewidth=2)
    ax.set_xlabel("k (rank cutoff)", fontsize=30)
    ax.set_ylabel("Precision@k", fontsize=30)
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.tick_params(axis="both", labelsize=24)
    ax.legend(fontsize=30)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Precision@k curves for GIN explainer edges")
    ap.add_argument("--case", type=int, default=1, choices=[1, 2])
    args = ap.parse_args()
    tag = f"case{args.case}"
    explain_dir = REPO / "results" / "gin" / "explain" / tag
    explain_dir.mkdir(parents=True, exist_ok=True)
    GNN_CSV = explain_dir / "gnnexplainer_edge_importance.csv"
    REACTIONS_PARQUET = REPO / "data" / "metabolite_db" / "combined_reactions.parquet"
    PATHWAYS_PARQUET = REPO / "data" / "metabolite_db" / "combined_pathways.parquet"
    OUT_PNG = explain_dir / "precision_k_curve.png"
    OUT_XLSX = explain_dir / "precision_k_data.xlsx"

    print("Loading data ...")
    gnn_edges_raw = pd.read_csv(GNN_CSV)
    reactions = pd.read_parquet(REACTIONS_PARQUET)
    pathways = pd.read_parquet(PATHWAYS_PARQUET)

    gnn_edges = clean_edges(gnn_edges_raw)
    print(f"  GNNExplainer edges (raw)                : {len(gnn_edges_raw)}")
    print(f"  GNNExplainer edges (no self-loop/dup)    : {len(gnn_edges)}")
    print(f"  Known reactions                          : {len(reactions)}")
    print(f"  Known pathways                            : {len(pathways)}")

    node_to_kegg, node_to_hmdb = build_node_id_maps(gnn_edges)

    summary_rows = []
    rxn_prec, pwy_prec = [], []
    rxn_out = pwy_out = None

    # ── Reaction evaluation ───────────────────────────────────────────────────
    print("\n=== Reaction evaluation ===")
    c2r = build_compound_to_reactions(reactions)
    print(f"  Unique KEGG IDs indexed: {len(c2r)}")

    rxn_filtered = filter_edges_reaction(gnn_edges)
    rxn_top100 = rxn_filtered.head(TOP_N_EDGES).reset_index(drop=True)
    n_rxn = len(rxn_top100)
    print(f"  Reaction-evaluable edges available : {len(rxn_filtered)}")
    print(f"  Top-{TOP_N_EDGES} edges used         : {n_rxn}")

    if n_rxn == 0:
        print("  No evaluable reaction edges. Skipping reaction analysis.")
    else:
        rxn_hits = compute_hits_reaction(rxn_top100, c2r)
        rxn_prec = precision_at_k(rxn_hits)
        observed_ratio = float(np.mean(rxn_hits))
        print(f"  Observed hits: {sum(rxn_hits)}/{n_rxn}  (ratio={observed_ratio:.4f})")

        node_set = set(rxn_top100["source_node"]) | set(rxn_top100["target_node"])
        pairs = build_candidate_pairs(node_set)
        print(f"  Fixed node set size: {len(node_set)}  |  Candidate pairs: {len(pairs)}")

        if len(pairs) < n_rxn:
            print("  Not enough candidate pairs for randomization test. Skipping.")
        else:
            hit_pool = np.array([
                reaction_hit_pair(node_to_kegg.get(u), node_to_kegg.get(v), c2r)
                for u, v in pairs
            ])
            null_ratios = graph_randomization_test(hit_pool, n_rxn)
            p_value = empirical_pvalue(null_ratios, observed_ratio)
            print(f"  Null mean ({N_PERMUTATIONS} randomized graphs): {null_ratios.mean():.4f}")
            print(f"  p-value: {p_value:.4f}")

            summary_rows.append({
                "category": "reaction",
                "n_edges_used": n_rxn,
                "n_nodes_in_set": len(node_set),
                "n_candidate_pairs": len(pairs),
                "observed_ratio": observed_ratio,
                "null_mean": float(null_ratios.mean()),
                "null_2.5pct": float(np.percentile(null_ratios, 2.5)),
                "null_97.5pct": float(np.percentile(null_ratios, 97.5)),
                "p_value": p_value,
                "n_permutations": N_PERMUTATIONS,
                "seed": SEED,
            })

        rxn_out = rxn_top100.copy()
        rxn_out["hit"] = rxn_hits
        rxn_out["precision_at_k"] = rxn_prec

    # ── Pathway evaluation ────────────────────────────────────────────────────
    print("\n=== Pathway evaluation ===")
    kegg_c2p, smpdb_c2p = build_pathway_memberships(pathways)
    print(f"  KEGG compounds in pathways  : {len(kegg_c2p)}")
    print(f"  HMDB compounds in pathways  : {len(smpdb_c2p)}")

    pwy_filtered = filter_edges_pathway(gnn_edges)
    pwy_top100 = pwy_filtered.head(TOP_N_EDGES).reset_index(drop=True)
    n_pwy = len(pwy_top100)
    print(f"  Pathway-evaluable edges available : {len(pwy_filtered)}")
    print(f"  Top-{TOP_N_EDGES} edges used         : {n_pwy}")

    if n_pwy == 0:
        print("  No evaluable pathway edges. Skipping pathway analysis.")
    else:
        pwy_hits = compute_hits_pathway(pwy_top100, kegg_c2p, smpdb_c2p)
        pwy_prec = precision_at_k(pwy_hits)
        observed_ratio = float(np.mean(pwy_hits))
        print(f"  Observed hits: {sum(pwy_hits)}/{n_pwy}  (ratio={observed_ratio:.4f})")

        node_set = set(pwy_top100["source_node"]) | set(pwy_top100["target_node"])
        pairs = build_candidate_pairs(node_set)
        print(f"  Fixed node set size: {len(node_set)}  |  Candidate pairs: {len(pairs)}")

        if len(pairs) < n_pwy:
            print("  Not enough candidate pairs for randomization test. Skipping.")
        else:
            hit_pool = np.array([
                pathway_hit_pair(
                    node_to_kegg.get(u), node_to_kegg.get(v),
                    node_to_hmdb.get(u), node_to_hmdb.get(v),
                    kegg_c2p, smpdb_c2p,
                )
                for u, v in pairs
            ])
            null_ratios = graph_randomization_test(hit_pool, n_pwy)
            p_value = empirical_pvalue(null_ratios, observed_ratio)
            print(f"  Null mean ({N_PERMUTATIONS} randomized graphs): {null_ratios.mean():.4f}")
            print(f"  p-value: {p_value:.4f}")

            summary_rows.append({
                "category": "pathway",
                "n_edges_used": n_pwy,
                "n_nodes_in_set": len(node_set),
                "n_candidate_pairs": len(pairs),
                "observed_ratio": observed_ratio,
                "null_mean": float(null_ratios.mean()),
                "null_2.5pct": float(np.percentile(null_ratios, 2.5)),
                "null_97.5pct": float(np.percentile(null_ratios, 97.5)),
                "p_value": p_value,
                "n_permutations": N_PERMUTATIONS,
                "seed": SEED,
            })

        pwy_out = pwy_top100.copy()
        pwy_out["hit"] = pwy_hits
        pwy_out["precision_at_k"] = pwy_prec

    if n_rxn == 0 and n_pwy == 0:
        print("\nNo evaluable edges for either perspective. Exiting.")
        return

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_combined(rxn_prec, pwy_prec, OUT_PNG)
    print(f"\n  Saved plot → {OUT_PNG}")

    # ── Save data ─────────────────────────────────────────────────────────────
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        if rxn_out is not None:
            rxn_out.to_excel(writer, sheet_name="Reaction_Top100", index=False)
        if pwy_out is not None:
            pwy_out.to_excel(writer, sheet_name="Pathway_Top100", index=False)
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Summary", index=False)

    print(f"  Saved data  → {OUT_XLSX}")


if __name__ == "__main__":
    main()
