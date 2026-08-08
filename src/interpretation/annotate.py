"""
Lightweight node -> compound-ID annotation for the GIN explainer.

Graph nodes are per-candidate-compound: node index == row index of
``data/dataset/case<N>/final_input_df.parquet`` (see generate_graphs.py,
"Node index = positional row in self.df"). Importance is reported at NODE
granularity; the KEGG/HMDB/PubChem/m-z_rt IDs are attached as annotation
columns rather than used to merge nodes (merging by a coarser ID would fold
distinct measured features together).

Pandas/numpy only -- safe to import from the downstream analysis scripts,
which run without torch on the PYTHONPATH.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def clean_id(v):
    """Normalise a raw ID cell to a clean string or None.

    Handles scalars, None/NaN sentinels, and iterables of alias IDs
    (e.g. case2 hmdb = array(['HMDB0028854', 'HMDB28854'])) by taking the
    first usable alias.
    """
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    if hasattr(v, "__iter__") and not isinstance(v, str):
        for x in v:
            c = clean_id(x)
            if c is not None:
                return c
        return None
    s = str(v).strip()
    if s in ("", "None", "nan", "NaN", "<NA>"):
        return None
    return s


def load_node_annotation(case: int, repo_root=None) -> pd.DataFrame:
    """Return a DataFrame indexed by node_index with the columns
    ``mt, kegg, hmdb, pubchem, generated_answer``.

    Row order of final_input_df defines node index, matching graph construction.
    """
    repo_root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    parquet = repo_root / "data" / "dataset" / f"case{case}" / "final_input_df.parquet"
    df = pd.read_parquet(parquet)

    has_ga = "generated_answer" in df.columns
    recs = []
    for i in range(len(df)):
        row = df.iloc[i]
        recs.append({
            "node_index": i,
            "mt": clean_id(row.get("mt")),
            "kegg": clean_id(row.get("kegg")),
            "hmdb": clean_id(row.get("hmdb")),
            "pubchem": clean_id(row.get("pubchem")),
            "generated_answer": row.get("generated_answer") if has_ga else None,
        })
    return pd.DataFrame(recs).set_index("node_index")
