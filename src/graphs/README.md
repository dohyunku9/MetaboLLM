# src/graphs — graph construction

Builds the GNN graph tensors in `data/graphs/case{1,2}/{config}_{num_edges}/` from the source
metabolite data (`data/dataset/case{1,2}/`) and the reference tables (`data/metabolite_db/`).

- `generate_graphs.py` — `GraphGenerator` (embedding / random / pathway / reaction /
  correlation edges, top-k selection) plus the `CaseSpec` classes. `rag` is imported lazily,
  since only embedding mode needs it.
- `run_generate.py` — runner for both cases.

## How the two cases share one code path

`GraphGenerator.prepare_gnn_data(spec, …)` takes a `CaseSpec` supplying the only three things
that differ between cases; edge generation, saving, and metadata are shared.

| | `Case1Spec` | `Case2Spec` |
|---|---|---|
| source format | long (row per patient × mt), `V1`/`V2`/`V3` | wide (patients × metabolites) |
| `node_input` | `[P, N, 2]` raw V1, V2 — zeros kept, no diff column | `[P, N, 1]` single value |
| covariates | 7 columns from `covariate.parquet` | `age` only, from `s_MTBLS136.txt` 5-year ranges |
| outcome | `covariate.parquet` | the metabolite table itself |

case1 keeps raw zeros on purpose: the half-min replacement value must come from the training
fold only, so imputation, log2, and diff happen per fold during training.

## Run

From the repository root, so the relative `data/…` paths resolve:

```bash
PYTHONPATH=src python src/graphs/run_generate.py --case 1   # edges 100,200,300,400,500 x 5 types
PYTHONPATH=src python src/graphs/run_generate.py --case 2   # edges 100 x 5 types

# subsets, membership-only "full" graphs, or generating elsewhere
PYTHONPATH=src python src/graphs/run_generate.py --case 2 --num-edges full \
  --configs pathway_topk reaction_topk
PYTHONPATH=src python src/graphs/run_generate.py --case 1 --configs random_topk \
  --output-root "$SCRATCH/graphcheck"
```

Configs: `embedding_topk`, `random_topk`, `pathway_topk`, `reaction_topk`, `correlation_topk`.
Correlation graphs use Spearman, which is rank-based and therefore robust to the zero-inflated
raw intensities.

Each output directory holds 7 artifacts: `edge_index.pt`, `node_input.pt`, `covariates.pt`,
`outcome.pt`, `mt_to_nodes.npy`, `patient_ids.npy`, `metadata.json`. Edge weights drive top-k
selection but are never saved, since no consumer reads them. Of the `metadata.json` keys, only
`graph_type` and `method` are read by code; the rest is provenance.

## Notes

- **Embedding mode** needs the `rag` package for PubMedBERT, which lives in-repo at `src/rag/`,
  so `PYTHONPATH=src` is enough. The other four modes pass `use_random_graph=True` and never
  consult the similarity matrix, which is what skips the PubMedBERT load.
- `final_input_df.parquet` is reused as-is from `data/dataset/case{1,2}/`; this stage does not
  regenerate it. To rebuild it, run description generation first:
  ```bash
  sbatch scripts/rag/run_rag.sh                                       # 8-way array
  python src/rag/build_final_input_df.py --case 1 --version baseline
  ```
  The merge refuses to overwrite an existing `final_input_df.parquet` without `--force`, since
  doing so invalidates every graph already under `data/graphs/case{N}/`.
- **Determinism**: the random similarity matrix is drawn under a *global*
  `np.random.seed(random_state)`. `run_generate.py` builds a fresh `GraphGenerator` per
  (config, num_edges) for that reason — reusing one, or reordering configs, would silently
  change the `random_topk` edges.
