# MetaboLLM

A metabolomics-specialized large language model for biochemical knowledge integration,
and **MetaboLLM-GIN**, which turns the model's generated metabolite descriptions into
predictive metabolite graphs for patient-level classification.

[![arXiv](https://img.shields.io/badge/arXiv-2608.06253-b31b1b.svg)](https://arxiv.org/abs/2608.06253)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Models%20%26%20Benchmark-yellow.svg)](https://huggingface.co/MetaboLLM)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

![Overview of the MetaboLLM framework](assets/Figure1.png)

## Overview

Records from KEGG, HMDB, PubChem, and SMPDB are harmonized into a unified resource of
237,243 metabolites, 2,359 pathways, 12,323 reactions, and 5,993 enzymes. MetaboLLM is
adapted from a general backbone through metabolomics-specific continual pretraining (CPT)
and supervised fine-tuning (SFT), with structured retrieval supplying reaction and pathway
context during description generation.

Adapted models and the 17-task benchmark are released on the Hub at
[huggingface.co/MetaboLLM](https://huggingface.co/MetaboLLM); this repository holds the
code for corpus construction, adaptation, evaluation, graph construction, and downstream
prediction.

## MetaboLLM-GIN

![Overview of the MetaboLLM-GIN framework](assets/Figure2.png)

1. MetaboLLM generates a retrieval-grounded description for every metabolite measured in a
   dataset.
2. Descriptions are embedded with PubMedBERT and the top-*k* most similar pairs become edges,
   giving one knowledge-informed topology shared across samples.
3. Sample-specific abundances are assigned as node features; a graph isomorphism network
   (GIN) plus clinical covariates predicts the outcome.
4. GNNExplainer ranks nodes and edges, which are then tested against shared KEGG reactions,
   shared KEGG/SMPDB pathways, and pathway enrichment.

## Results

### Language model benchmarks

| Category | Model | Mean accuracy<br>(12 closed-form) | Description<br>(BERTScore-F1) | MetaBench<br>Knowledge | MetaBench<br>Pathway Desc. |
|---|---|--:|--:|--:|--:|
| Medical | MedGemma-1.5-4B | 49.0 | 82.2 | 41.2 | 78.0 |
| Medical | FineMedLM-O1 | 57.9 | 83.0 | 42.9 | 82.4 |
| Medical | II-Medical-8B-1706 | 63.0 | 83.9 | 50.2 | 83.2 |
| Medical | Qwen2.5-Aloe-Beta-7B | 63.9 | 83.7 | 48.4 | 83.5 |
| Medical | Meditron3-Qwen2.5-7B | 65.7 | 83.4 | 50.5 | 83.4 |
| Base | Llama-3.2-3B | 51.5 | 83.2 | 44.1 | 82.6 |
| Base | Gemma-3-4B | 52.2 | 82.8 | 46.0 | 80.2 |
| Base | Qwen3-4B | 66.5 | 83.4 | 51.4 | 81.5 |
| Base | Qwen3-8B | 66.8 | 83.4 | 52.3 | 81.5 |
| CPT | CPT-Llama-3.2-3B | 55.1 | 82.8 | 43.9 | 82.9 |
| CPT | CPT-Gemma-3-4B | 56.0 | 83.0 | 44.3 | 82.2 |
| CPT | CPT-Qwen3-4B | 69.3 | 84.3 | 49.9 | 83.2 |
| CPT | CPT-Qwen3-8B | 71.2 | 83.8 | 52.0 | 82.1 |
| MetaboLLM | MetaboLLM-Llama-3.2-3B | 70.0 | 87.2 | 47.6 | 84.8 |
| MetaboLLM | MetaboLLM-Gemma-3-4B | 75.3 | 85.3 | 50.7 | 82.3 |
| MetaboLLM | MetaboLLM-Qwen3-8B | 75.9 | 87.5 | **56.4** | 85.0 |
| MetaboLLM | **MetaboLLM-Qwen3-4B** | **79.1** | **87.9** | 52.2 | **85.2** |

Mean accuracy averages the 12 closed-form tasks (5 knowledge recall, 4 class identification,
3 relation identification); description generation averages the 5 long-form tasks. MetaBench
is an independently developed public benchmark. The CPT rows are the continual-pretraining
checkpoints before instruction tuning: they land between their base backbone and the full
MetaboLLM, so CPT supplies an initial domain-adaptation gain that SFT then completes.
Per-task numbers are on the [Hub](https://huggingface.co/MetaboLLM).

### Patient-level prediction

| Method | Stress hyperglycemia<br>AUC | *p* | Hormone regimen<br>AUC | *p* |
|---|--:|--:|--:|--:|
| LR | 0.8105 ± 0.0327 | <0.0001 | 0.7781 ± 0.0397 | <0.0001 |
| SVM | 0.7556 ± 0.0403 | <0.0001 | 0.7375 ± 0.1226 | 0.0085 |
| RF | 0.7459 ± 0.0501 | <0.0001 | 0.7610 ± 0.0450 | <0.0001 |
| XGBoost | 0.7005 ± 0.0461 | <0.0001 | 0.7635 ± 0.0449 | <0.0001 |
| MLP | 0.7933 ± 0.0295 | <0.0001 | 0.7944 ± 0.0394 | 0.0026 |
| FT-Transformer | 0.6619 ± 0.0342 | <0.0001 | 0.7133 ± 0.0435 | <0.0001 |
| **MetaboLLM-GIN** | **0.8616 ± 0.0297** | — | **0.8123 ± 0.0318** | — |

### Graph construction

Same GIN architecture, node features, and training procedure throughout; only the topology
changes.

| Topology | Stress hyperglycemia<br>AUC | *p* | Hormone regimen<br>AUC | *p* |
|---|--:|--:|--:|--:|
| Random | 0.7204 ± 0.0367 | <0.0001 | 0.7831 ± 0.0404 | <0.0001 |
| Correlation | 0.7398 ± 0.0397 | <0.0001 | 0.8019 ± 0.0370 | 0.0152 |
| Pathway | 0.7528 ± 0.0360 | <0.0001 | 0.7896 ± 0.0353 | 0.0002 |
| Pathway (full) | 0.6203 ± 0.0714 | <0.0001 | 0.7871 ± 0.0407 | <0.0001 |
| Reaction | 0.7602 ± 0.0397 | <0.0001 | 0.7925 ± 0.0333 | <0.0001 |
| Reaction (full) | 0.7155 ± 0.0438 | <0.0001 | 0.7961 ± 0.0354 | 0.0104 |
| Qwen3-4B w/o RAG | 0.7931 ± 0.0260 | <0.0001 | 0.7964 ± 0.0344 | <0.0001 |
| Qwen3-4B | 0.7818 ± 0.0279 | <0.0001 | 0.8060 ± 0.0309 | 0.0132 |
| MetaboLLM w/o RAG | 0.7954 ± 0.0309 | <0.0001 | 0.8042 ± 0.0326 | 0.0051 |
| **MetaboLLM** | **0.8616 ± 0.0297** | — | **0.8123 ± 0.0318** | — |

Stress hyperglycemia after CABG surgery: *n* = 61, 5-fold cross-validation. Postmenopausal
hormone-regimen classification (MTBLS136): *n* = 669, 80/20 holdout. AUC is mean ± SD over
20 random seeds; *p* is a seed-matched paired *t*-test against MetaboLLM. Density-matched
graphs use *k* = 200 (CABG) and *k* = 100 (MTBLS136); "full" retains every curated edge.

## Repository layout

```
MetaboLLM/
├── data/
│   ├── dataset/       # per-case metabolite tables + final_input_df.parquet
│   ├── metabolite_db/ # harmonized knowledge base, fetched from the Hub
│   ├── rag_results/   # per-shard description generation output
│   └── graphs/        # generated graph tensors, case1/ and case2/
├── src/
│   ├── common/        # metrics, seeding, CLI helpers shared by every stage
│   ├── llm/           # CPT + SFT, corpus and benchmark generation, evaluation
│   ├── rag/           # retrieval and description generation
│   ├── graphs/        # graph construction
│   ├── models/gin/    # proposed method
│   ├── models/comparison/  # LR, SVM, RF, XGBoost, MLP, FT-Transformer
│   ├── interpretation/# GNNExplainer, pathway enrichment, precision@k
│   └── evaluation/    # metric summaries, paired t-tests, figures, workbook
├── scripts/           # SLURM launchers, one directory per stage
└── results/           # metrics, explanations, and summary tables
```

`src/` is the import root, so modules resolve as `common.metrics`, `models.gin.train`, and
so on. `scripts/env.sh` sets `PYTHONPATH` for every job.

## Reproducing

```bash
pip install -r requirements.txt
cp .env.example .env && ${EDITOR:-vi} .env      # set METABOLLM_ROOT and cache paths
export METABOLLM_ROOT=$PWD
```

SLURM jobs read the account and QoS from `.env`; submit them from the repository root:

```bash
sbatch -A "$SLURM_ACCOUNT" -q "$SLURM_QOS" scripts/gin/run_case1.sh
```

Fetch the knowledge base and the corpora from the Hub — none of it ships with the repository:

```bash
python src/llm/data/fetch_data.py    # -> data/metabolite_db/ + data/llm/{cpt,instruct}/
```

**① Domain adaptation and evaluation** — CPT, then SFT initialized from the CPT checkpoint,
then generation and scoring across the model matrix in `scripts/llm/models.tsv`.

```bash
sbatch scripts/llm/train/run_cpt.sh
sbatch scripts/llm/train/run_instruct.sh
sbatch scripts/llm/eval/gen_main.sh && sbatch scripts/llm/eval/score.sh main
```

**② Descriptions and graphs** — the released adapter is pulled from the Hub, so no local
checkpoint is needed. `final_input_df.parquet` ships with the repository; rebuild it only to
regenerate descriptions from scratch.

```bash
sbatch scripts/rag/run_rag.sh                                       # 8-way array
python src/rag/build_final_input_df.py --case 1 --version baseline  # merge shards
PYTHONPATH=src python src/graphs/run_generate.py --case 1           # edges 100-500
```

**③ Prediction** — GIN and the graph-agnostic baselines, 20 seeds each.

```bash
sbatch scripts/gin/run_case1.sh
sbatch scripts/comparison/run_comparison_ml_case1.sh
```

**④ Interpretation** — GNNExplainer over the same folds, then enrichment and precision@k.
`deduplicate_pathways.py` merges pathways sharing an identical compound set, so enrichment does
not count the KEGG and SMPDB versions of one pathway twice; run it once.

```bash
sbatch scripts/interpretation/run_explain_case1.sh
PYTHONPATH=src python src/interpretation/deduplicate_pathways.py
PYTHONPATH=src python src/interpretation/pathway_enrichment.py --case 1
PYTHONPATH=src python src/interpretation/precision_k_curve.py --case 1
```

**⑤ Summaries** — the tables above.

```bash
python src/evaluation/summarize_gin.py --case 1 --num_edges 200
python src/evaluation/summarize_gin.py    # results/summary/comparison_results.xlsx + figures
```

## Data availability

| Resource | Availability |
|---|---|
| Adapted models | [huggingface.co/MetaboLLM](https://huggingface.co/MetaboLLM) |
| Harmonized knowledge base, CPT corpus, 17-task benchmark | [MetaboLLM-Benchmark](https://huggingface.co/datasets/MetaboLLM/MetaboLLM-Benchmark); `python src/llm/data/fetch_data.py` |
| MTBLS136 (postmenopausal hormone use) | Public, via [MetaboLights](https://www.ebi.ac.uk/metabolights/MTBLS136); included here |
| CABG cohort (stress hyperglycemia) | Subject to institutional approval and data-use restrictions; contact the authors |

Patient-level values for the CABG cohort — abundances, covariates, outcomes, and the
corresponding graph node features — are therefore not distributed with this repository. The
metabolite identifiers, generated descriptions, graph topologies, and aggregate results for
that cohort are included, so graph construction and the reported summaries remain
inspectable.

The knowledge base and both corpora are distributed on the Hub rather than in this repository;
`fetch_data.py` places them at `data/metabolite_db/`, `data/llm/cpt/`, and `data/llm/instruct/`.
`data/metabolite_db/` holds the harmonized tables (237,243 compounds, 2,359 pathways, 12,323
reactions, 8,274 enzymes) that graph construction and the interpretation stage read; the CPT
corpus is generated from them by `src/llm/data/cpt/create_cpt_data.py`, which is deterministic
under its fixed seed.

## Citation

```bibtex
@article{ku2026metabollm,
  title   = {MetaboLLM: a metabolomics-specialized large language model for biochemical
             knowledge integration and predictive metabolite graph construction},
  author  = {Ku, Dohyun and Kwak, Min Gu and Pasquel, Francisco J. and Li, Jing},
  journal = {arXiv preprint arXiv:2608.06253},
  year    = {2026}
}
```

## Maintainers

Dohyun Ku, Min Gu Kwak

## License

Released under the [MIT License](LICENSE). Use of each released adapter remains subject to
the license of its corresponding base model, and biochemical content derived from KEGG,
HMDB, PubChem, and SMPDB remains subject to the terms of those providers.
