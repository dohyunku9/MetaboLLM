# src/llm — domain adaptation and evaluation

Continual pretraining (CPT), supervised fine-tuning (SFT), and the evaluation harness.

```
src/llm/
├── run_cpt.py                     continual pretraining (plain text, full NTP)
├── run_instruct.py                instruction tuning (chat format, assistant-masked NTP)
├── run_describe_metabolites.py    description generation with a local model
├── utils.py                       config parsing, run naming, checkpoint paths
├── configs/{cpt,instruct,eval}.yaml
├── data/                          dataset *generation* code (the data lives in data/llm/)
│   ├── cpt/                       parquet -> plain-text corpus (templates + cleaning)
│   ├── instruct/                  parquet -> chat-format Q&A (steps 1-1..1-4)
│   └── qdrant/                    vector index builder for retrieval
└── evaluation/                    response generation, scoring, summarization
```

Retrieval itself lives one level up in `src/rag/`, which `src/graphs` also imports.

## Pipeline

```
data/metabolite_db/*.parquet
   │  data/cpt/create_cpt_data.py       (scripts/llm/data/run_create_cpt_data.sh)
   │  data/instruct/1-1..1-4_*.py       (scripts/llm/data/run_create_instruct_data.sh)
   ▼
data/llm/{cpt,instruct}/*.jsonl
   │  run_cpt.py       (scripts/llm/train/run_cpt.sh)       -> LoRA adapter
   │  run_instruct.py  (scripts/llm/train/run_instruct.sh)  -> LoRA adapter, --init_from CPT
   ▼
$CHECKPOINT_DIR/{cpt,instruct}/<stage>__<model>__<timestamp>/
   │  evaluation/generate_responses.py  (scripts/llm/eval/gen_*.sh)
   │  evaluation/run_eval*.py           (scripts/llm/eval/score.sh)
   ▼
results/llm/{responses,metrics,summary}/<track>/
```

## Launchers

Every LLM job sources `scripts/llm/env.sh`, which pulls in the shared `scripts/env.sh` and
adds the model-table helpers.

```
scripts/llm/
├── env.sh          read_model_row / count_model_rows
├── models.tsv      evaluation model matrix (main 17 / metabench 17 / rag 15)
├── ablation.tsv    description ablation cells (8)
├── train/          run_cpt.sh, run_instruct.sh
├── data/           run_create_{cpt,instruct}_data.sh
└── eval/           gen_{main,metabench,rag,ablation}.sh, score.sh
```

The four `gen_*.sh` are SLURM array jobs driven by the TSV tables, with the array index
selecting a row within a track:

```bash
sbatch scripts/llm/eval/gen_main.sh                 # all 17 models
sbatch --array=16 scripts/llm/eval/gen_main.sh      # only MetaboLLM-Qwen3-4B
sbatch --array=13-16 scripts/llm/eval/gen_main.sh   # the instruct arm
sbatch scripts/llm/eval/score.sh main               # -> evaluation_results.xlsx
```

Generation resumes by default: re-submitting an array skips samples that already have a
response, so a partial run is fixed by submitting the same job again.

## Released models

The `instruct` arm of `models.tsv` pulls the adapters straight from the Hub, so a fresh clone
runs without any local checkpoint. The adapters are public and ungated, though the gated base
models (gemma, Llama) still need `HF_TOKEN`. Result directories are named `basename(adapter)`,
so `MetaboLLM/MetaboLLM-Qwen3-4B` lands on the `MetaboLLM-Qwen3-4B` name that
`evaluation/utils.py:MODEL_ORDER` expects.

| adapter (Hub repo id) | base model |
|---|---|
| MetaboLLM/MetaboLLM-Qwen3-4B | Qwen/Qwen3-4B-Instruct-2507 |
| MetaboLLM/MetaboLLM-Qwen3-8B | Qwen/Qwen3-8B |
| MetaboLLM/MetaboLLM-Gemma-3-4B | google/gemma-3-4b-it |
| MetaboLLM/MetaboLLM-Llama-3.2-3B | meta-llama/Llama-3.2-3B-Instruct |

## Knowledge base and corpora

None of it ships with the repository; all three come from
[MetaboLLM-Benchmark](https://huggingface.co/datasets/MetaboLLM/MetaboLLM-Benchmark):

```bash
python src/llm/data/fetch_data.py                # everything
python src/llm/data/fetch_data.py --subset db    # knowledge base only
```

```
Hub                                      ->  local
db/*.parquet                             ->  data/metabolite_db/      4 tables
cpt/*.jsonl                              ->  data/llm/cpt/            3 files
sft/Knowledge_recall/{train,test}/       ->  data/llm/instruct/       5 tasks
sft/Class_identification/{train,test}/                                4
sft/Relation_identification/{train,test}/                             3
sft/Description_generation/{train,test}/                              5
```

`db/` is the harmonized knowledge base — `combined_compounds` (237,243), `combined_pathways`
(2,359), `combined_reactions` (12,323), `combined_enzymes` (8,274). It is the input to corpus
generation here, and to graph construction and the interpretation stage elsewhere in the repo.
`cpt/` and `sft/` are generated from it, so their counts differ (222,450 compound samples,
2,136 pathway samples, 12,323 reaction samples).

The benchmark loader ignores the category directory names — it checks only whether a file's
parent is `train` or `test`, and takes the task name from the filename. The CPT corpus can be
rebuilt from `db/` with `python src/llm/data/cpt/create_cpt_data.py`, which is deterministic
under its fixed seed.

## Conventions and gotchas

- `src` is the import root: `export PYTHONPATH="$METABOLLM_ROOT/src"`.
- Hyperparameters default from `configs/*.yaml`; CLI flags override them. Paths come from
  `.env` (see `.env.example`), falling back to the defaults in `utils.py` and `rag/config.py`.
- Source `env.sh` through an absolute path, never one derived from `"$0"`: `sbatch` copies the
  batch script to a spool directory on the compute node, so `$0`-relative paths resolve to
  nothing under `sbatch` while working fine under `bash script.sh`.
- `#SBATCH --output=` is resolved against the submit directory and takes no variable
  expansion, so submit from the repository root.
- `attn_implementation: flash_attention_2` in the configs needs `flash-attn`; switch to `sdpa`
  if it is not available.
- `cleanup_checkpoints()` deletes intermediate `checkpoint-*` directories after training,
  leaving only the final adapter.
- `data/instruct/2_prepare_description_prompts.py` needs a Qdrant index and
  `3_generate_descriptions.py` needs an OpenAI key. Their output is published, so neither is
  needed to reproduce the reported numbers.
- The `rag` and `ablation` tracks need a Qdrant index (~3.9GB per slot) under `$QDRANT_ROOT`.
  Slots are assigned in the TSVs — rag owns 1-15, ablation 16-23 — and must not overlap when
  the two tracks run concurrently.
- Evaluating `data/llm/instruct` yields 17 tasks; the reported table shows 15. The extra two
  are `structure_poor_metabolite_description` and `structure_rich_metabolite_description`.
  Pass `--tasks` to pin the published set.
- `description_rag` / `description_no_rag` are the same two prompts under alternate names, and
  the rag and ablation tracks emit them (`rag/generate_descriptions.py` sets `task_name`,
  `run_eval.py:ABLATION_LINKS` keys off it). `analyze_results.py:LONG_TASKS` therefore lists
  both name forms; dropping either silently skips long-form scoring.
