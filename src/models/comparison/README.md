# src/models/comparison

Stage ③ comparison models (ML/DL baselines vs the proposed GIN).
Baselines are graph-agnostic (flat metabolite features + covariates, same seeds/splits)
and write the same JSON schema as GIN, so `src/evaluation/summarize_gin.py` compares them
head-to-head.

- `train_ml.py` — LR, SVC, RF, XGBoost (GridSearchCV inner 5-fold)
- `train_mlp.py` — MLP
- `train_ft.py` — FT-Transformer
- `shared.py` — data loading + fold splits, byte-identical to `models/gin/trainer.py`
- `dl_common.py` — shared fold loop / pooled metrics for the two DL baselines

```bash
sbatch scripts/comparison/run_comparison_ml_case1.sh
sbatch scripts/comparison/run_comparison_mlp_case1.sh
sbatch scripts/comparison/run_comparison_ft_case1.sh
```
