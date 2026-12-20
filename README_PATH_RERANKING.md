# InfoPathRAG Path-Aware Reranking

The default MEHR candidate selection is unchanged. Path-aware reranking is
opt-in and reranks the cached MEHR candidate facts with
`alpha * fact_score + beta * tile_score + gamma * root_score`.

Run the test ablation on `QAs_test.json`:

```bash
PYTHONPATH=. python3 -m src.experiment.experiments.infopathrag_ablation \
  --ablation-type reranking \
  --root-k 100 --tile-k 100 --final-k 10 \
  --normalization raw
```

The script uses equal fact/tile/root weights by default. Pass
`--weights-file` to use a different full-path weight configuration. It writes
`path_reranking_test_summary.json`,
`path_reranking_per_query.jsonl`, and
`path_score_distributions.json`.

## Hyperparameter sensitivity

The top-k study searches the full Cartesian grid of `root_k`, `tile_k`, and
`top_entry_k` over `{2, 4, 8, 16, 32, 64, 128, 256, 512}` (729 configurations).
`final_k` is held at 30 by default. Run it with raw path scores:

```bash
PYTHONPATH=. python3 -m src.experiment.experiments.infovqa_topk_grid_search
```

The top-k results are saved as CSV under
`algorithm_results/InfoPathRAG/InfoVQA/topk_grid_search_raw/`, including
`topk/summary.csv` and `topk/best_by_recall_at_1.csv`.

To resume an interrupted full top-k grid search, use the same output directory,
QA file, and `final-k` as the original run:

```bash
PYTHONPATH=. python3 -m src.experiment.experiments.infovqa_topk_grid_search \
  --resume --resume-log debug/infopathrag_ablation.log
```

Resume loads completed rows from `topk/summary.csv` when available. If there is
no checkpoint yet, it recovers completed configurations from the log and
re-runs any configuration that was started but not completed. The resumed run
updates `topk/summary.csv` after every completed configuration, so future
interruptions can resume from that checkpoint. Log-recovered metrics retain the
six decimal places recorded in the log.

To run one configuration and write per-query JSONL artifacts, pass its
`root_k`, `tile_k`, and `top_entry_k` values:

```bash
PYTHONPATH=. python3 -m src.experiment.experiments.infovqa_topk_grid_search \
  --single-top-k --root-k 2 --tile-k 2 --top-entry-k 2 --final-k 30
```

The per-query files are written under
`algorithm_results/InfoPathRAG/InfoVQA/topk_grid_search_raw/topk/raw/r2_t2_e2/`.
Run the focused Recall@1 test with:

```bash
PYTHONPATH=. python3 -m unittest \
  src.experiment.experiments.test_infopathrag_hyperparameter_sensitivity
```

Run the separate weight sensitivity study:

```bash
PYTHONPATH=. python3 -m src.experiment.experiments.infovqa_weights_sensitivity
```

The weight study now searches all 66 `(fact, tile, root)` combinations with
non-negative weights that sum to 1 in steps of 0.1. Progress and Recall@1/MRR@3
for each combination are written to the experiment log; results are saved in
`algorithm_results/InfoPathRAG/InfoVQA/weights_sensitivity_raw/weights/summary.csv`.

The combined command runs both studies with raw and query z-score
normalization:

```bash
PYTHONPATH=. python3 -m src.experiment.experiments.infopathrag_hyperparameter_sensitivity
```

Use `--skip-plots` to skip PNG plots; aggregate result files remain CSV.

## FAISS GPU indexes

InfoPathRAG builds its root, tile, and fact FAISS indexes on CPU by default.
To explicitly request FAISS GPU 0 for those indexes, set
`INFOPATHRAG_FAISS_GPU=0` before starting retrieval. To shard each index across
all eight GPUs, set `INFOPATHRAG_FAISS_GPUS` to their comma-separated device
ids. Each FAISS search is distributed across the selected GPU shards, and FAISS
merges their top-k results. This does not move the rest of retrieval and
reranking onto the GPUs. The installed FAISS build must include multi-GPU
support; if it does not, index creation fails instead of silently falling back.

```bash
unset INFOPATHRAG_FAISS_GPU
export INFOPATHRAG_FAISS_GPUS=0,1,2,3,4,5,6,7
PYTHONPATH=. python3 -m src.experiment.experiments.infovqa_topk_grid_search \
  --single-top-k --root-k 2 --tile-k 2 --top-entry-k 4 --final-k 30
```

Check the installed FAISS GPU capability with:

```bash
PYTHONPATH=. python3 -m unittest src.lilac.retriever.test_indexer_gpu
```

To create an isolated FAISS GPU environment by cloning `lilac-baseline`, run:

```bash
bash scripts/create_lilac_faissgpu_env.sh
```

The script installs the PyPI `faiss-gpu==1.16.1` wheel (CUDA 12.6 runtime) in
the clone, leaves the baseline's PyTorch version unchanged, then runs a GPU
index/search smoke test. Override `BASE_ENV_PREFIX` or `NEW_ENV_PREFIX` if the
environment paths differ. During cloning it disables Conda's pip
interoperability for that command, which avoids treating the baseline's
pip-installed packages as Conda channel packages. If cloning succeeded but a
later install step failed, resume setup with:

```bash
RESUME_EXISTING=1 bash scripts/create_lilac_faissgpu_env.sh
```
