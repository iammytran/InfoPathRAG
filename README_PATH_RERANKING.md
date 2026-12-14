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

Run the separate weight sensitivity study:

```bash
PYTHONPATH=. python3 -m src.experiment.experiments.infovqa_weights_sensitivity
```

The combined command runs both studies with raw and query z-score
normalization:

```bash
PYTHONPATH=. python3 -m src.experiment.experiments.infopathrag_hyperparameter_sensitivity
```

Use `--skip-plots` to skip PNG plots; aggregate result files remain CSV.
