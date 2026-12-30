# Experiment results

The obsolete pilot files under `baseline/` were retired together, including their manifest, page-level demo, request dumps and test output. The current retrieval queries are in [data/prepared/retrieval/dev.jsonl](../data/prepared/retrieval/dev.jsonl).

See the [experiment report](../docs/experiment_report.md) for historical scores and coverage. For new experiments, follow the [run instructions](../README.md). Named runs use `results/dev120/runs/<name>/` or `results/test40/runs/<name>/`. Keep local predictions, journals and backup archives out of Git.

To evaluate a saved run without calling a model, pass its actual name to `scripts/evaluate.py` with `--dataset DEV120` or `--dataset TEST40` and `--run NAME`. Omit `--run` only for an original archive installed directly under the split directory.
