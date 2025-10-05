# Cache System: Design, Best Practices, and Usage

Date: 2025-09-25

## Why a cache?
Preprocessing (resize, RGB→Gray/HSV) and feature extraction can be expensive. The cache lets us reuse intermediate arrays so we can:
- Resume runs
- Post-process results (models/plots) without redoing preprocessing
- Ensure reproducibility per run

## Folder layout
Two options are supported:

1) Global cache (legacy)
```
logs/cache/
  glcm_images.npy
  color_images.npy
  labels.npy
  resized_images.npy  (optional)
  images.npy          (optional)
```

2) Run-scoped cache (recommended)
```
logs/feature_sets_comparison/run_YYYYMMDD_HHMMSS/
  cache/
    glcm_images.npy
    color_images.npy
    labels.npy
```

The run-scoped cache guarantees that postprocessing for a run uses the exact same inputs as the evaluation that produced that run’s JSON results.

## How it’s used
- The exporter `scripts/export_top5_artifacts.py` now defaults to `--cache-dir <run-dir>/cache`.
- You can still pass a custom `--cache-dir` if needed.

## Producing a run-scoped cache
When running `tests/solid/test_solid_feature_sets.py`, ensure it saves cached arrays alongside the run directory. If not yet present, we can enhance that test to write:
```
os.makedirs(os.path.join(output_dir, 'cache'), exist_ok=True)
np.save(os.path.join(output_dir, 'cache', 'glcm_images.npy'), glcm_images)
np.save(os.path.join(output_dir, 'cache', 'color_images.npy'), color_images)
np.save(os.path.join(output_dir, 'cache', 'labels.npy'), labels)
```

## Exporting artifacts without recompute
```
env\Scripts\python.exe scripts\export_top5_artifacts.py \
  --run-dir logs\feature_sets_comparison\run_YYYYMMDD_HHMMSS
```
If `cache/` exists in the run directory, the exporter will use it automatically.

## Best practices
- Prefer run-scoped cache for strict reproducibility
- Keep global cache only for quick experiments; don’t mix datasets
- Clean up old caches periodically to save disk space
- Store `feature_sets_summary_*.json` and `feature_sets_ranked_*.json` with the same timestamp as the cache to keep artifacts aligned

## FAQ
- Q: What if cache files are missing?
  - A: The exporter will raise a clear error. Regenerate the run or copy cache from the evaluation phase.
- Q: Can I cache features too?
  - A: Yes, but we focus on preprocessed images to stay extractor-agnostic.


