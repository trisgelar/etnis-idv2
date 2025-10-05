# Cross-Validation & Model Comparison Visualizations

Date: 2025-09-25

## Compare Feature Sets (per our test output JSON)
```python
import json, os
import seaborn as sns

run_dir = 'logs/feature_sets_comparison/run_YYYYMMDD_HHMMSS'
files = [f for f in os.listdir(run_dir) if f.endswith('_results.json')]
rows = []
for f in files:
    with open(os.path.join(run_dir, f), 'r') as fh:
        d = json.load(fh)
    rows.append({'name': d['name'], 'cv_mean': d['cv_mean'], 'cv_std': d['cv_std']})

rows = sorted(rows, key=lambda r: r['cv_mean'], reverse=True)
sns.barplot(x='cv_mean', y='name', data=rows, orient='h')
plt.xlabel('Accuracy (%)')
plt.ylabel('Feature Set')
plt.title('Feature Set Comparison (CV Mean ± Std)')
savefig(os.path.join(run_dir, 'feature_sets_comparison_bar.png'))
```

## Error Bars
```python
import numpy as np

names = [r['name'] for r in rows]
means = np.array([r['cv_mean'] for r in rows])
stds = np.array([r['cv_std'] for r in rows])
plt.figure(figsize=(10, 6))
plt.errorbar(means, range(len(names)), xerr=stds, fmt='o')
plt.yticks(range(len(names)), names)
plt.xlabel('Accuracy (%)')
plt.title('CV Mean with Std Error Bars')
savefig(os.path.join(run_dir, 'feature_sets_comparison_errorbars.png'))
```


