# Reporting & Export Visualizations

Date: 2025-09-25

## Where to Save
- Prefer per-run: `logs/<suite>/run_<timestamp>/`
- Generic analysis: `logs/analysis/`

## Export PNG
```python
plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches='tight')
```

## Export CSV (metrics)
```python
import csv
with open('logs/analysis/results_summary.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['name', 'cv_mean', 'cv_std'])
    for r in rows:
        w.writerow([r['name'], f"{r['cv_mean']:.2f}", f"{r['cv_std']:.2f}"])
```

## Export JSON
```python
import json
with open('logs/analysis/results_summary.json', 'w') as f:
    json.dump(rows, f, indent=2)
```

## Embed in Markdown Reports
```markdown
![Feature Set Comparison](feature_sets_comparison_bar.png)
```

## Tips
- Use consistent filenames with timestamps
- Keep figures at 1200–1600 px width for docs
- Prefer vector formats (SVG/PDF) when needed

