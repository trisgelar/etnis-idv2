# Feature Importance & Selection Visualizations

Date: 2025-09-25

## RandomForest Feature Importances
```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=200, random_state=0)
rf.fit(X, y)
imp = rf.feature_importances_
order = np.argsort(imp)[::-1]

TOPK = 20
top_idx = order[:TOPK]
plt.figure(figsize=(10, 6))
plt.bar(range(TOPK), imp[top_idx])
plt.xticks(range(TOPK), [f'f{i}' for i in top_idx], rotation=60)
plt.title('Top-20 Feature Importances (RF)')
savefig('logs/analysis/feature_importances_top20.png')
```

## Grouped Importances (GLCM/LBP/HOG/HSV)
```python
# If you know feature spans per extractor, aggregate by group
spans = {
    'GLCM': (0, 20),
    'LBP': (20, 30),
    'HOG': (30, 100),
    'HSV': (100, 132),
}

group_scores = {}
for name, (s, e) in spans.items():
    group_scores[name] = float(np.sum(imp[s:e]))

plt.figure(figsize=(7,5))
plt.bar(list(group_scores.keys()), list(group_scores.values()))
plt.title('Importance by Feature Group')
savefig('logs/analysis/feature_importance_grouped.png')
```

## Permutation Importance (optional)
```python
from sklearn.inspection import permutation_importance

r = permutation_importance(rf, X, y, scoring='accuracy', n_repeats=10, random_state=0)
pi = r.importances_mean
order = np.argsort(pi)[::-1]
plt.figure(figsize=(10, 6))
plt.bar(range(TOPK), pi[order[:TOPK]])
plt.title('Permutation Importance (Top-20)')
savefig('logs/analysis/permutation_importance_top20.png')
```

