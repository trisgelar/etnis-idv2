# Metrics & Confusion Matrix Visualizations

Date: 2025-09-25

## Confusion Matrix (sklearn + seaborn)
```python
from sklearn.metrics import confusion_matrix
import seaborn as sns
import numpy as np

cm = confusion_matrix(y_true, y_pred, labels=classes)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax[0], cbar=False,
            xticklabels=classes, yticklabels=classes)
ax[0].set_title('Confusion Matrix (Counts)')

sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Greens', ax=ax[1], cbar=False,
            xticklabels=classes, yticklabels=classes)
ax[1].set_title('Confusion Matrix (Normalized)')

savefig('logs/analysis/confusion_matrix_side_by_side.png')
```

## CV Score Distribution
```python
import numpy as np
import seaborn as sns

scores = np.array(cv_scores) * 100
sns.boxplot(x=scores)
sns.stripplot(x=scores, color='black', alpha=0.6)
plt.xlabel('Accuracy (%)')
plt.title('Cross-Validation Accuracy Distribution')
savefig('logs/analysis/cv_accuracy_distribution.png')
```


