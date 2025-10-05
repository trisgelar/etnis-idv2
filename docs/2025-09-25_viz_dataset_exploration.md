# Dataset Exploration Visualizations

Date: 2025-09-25

## Class Distribution
```python
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

classes, counts = np.unique(labels, return_counts=True)
sns.barplot(x=classes, y=counts)
plt.title('Images per Class')
plt.xlabel('Ethnicity'); plt.ylabel('Count')
savefig('logs/analysis/dataset_class_distribution.png')
```

## Sample Grid (RGB)
```python
import matplotlib.pyplot as plt

idxs = np.random.choice(len(images), size=10, replace=False)
cols = 5; rows = len(idxs)//cols + (len(idxs)%cols>0)
fig, axes = plt.subplots(rows, cols, figsize=(12, 6))
for ax, i in zip(axes.flat, idxs):
    ax.imshow(images[i])
    ax.set_title(labels[i]); ax.axis('off')
for ax in axes.flat[len(idxs):]: ax.axis('off')
savefig('logs/analysis/dataset_samples.png')
```

## Image Size Histogram
```python
h, w = [], []
for img in images:
    h.append(img.shape[0]); w.append(img.shape[1])

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.histplot(h, bins=30, ax=ax[0]); ax[0].set_title('Height')
sns.histplot(w, bins=30, ax=ax[1]); ax[1].set_title('Width')
savefig('logs/analysis/image_size_hist.png')
```


