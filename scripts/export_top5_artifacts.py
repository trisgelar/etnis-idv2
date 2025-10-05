import os
import json
import argparse
import numpy as np
import pickle
from typing import List, Dict

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import StratifiedKFold, train_test_split

# Project imports
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml_training.core.feature_extractors import (
    GLCFeatureExtractor,
    LBPFeatureExtractor,
    HOGFeatureExtractor,
    ColorHistogramFeatureExtractor,
    CombinedFeatureExtractor,
)
# TrainingLogger and ProgressTracker live in utils module
from ml_training.core.utils import TrainingLogger, ProgressTracker


def load_cached_preprocessed(cache_dir: str) -> Dict[str, np.ndarray]:
    """Load cached preprocessed arrays without recomputing.

    Expected files:
      - glcm_images.npy  (grayscale)
      - color_images.npy (HSV)
      - labels.npy
    """
    glcm_path = os.path.join(cache_dir, 'glcm_images.npy')
    color_path = os.path.join(cache_dir, 'color_images.npy')
    labels_path = os.path.join(cache_dir, 'labels.npy')

    if not (os.path.exists(glcm_path) and os.path.exists(color_path) and os.path.exists(labels_path)):
        raise FileNotFoundError(
            f"Missing cache files in {cache_dir}. Required: glcm_images.npy, color_images.npy, labels.npy"
        )

    glcm = np.load(glcm_path)
    color = np.load(color_path)
    labels = np.load(labels_path)

    return {"glcm": glcm, "color": color, "labels": labels}


def make_extractors_for_set(name: str, logger, progress) -> List:
    """Create extractor instances to match a feature set name."""
    parts = [p.strip() for p in name.split('+')]
    extractors = []
    for p in parts:
        if p == 'GLCM':
            extractors.append(GLCFeatureExtractor(logger, progress))
        elif p == 'LBP':
            extractors.append(LBPFeatureExtractor(logger, progress))
        elif p == 'HOG':
            extractors.append(HOGFeatureExtractor(logger, progress))
        elif p == 'HSV':
            extractors.append(ColorHistogramFeatureExtractor(logger, progress))
    return extractors


def safe_name(name: str) -> str:
    return name.replace('+', '_').replace('/', '_').replace('\\', '_')


def train_and_export(feature_set_name: str, pre: Dict[str, np.ndarray], run_dir: str,
                     n_estimators: int = 200, random_state: int = 0) -> None:
    logger = TrainingLogger(f'export_{safe_name(feature_set_name)}')
    progress = ProgressTracker(logger)

    # Build extractor pipeline
    extractors = make_extractors_for_set(feature_set_name, logger, progress)
    combo = CombinedFeatureExtractor(logger, progress)
    for ext in extractors:
        combo.add_extractor(ext)

    # Extract features using cached preprocessed arrays
    feats = combo.extract_features({"glcm": pre["glcm"], "color": pre["color"]})
    y = pre["labels"]

    # Cross-validated confusion matrix (aggregate)
    classes, _ = np.unique(y, return_counts=True)
    class_to_index = {c: i for i, c in enumerate(classes)}
    class_names = [str(c) for c in classes]
    agg_cm = np.zeros((len(classes), len(classes)), dtype=np.int64)

    cv = StratifiedKFold(n_splits=6, shuffle=True, random_state=220)
    importances_accum = np.zeros(feats.shape[1], dtype=np.float64)

    for train_idx, test_idx in cv.split(feats, y):
        X_train, X_test = feats[train_idx], feats[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        # Accumulate confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        agg_cm += cm

        # Accumulate importances
        importances_accum += clf.feature_importances_

    # Average importances
    importances = importances_accum / cv.get_n_splits()

    # Train final model on all data and save
    final_clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    final_clf.fit(feats, y)

    model_path = os.path.join(run_dir, f"{safe_name(feature_set_name)}_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(final_clf, f)
    print(f"Saved model: {model_path}")

    # Hold-out test confusion matrix & report (20% test split)
    X_train, X_test, y_train, y_test = train_test_split(
        feats, y, test_size=0.2, random_state=220, stratify=y
    )
    test_clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    test_clf.fit(X_train, y_train)
    y_pred_test = test_clf.predict(X_test)
    cm_test = confusion_matrix(y_test, y_pred_test, labels=classes)
    report_test = classification_report(y_test, y_pred_test, labels=classes, target_names=class_names)

    # Save plots
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        os.makedirs(run_dir, exist_ok=True)

        # Confusion matrix (counts and normalized)
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        sns.heatmap(agg_cm, annot=True, fmt='d', cmap='Blues', ax=ax[0],
                    xticklabels=class_names, yticklabels=class_names, cbar=False)
        ax[0].set_title(f'{feature_set_name} - Confusion (Counts)')

        cm_norm = agg_cm.astype(float) / np.maximum(agg_cm.sum(axis=1, keepdims=True), 1)
        sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Greens', ax=ax[1],
                    xticklabels=class_names, yticklabels=class_names, cbar=False)
        ax[1].set_title(f'{feature_set_name} - Confusion (Normalized)')
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, f'{safe_name(feature_set_name)}_confusion_matrix.png'),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Feature importances (top-20)
        order = np.argsort(importances)[::-1]
        top = 20 if feats.shape[1] >= 20 else feats.shape[1]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(range(top), importances[order[:top]])
        ax.set_title(f'{feature_set_name} - Top-{top} Feature Importances')
        ax.set_xticks(range(top))
        ax.set_xticklabels([f'f{i}' for i in order[:top]], rotation=60)
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, f'{safe_name(feature_set_name)}_feature_importances_top{top}.png'),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Test confusion matrix (counts and normalized)
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues', ax=ax[0],
                    xticklabels=class_names, yticklabels=class_names, cbar=False)
        ax[0].set_title(f'{feature_set_name} - Test Confusion (Counts)')

        cm_test_norm = cm_test.astype(float) / np.maximum(cm_test.sum(axis=1, keepdims=True), 1)
        sns.heatmap(cm_test_norm, annot=True, fmt='.2f', cmap='Greens', ax=ax[1],
                    xticklabels=class_names, yticklabels=class_names, cbar=False)
        ax[1].set_title(f'{feature_set_name} - Test Confusion (Normalized)')
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, f'{safe_name(feature_set_name)}_confusion_matrix_test.png'),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Save classification report text
        with open(os.path.join(run_dir, f'{safe_name(feature_set_name)}_classification_report_test.txt'), 'w', encoding='utf-8') as f:
            f.write(report_test)
    except Exception as e:
        print(f"Plotting failed for {feature_set_name}: {e}")


def main():
    parser = argparse.ArgumentParser(description='Export top-5 models and plots using cached preprocessed data')
    parser.add_argument('--run-dir', required=True,
                        help='Path to feature_sets_comparison run dir (e.g., logs/feature_sets_comparison/run_YYYYMMDD_HHMMSS)')
    parser.add_argument('--cache-dir', default=None,
                        help='Path to preprocessed cache. If omitted, uses <run-dir>/cache')
    args = parser.parse_args()

    ranked_file = None
    for f in os.listdir(args.run_dir):
        if f.startswith('feature_sets_ranked_') and f.endswith('.json'):
            ranked_file = os.path.join(args.run_dir, f)
            break
    if not ranked_file:
        raise FileNotFoundError('feature_sets_ranked_*.json not found in run dir')

    with open(ranked_file, 'r') as fh:
        ranked = json.load(fh)

    top5 = [row['name'] for row in ranked[:5]]
    print('Top-5 feature sets:', top5)

    cache_dir = args.cache_dir or os.path.join(args.run_dir, 'cache')
    pre = load_cached_preprocessed(cache_dir)

    for name in top5:
        train_and_export(name, pre, args.run_dir)

    print('Done.')


if __name__ == '__main__':
    main()


