#!/usr/bin/env python3
"""
Step 3: Cross-Validation Stability Analysis
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Set publication-quality style
plt.rcParams.update({
    'font.size': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

def load_data():
    """Load feature comparison data"""
    data_path = Path("D:/Projects/game-issat/etnis-id/logs/feature_sets_comparison/run_20250925_133309")
    
    with open(data_path / "feature_sets_ranked_20250925_133309.json", 'r') as f:
        data = json.load(f)
    
    return data

def create_cv_stability_analysis():
    """Create cross-validation score distribution box plot"""
    data = load_data()
    
    # Prepare data for box plot
    cv_data = []
    cv_labels = []
    
    for result in data:
        # Parse CV scores
        cv_str = result['cv_results']['cv_scores']
        cv_scores = np.fromstring(cv_str.strip('[]'), sep=' ').tolist()
        cv_data.append(cv_scores)
        cv_labels.append(result['name'])
    
    # Create plot
    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
    
    # Create box plot
    box_plot = ax.boxplot(cv_data, labels=cv_labels, patch_artist=True)
    
    # Color boxes based on mean accuracy
    colors = plt.cm.viridis(np.linspace(0, 1, len(cv_data)))
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('Cross-Validation Accuracy (%)')
    ax.set_title('Cross-Validation Score Distribution\n(Shows model stability across 6 folds)')
    ax.grid(True, alpha=0.3)
    
    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    
    # Save plot
    output_dir = Path("paper_visualizations")
    output_dir.mkdir(exist_ok=True)
    
    plt.savefig(output_dir / 'cv_stability_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved: {output_dir / 'cv_stability_analysis.png'}")
    
    # Calculate stability metrics
    print("\n🔍 STABILITY FINDINGS:")
    for i, (result, scores) in enumerate(zip(data, cv_data)):
        std_dev = np.std(scores)
        min_score = min(scores)
        max_score = max(scores)
        range_score = max_score - min_score
        
        print(f"📊 {result['name']}:")
        print(f"   Std Dev: {std_dev:.2f}%")
        print(f"   Range: {range_score:.2f}% ({min_score:.2f}% - {max_score:.2f}%)")
        
        if i < 2:  # Show details for top 2
            print(f"   CV Scores: {[f'{s:.2f}' for s in scores]}")
        print()

if __name__ == "__main__":
    create_cv_stability_analysis()
