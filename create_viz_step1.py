#!/usr/bin/env python3
"""
Step 1: Basic Performance Comparison Visualization
Following SOLID principles and CLEAR methodology
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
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

def create_performance_comparison():
    """Create performance comparison bar chart"""
    data = load_data()
    
    # Extract data
    names = [result['name'] for result in data]
    accuracies = [result['cv_mean'] for result in data]
    stds = [result['cv_std'] for result in data]
    
    # Sort by accuracy
    sorted_indices = np.argsort(accuracies)[::-1]
    sorted_names = [names[i] for i in sorted_indices]
    sorted_acc = [accuracies[i] for i in sorted_indices]
    sorted_stds = [stds[i] for i in sorted_indices]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
    
    bars = ax.barh(range(len(sorted_names)), sorted_acc, 
                  xerr=sorted_stds, capsize=5, alpha=0.8)
    
    # Color bars
    colors = plt.cm.viridis(np.linspace(0, 1, len(sorted_names)))
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names)
    ax.set_xlabel('Cross-Validation Accuracy (%)')
    ax.set_title('Feature Set Performance Comparison\n(Random Forest Classifier, 6-Fold CV)')
    ax.grid(True, alpha=0.3)
    
    # Add value labels
    for i, (acc, std) in enumerate(zip(sorted_acc, sorted_stds)):
        ax.text(acc + std + 0.5, i, f'{acc:.2f}±{std:.2f}%', 
               va='center', fontweight='bold')
    
    # Save plot
    output_dir = Path("paper_visualizations")
    output_dir.mkdir(exist_ok=True)
    
    plt.savefig(output_dir / 'feature_performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved: {output_dir / 'feature_performance_comparison.png'}")
    
    # Print key findings
    print("\n🔍 KEY FINDINGS:")
    print(f"🏆 Best: {sorted_names[0]} ({sorted_acc[0]:.2f}%)")
    print(f"📉 Worst: {sorted_names[-1]} ({sorted_acc[-1]:.2f}%)")
    print(f"📊 Range: {sorted_acc[0] - sorted_acc[-1]:.2f}%")

if __name__ == "__main__":
    create_performance_comparison()
