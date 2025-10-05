#!/usr/bin/env python3
"""
Step 2: Feature Efficiency Analysis Visualization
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

def create_efficiency_analysis():
    """Create feature dimensionality vs performance scatter plot"""
    data = load_data()
    
    # Extract data
    names = [result['name'] for result in data]
    accuracies = [result['cv_mean'] for result in data]
    feature_counts = [result['feature_info']['total_features'] for result in data]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
    
    # Create scatter plot
    scatter = ax.scatter(feature_counts, accuracies, 
                       s=200, alpha=0.7, c=accuracies, 
                       cmap='viridis', edgecolors='black', linewidth=1)
    
    # Add labels for each point
    for i, (x, y, name) in enumerate(zip(feature_counts, accuracies, names)):
        ax.annotate(name, (x, y), xytext=(5, 5), textcoords='offset points',
                   fontsize=9, alpha=0.8)
    
    ax.set_xlabel('Number of Features')
    ax.set_ylabel('Cross-Validation Accuracy (%)')
    ax.set_title('Feature Dimensionality vs Performance\n(Size indicates accuracy level)')
    ax.grid(True, alpha=0.3)
    
    # Log scale for x-axis due to large range
    ax.set_xscale('log')
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Accuracy (%)')
    
    # Save plot
    output_dir = Path("paper_visualizations")
    output_dir.mkdir(exist_ok=True)
    
    plt.savefig(output_dir / 'feature_efficiency_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved: {output_dir / 'feature_efficiency_analysis.png'}")
    
    # Calculate efficiency (accuracy per feature)
    efficiency = [acc / count for acc, count in zip(accuracies, feature_counts)]
    most_efficient_idx = np.argmax(efficiency)
    
    print("\n🔍 EFFICIENCY FINDINGS:")
    print(f"⚡ Most Efficient: {names[most_efficient_idx]} ({efficiency[most_efficient_idx]:.4f} accuracy/feature)")
    print(f"📊 HSV Efficiency: {efficiency[0]:.4f} (HSV is first in ranked data)")
    print(f"📊 HOG Efficiency: {efficiency[2]:.4f} (HOG has 34,596 features)")

if __name__ == "__main__":
    create_efficiency_analysis()
