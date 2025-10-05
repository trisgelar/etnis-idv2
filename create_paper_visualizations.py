#!/usr/bin/env python3
"""
Comprehensive Visualization Script for Ethnicity Recognition Paper
Creates publication-ready plots from feature comparison data
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set publication-quality style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class PaperVisualizations:
    def __init__(self, data_path):
        """Initialize with data from feature comparison results"""
        self.data_path = Path(data_path)
        self.load_data()
        self.setup_plotting()
        
    def load_data(self):
        """Load feature comparison data"""
        with open(self.data_path / "feature_sets_ranked_20250925_133309.json", 'r') as f:
            self.ranked_data = json.load(f)
        
        with open(self.data_path / "feature_sets_summary_20250925_133309.json", 'r') as f:
            self.summary_data = json.load(f)
        
        # Extract key metrics
        self.feature_sets = []
        self.accuracies = []
        self.stds = []
        self.feature_counts = []
        self.cv_scores = []
        
        for result in self.ranked_data:
            self.feature_sets.append(result['name'])
            self.accuracies.append(result['cv_mean'])
            self.stds.append(result['cv_std'])
            self.feature_counts.append(result['feature_info']['total_features'])
            
            # Parse CV scores
            cv_str = result['cv_results']['cv_scores']
            cv_scores = np.fromstring(cv_str.strip('[]'), sep=' ')
            self.cv_scores.append(cv_scores)
    
    def setup_plotting(self):
        """Setup matplotlib for publication quality"""
        plt.rcParams.update({
            'font.size': 12,
            'axes.titlesize': 14,
            'axes.labelsize': 12,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 10,
            'figure.titlesize': 16,
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.1
        })
    
    def create_performance_comparison(self):
        """1. Feature Set Performance Comparison (Bar Chart)"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Sort by accuracy for better visualization
        sorted_indices = np.argsort(self.accuracies)[::-1]
        sorted_sets = [self.feature_sets[i] for i in sorted_indices]
        sorted_acc = [self.accuracies[i] for i in sorted_indices]
        sorted_stds = [self.stds[i] for i in sorted_indices]
        
        bars = ax.barh(range(len(sorted_sets)), sorted_acc, 
                      xerr=sorted_stds, capsize=5, alpha=0.8)
        
        # Color bars based on performance
        colors = plt.cm.viridis(np.linspace(0, 1, len(sorted_sets)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        ax.set_yticks(range(len(sorted_sets)))
        ax.set_yticklabels(sorted_sets)
        ax.set_xlabel('Cross-Validation Accuracy (%)')
        ax.set_title('Feature Set Performance Comparison\n(Random Forest Classifier, 6-Fold CV)')
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, (acc, std) in enumerate(zip(sorted_acc, sorted_stds)):
            ax.text(acc + std + 0.5, i, f'{acc:.2f}±{std:.2f}%', 
                   va='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('feature_performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_efficiency_analysis(self):
        """2. Feature Dimensionality vs Performance (Scatter Plot)"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create scatter plot
        scatter = ax.scatter(self.feature_counts, self.accuracies, 
                           s=200, alpha=0.7, c=self.accuracies, 
                           cmap='viridis', edgecolors='black', linewidth=1)
        
        # Add labels for each point
        for i, (x, y, name) in enumerate(zip(self.feature_counts, self.accuracies, self.feature_sets)):
            ax.annotate(name, (x, y), xytext=(5, 5), textcoords='offset points',
                       fontsize=9, alpha=0.8)
        
        ax.set_xlabel('Number of Features')
        ax.set_ylabel('Cross-Validation Accuracy (%)')
        ax.set_title('Feature Dimensionality vs Performance\n(Size indicates accuracy level)')
        ax.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Accuracy (%)')
        
        # Log scale for x-axis due to large range
        ax.set_xscale('log')
        
        plt.tight_layout()
        plt.savefig('feature_efficiency_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_cv_stability_analysis(self):
        """3. Cross-Validation Score Distribution (Box Plot)"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Prepare data for box plot
        cv_data = []
        cv_labels = []
        
        for i, scores in enumerate(self.cv_scores):
            cv_data.append(scores)
            cv_labels.append(self.feature_sets[i])
        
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
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig('cv_stability_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_efficiency_bubble_chart(self):
        """4. Performance vs Feature Count Efficiency (Bubble Chart)"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Calculate efficiency (accuracy per feature)
        efficiency = [acc / count for acc, count in zip(self.accuracies, self.feature_counts)]
        
        # Create bubble chart
        scatter = ax.scatter(self.feature_counts, self.accuracies, 
                           s=[eff * 10000 for eff in efficiency],  # Bubble size
                           alpha=0.6, c=efficiency, cmap='plasma',
                           edgecolors='black', linewidth=1)
        
        # Add labels
        for i, (x, y, name, eff) in enumerate(zip(self.feature_counts, self.accuracies, 
                                                 self.feature_sets, efficiency)):
            ax.annotate(f'{name}\n({eff:.3f})', (x, y), xytext=(5, 5), 
                       textcoords='offset points', fontsize=9, alpha=0.8)
        
        ax.set_xlabel('Number of Features (log scale)')
        ax.set_ylabel('Cross-Validation Accuracy (%)')
        ax.set_title('Feature Efficiency Analysis\n(Bubble size = Accuracy/Feature Count)')
        ax.set_xscale('log')
        ax.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Efficiency (Accuracy/Features)')
        
        plt.tight_layout()
        plt.savefig('efficiency_bubble_chart.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_cv_fold_analysis(self):
        """5. Cross-Validation Fold Analysis (Line Plot)"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        fold_numbers = range(1, 7)  # 6 folds
        
        # Plot lines for each feature set
        for i, (scores, name) in enumerate(zip(self.cv_scores, self.feature_sets)):
            ax.plot(fold_numbers, scores, marker='o', linewidth=2, 
                   markersize=6, label=name, alpha=0.8)
        
        ax.set_xlabel('Cross-Validation Fold')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Cross-Validation Performance Across Folds\n(Shows consistency and stability)')
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.set_xticks(fold_numbers)
        
        plt.tight_layout()
        plt.savefig('cv_fold_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_summary_table(self):
        """6. Create a summary table for the paper"""
        # Create DataFrame
        df = pd.DataFrame({
            'Feature Set': self.feature_sets,
            'Accuracy (%)': [f"{acc:.2f} ± {std:.2f}" for acc, std in zip(self.accuracies, self.stds)],
            'Features': self.feature_counts,
            'Efficiency': [f"{acc/count:.4f}" for acc, count in zip(self.accuracies, self.feature_counts)],
            'Min CV': [f"{min(scores):.2f}" for scores in self.cv_scores],
            'Max CV': [f"{max(scores):.2f}" for scores in self.cv_scores]
        })
        
        # Sort by accuracy
        df = df.sort_values('Accuracy (%)', ascending=False)
        
        # Save as CSV
        df.to_csv('feature_comparison_summary.csv', index=False)
        
        # Create formatted table for paper
        print("\n" + "="*80)
        print("FEATURE SET COMPARISON SUMMARY")
        print("="*80)
        print(df.to_string(index=False))
        print("="*80)
        
        return df
    
    def create_all_visualizations(self):
        """Generate all visualizations"""
        print("Creating comprehensive visualizations for your paper...")
        
        # Create output directory
        output_dir = Path("paper_visualizations")
        output_dir.mkdir(exist_ok=True)
        
        # Change to output directory
        import os
        os.chdir(output_dir)
        
        # Generate all plots
        self.create_performance_comparison()
        self.create_efficiency_analysis()
        self.create_cv_stability_analysis()
        self.create_efficiency_bubble_chart()
        self.create_cv_fold_analysis()
        
        # Create summary table
        summary_df = self.create_summary_table()
        
        print(f"\n✅ All visualizations saved to: {output_dir.absolute()}")
        print("\n📊 Generated visualizations:")
        print("1. feature_performance_comparison.png - Bar chart of accuracies")
        print("2. feature_efficiency_analysis.png - Scatter plot of features vs accuracy")
        print("3. cv_stability_analysis.png - Box plots of CV distributions")
        print("4. efficiency_bubble_chart.png - Bubble chart showing efficiency")
        print("5. cv_fold_analysis.png - Line plot of CV fold performance")
        print("6. feature_comparison_summary.csv - Summary table")
        
        return summary_df

def main():
    """Main function to run visualizations"""
    data_path = Path("D:/Projects/game-issat/etnis-id/logs/feature_sets_comparison/run_20250925_133309")
    
    if not data_path.exists():
        print(f"❌ Data path not found: {data_path}")
        return
    
    # Create visualizations
    viz = PaperVisualizations(data_path)
    summary_df = viz.create_all_visualizations()
    
    # Print key findings
    print("\n🔍 KEY FINDINGS FOR YOUR PAPER:")
    print("="*50)
    best_idx = np.argmax(viz.accuracies)
    worst_idx = np.argmin(viz.accuracies)
    
    print(f"🏆 Best Performance: {viz.feature_sets[best_idx]} ({viz.accuracies[best_idx]:.2f}%)")
    print(f"📉 Worst Performance: {viz.feature_sets[worst_idx]} ({viz.accuracies[worst_idx]:.2f}%)")
    print(f"⚡ Most Efficient: HSV ({viz.accuracies[0]/viz.feature_counts[0]:.4f} accuracy/feature)")
    print(f"📊 Performance Range: {max(viz.accuracies) - min(viz.accuracies):.2f}%")
    print(f"🎯 Average Accuracy: {np.mean(viz.accuracies):.2f}%")

if __name__ == "__main__":
    main()
