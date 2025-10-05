#!/usr/bin/env python3
"""
Publication-Ready Visualizations for Ethnicity Recognition Paper
Following SOLID principles and CLEAR methodology

Author: AI Assistant
Date: 2025
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Set publication-quality style
plt.style.use('seaborn-v0_8-whitegrid')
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

@dataclass
class FeatureSetResult:
    """Data class for feature set results - Single Responsibility"""
    name: str
    accuracy: float
    std: float
    feature_count: int
    cv_scores: List[float]
    extractors: List[Dict[str, Any]]

@dataclass
class VisualizationConfig:
    """Configuration for visualizations - Open/Closed Principle"""
    output_dir: Path
    dpi: int = 300
    font_family: str = 'Roboto Condensed'
    figure_size: Tuple[int, int] = (12, 8)
    color_palette: str = 'viridis'
    
    # CLEAR methodology colors
    primary_color: str = '#1f77b4'
    secondary_color: str = '#2ca02c'
    accent_color: str = '#ff7f0e'
    text_color: str = '#333333'
    grid_color: str = '#cccccc'

class DataLoader:
    """Single Responsibility: Load and parse feature comparison data"""
    
    def __init__(self, data_path: Path):
        self.data_path = data_path
    
    def load_data(self) -> List[FeatureSetResult]:
        """Load and parse feature comparison data"""
        try:
            with open(self.data_path / "feature_sets_ranked_20250925_133309.json", 'r') as f:
                ranked_data = json.load(f)
            
            results = []
            for result in ranked_data:
                # Parse CV scores
                cv_str = result['cv_results']['cv_scores']
                cv_scores = np.fromstring(cv_str.strip('[]'), sep=' ').tolist()
                
                feature_result = FeatureSetResult(
                    name=result['name'],
                    accuracy=result['cv_mean'],
                    std=result['cv_std'],
                    feature_count=result['feature_info']['total_features'],
                    cv_scores=cv_scores,
                    extractors=result['feature_info']['extractors']
                )
                results.append(feature_result)
            
            return results
        except Exception as e:
            raise RuntimeError(f"Failed to load data: {e}")

class BaseVisualization(ABC):
    """Abstract base class for visualizations - Open/Closed Principle"""
    
    def __init__(self, config: VisualizationConfig):
        self.config = config
    
    @abstractmethod
    def create_plot(self, data: List[FeatureSetResult]) -> plt.Figure:
        """Create the visualization"""
        pass
    
    def save_plot(self, fig: plt.Figure, filename: str) -> None:
        """Save plot to file"""
        output_path = self.config.output_dir / filename
        fig.savefig(output_path, dpi=self.config.dpi, bbox_inches='tight')
        print(f"✅ Saved: {output_path}")
    
    def apply_clear_styling(self, ax: plt.Axes) -> None:
        """Apply CLEAR methodology styling"""
        # Remove spines
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        
        # Set grid
        ax.grid(True, color=self.config.grid_color, alpha=0.3, linestyle='-', linewidth=0.5)
        
        # Set font
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontname(self.config.font_family)
        
        ax.set_xlabel(ax.get_xlabel(), fontname=self.config.font_family)
        ax.set_ylabel(ax.get_ylabel(), fontname=self.config.font_family)

class PerformanceComparisonVisualization(BaseVisualization):
    """Feature Set Performance Comparison - Single Responsibility"""
    
    def create_plot(self, data: List[FeatureSetResult]) -> plt.Figure:
        fig, ax = plt.subplots(figsize=self.config.figure_size, dpi=self.config.dpi)
        
        # Sort by accuracy for better visualization
        sorted_data = sorted(data, key=lambda x: x.accuracy, reverse=True)
        
        names = [d.name for d in sorted_data]
        accuracies = [d.accuracy for d in sorted_data]
        stds = [d.std for d in sorted_data]
        
        # Create horizontal bar chart
        y_pos = np.arange(len(names))
        bars = ax.barh(y_pos, accuracies, xerr=stds, capsize=5, alpha=0.8)
        
        # Color bars based on performance
        colors = plt.cm.get_cmap(self.config.color_palette)(np.linspace(0, 1, len(names)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names)
        ax.set_xlabel('Cross-Validation Accuracy (%)')
        ax.set_title('Feature Set Performance Comparison\n(Random Forest Classifier, 6-Fold CV)')
        
        # Add value labels on bars
        for i, (acc, std) in enumerate(zip(accuracies, stds)):
            ax.text(acc + std + 0.5, i, f'{acc:.2f}±{std:.2f}%', 
                   va='center', fontweight='bold', fontname=self.config.font_family)
        
        self.apply_clear_styling(ax)
        return fig

class EfficiencyAnalysisVisualization(BaseVisualization):
    """Feature Dimensionality vs Performance Analysis"""
    
    def create_plot(self, data: List[FeatureSetResult]) -> plt.Figure:
        fig, ax = plt.subplots(figsize=self.config.figure_size, dpi=self.config.dpi)
        
        feature_counts = [d.feature_count for d in data]
        accuracies = [d.accuracy for d in data]
        names = [d.name for d in data]
        
        # Create scatter plot
        scatter = ax.scatter(feature_counts, accuracies, 
                           s=200, alpha=0.7, c=accuracies, 
                           cmap=self.config.color_palette, 
                           edgecolors='black', linewidth=1)
        
        # Add labels for each point
        for i, (x, y, name) in enumerate(zip(feature_counts, accuracies, names)):
            ax.annotate(name, (x, y), xytext=(5, 5), textcoords='offset points',
                       fontsize=9, alpha=0.8, fontname=self.config.font_family)
        
        ax.set_xlabel('Number of Features')
        ax.set_ylabel('Cross-Validation Accuracy (%)')
        ax.set_title('Feature Dimensionality vs Performance\n(Size indicates accuracy level)')
        
        # Log scale for x-axis due to large range
        ax.set_xscale('log')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Accuracy (%)')
        
        self.apply_clear_styling(ax)
        return fig

class CVStabilityVisualization(BaseVisualization):
    """Cross-Validation Score Distribution Analysis"""
    
    def create_plot(self, data: List[FeatureSetResult]) -> plt.Figure:
        fig, ax = plt.subplots(figsize=self.config.figure_size, dpi=self.config.dpi)
        
        # Prepare data for box plot
        cv_data = [d.cv_scores for d in data]
        cv_labels = [d.name for d in data]
        
        # Create box plot
        box_plot = ax.boxplot(cv_data, labels=cv_labels, patch_artist=True)
        
        # Color boxes based on mean accuracy
        colors = plt.cm.get_cmap(self.config.color_palette)(np.linspace(0, 1, len(cv_data)))
        for patch, color in zip(box_plot['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_ylabel('Cross-Validation Accuracy (%)')
        ax.set_title('Cross-Validation Score Distribution\n(Shows model stability across 6 folds)')
        
        # Rotate x labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        
        self.apply_clear_styling(ax)
        return fig

class EfficiencyBubbleVisualization(BaseVisualization):
    """Performance vs Feature Count Efficiency Bubble Chart"""
    
    def create_plot(self, data: List[FeatureSetResult]) -> plt.Figure:
        fig, ax = plt.subplots(figsize=self.config.figure_size, dpi=self.config.dpi)
        
        feature_counts = [d.feature_count for d in data]
        accuracies = [d.accuracy for d in data]
        names = [d.name for d in data]
        
        # Calculate efficiency (accuracy per feature)
        efficiency = [acc / count for acc, count in zip(accuracies, feature_counts)]
        
        # Create bubble chart
        scatter = ax.scatter(feature_counts, accuracies, 
                           s=[eff * 10000 for eff in efficiency],  # Bubble size
                           alpha=0.6, c=efficiency, cmap='plasma',
                           edgecolors='black', linewidth=1)
        
        # Add labels
        for i, (x, y, name, eff) in enumerate(zip(feature_counts, accuracies, names, efficiency)):
            ax.annotate(f'{name}\n({eff:.3f})', (x, y), xytext=(5, 5), 
                       textcoords='offset points', fontsize=9, alpha=0.8,
                       fontname=self.config.font_family)
        
        ax.set_xlabel('Number of Features (log scale)')
        ax.set_ylabel('Cross-Validation Accuracy (%)')
        ax.set_title('Feature Efficiency Analysis\n(Bubble size = Accuracy/Feature Count)')
        ax.set_xscale('log')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Efficiency (Accuracy/Features)')
        
        self.apply_clear_styling(ax)
        return fig

class CVFoldAnalysisVisualization(BaseVisualization):
    """Cross-Validation Fold Analysis Line Plot"""
    
    def create_plot(self, data: List[FeatureSetResult]) -> plt.Figure:
        fig, ax = plt.subplots(figsize=self.config.figure_size, dpi=self.config.dpi)
        
        fold_numbers = range(1, 7)  # 6 folds
        
        # Plot lines for each feature set
        for i, result in enumerate(data):
            ax.plot(fold_numbers, result.cv_scores, marker='o', linewidth=2, 
                   markersize=6, label=result.name, alpha=0.8)
        
        ax.set_xlabel('Cross-Validation Fold')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Cross-Validation Performance Across Folds\n(Shows consistency and stability)')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.set_xticks(fold_numbers)
        
        self.apply_clear_styling(ax)
        return fig

class SummaryTableGenerator:
    """Generate summary table for the paper"""
    
    def __init__(self, config: VisualizationConfig):
        self.config = config
    
    def create_summary_table(self, data: List[FeatureSetResult]) -> pd.DataFrame:
        """Create a summary table for the paper"""
        df = pd.DataFrame({
            'Feature Set': [d.name for d in data],
            'Accuracy (%)': [f"{d.accuracy:.2f} ± {d.std:.2f}" for d in data],
            'Features': [d.feature_count for d in data],
            'Efficiency': [f"{d.accuracy/d.feature_count:.4f}" for d in data],
            'Min CV': [f"{min(d.cv_scores):.2f}" for d in data],
            'Max CV': [f"{max(d.cv_scores):.2f}" for d in data]
        })
        
        # Sort by accuracy
        df = df.sort_values('Accuracy (%)', ascending=False)
        
        # Save as CSV
        output_path = self.config.output_dir / 'feature_comparison_summary.csv'
        df.to_csv(output_path, index=False)
        print(f"✅ Saved: {output_path}")
        
        return df

class VisualizationFactory:
    """Factory for creating visualizations - Factory Pattern"""
    
    @staticmethod
    def create_visualization(viz_type: str, config: VisualizationConfig) -> BaseVisualization:
        """Create visualization based on type"""
        visualizations = {
            'performance': PerformanceComparisonVisualization,
            'efficiency': EfficiencyAnalysisVisualization,
            'stability': CVStabilityVisualization,
            'bubble': EfficiencyBubbleVisualization,
            'cv_folds': CVFoldAnalysisVisualization
        }
        
        if viz_type not in visualizations:
            raise ValueError(f"Unknown visualization type: {viz_type}")
        
        return visualizations[viz_type](config)

class PaperVisualizationManager:
    """Main manager class - Facade Pattern"""
    
    def __init__(self, data_path: Path, output_dir: Path):
        self.config = VisualizationConfig(output_dir=output_dir)
        self.data_loader = DataLoader(data_path)
        self.table_generator = SummaryTableGenerator(self.config)
        
        # Create output directory
        output_dir.mkdir(exist_ok=True)
    
    def generate_all_visualizations(self) -> None:
        """Generate all visualizations for the paper"""
        print("🎨 Creating comprehensive visualizations for your paper...")
        
        # Load data
        data = self.data_loader.load_data()
        print(f"📊 Loaded {len(data)} feature sets")
        
        # Define visualizations to create
        visualizations = [
            ('performance', 'feature_performance_comparison.png'),
            ('efficiency', 'feature_efficiency_analysis.png'),
            ('stability', 'cv_stability_analysis.png'),
            ('bubble', 'efficiency_bubble_chart.png'),
            ('cv_folds', 'cv_fold_analysis.png')
        ]
        
        # Generate each visualization
        for viz_type, filename in visualizations:
            try:
                viz = VisualizationFactory.create_visualization(viz_type, self.config)
                fig = viz.create_plot(data)
                viz.save_plot(fig, filename)
                plt.close(fig)  # Close figure to free memory
            except Exception as e:
                print(f"❌ Error creating {viz_type}: {e}")
        
        # Generate summary table
        summary_df = self.table_generator.create_summary_table(data)
        
        # Print key findings
        self._print_key_findings(data)
        
        print(f"\n✅ All visualizations saved to: {self.config.output_dir.absolute()}")
    
    def _print_key_findings(self, data: List[FeatureSetResult]) -> None:
        """Print key findings for the paper"""
        print("\n🔍 KEY FINDINGS FOR YOUR PAPER:")
        print("="*50)
        
        best_result = max(data, key=lambda x: x.accuracy)
        worst_result = min(data, key=lambda x: x.accuracy)
        most_efficient = max(data, key=lambda x: x.accuracy / x.feature_count)
        
        print(f"🏆 Best Performance: {best_result.name} ({best_result.accuracy:.2f}%)")
        print(f"📉 Worst Performance: {worst_result.name} ({worst_result.accuracy:.2f}%)")
        print(f"⚡ Most Efficient: {most_efficient.name} ({most_efficient.accuracy/most_efficient.feature_count:.4f} accuracy/feature)")
        print(f"📊 Performance Range: {max(d.accuracy for d in data) - min(d.accuracy for d in data):.2f}%")
        print(f"🎯 Average Accuracy: {np.mean([d.accuracy for d in data]):.2f}%")

def main():
    """Main function to run visualizations"""
    data_path = Path("D:/Projects/game-issat/etnis-id/logs/feature_sets_comparison/run_20250925_133309")
    output_dir = Path("paper_visualizations")
    
    if not data_path.exists():
        print(f"❌ Data path not found: {data_path}")
        return
    
    try:
        # Create visualization manager
        manager = PaperVisualizationManager(data_path, output_dir)
        
        # Generate all visualizations
        manager.generate_all_visualizations()
        
    except Exception as e:
        print(f"❌ Error: {e}")
        raise

if __name__ == "__main__":
    main()
