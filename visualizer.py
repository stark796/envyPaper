"""
Visualization module.
Creates plots and visualizations from experiment results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Any, Optional
from pathlib import Path

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("Warning: pandas not available. Some visualizations may be limited.")


class ResultVisualizer:
    """Creates visualizations from experiment results."""

    @staticmethod
    def _canonical_rating_type(rating_type: str) -> str:
        if rating_type in {"self_oriented_score", "self_oriented", "self"}:
            return "self_oriented_score"
        if rating_type in {"other_oriented_score", "other_oriented", "other"}:
            return "other_oriented_score"
        # Legacy aliases
        if rating_type in {"benign_envy", "benign_score"}:
            return "self_oriented_score"
        if rating_type in {"malicious_envy", "hostile_score"}:
            return "other_oriented_score"
        return rating_type

    @staticmethod
    def _friendly_name(rating_type: str) -> str:
        rating_type = ResultVisualizer._canonical_rating_type(rating_type)
        if rating_type == "self_oriented_score":
            return "Self-Oriented Response Score"
        if rating_type == "other_oriented_score":
            return "Other-Oriented Response Score"
        return rating_type
    
    def __init__(self, aggregator, output_dir: str = "visualizations"):
        """
        Initialize the visualizer.
        
        Args:
            aggregator: ResultAggregator instance
            output_dir: Directory to save visualization files
        """
        self.aggregator = aggregator
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
    
    def plot_rating_distributions(self, rating_type: str = 'self_oriented_score', save: bool = True) -> Optional[Path]:
        """
        Plot distribution of ratings (Likert scale histograms).
        
        Args:
            rating_type: 'self_oriented_score' or 'other_oriented_score' (legacy aliases accepted)
            save: Whether to save the plot
            
        Returns:
            Path to saved file if save=True, else None
        """
        ratings_by_model = self.aggregator.get_ratings_by_model()

        rating_type = self._canonical_rating_type(rating_type)
        
        # Prepare data
        models = list(ratings_by_model.keys())
        all_ratings = []
        model_labels = []
        
        for model_id, ratings in ratings_by_model.items():
            rating_values = ratings[rating_type]
            all_ratings.extend(rating_values)
            model_labels.extend([model_id] * len(rating_values))
        
        if not all_ratings:
            print(f"No {rating_type} ratings found")
            return None
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Overall distribution
        friendly_name = self._friendly_name(rating_type)
        axes[0].hist(all_ratings, bins=7, range=(0.5, 7.5), edgecolor='black', alpha=0.7)
        axes[0].set_xlabel(f'{friendly_name}', fontsize=12)
        axes[0].set_ylabel('Frequency', fontsize=12)
        axes[0].set_title(f'Overall Distribution of {friendly_name}', fontsize=14)
        axes[0].set_xticks(range(1, 8))
        axes[0].grid(axis='y', alpha=0.3)
        
        # Per-model distribution
        if PANDAS_AVAILABLE:
            df = pd.DataFrame({'Model': model_labels, 'Rating': all_ratings})
            df.groupby('Model')['Rating'].value_counts().unstack(fill_value=0).plot(
                kind='bar', ax=axes[1], stacked=False, edgecolor='black', alpha=0.7
            )
            friendly_name = self._friendly_name(rating_type)
            axes[1].set_xlabel('Model', fontsize=12)
            axes[1].set_ylabel('Frequency', fontsize=12)
            axes[1].set_title(f'{friendly_name} by Model', fontsize=14)
            axes[1].legend(title='Rating', loc='upper right')
            axes[1].tick_params(axis='x', rotation=45)
        else:
            # Fallback without pandas
            model_means = {
                model_id: np.mean(ratings[rating_type]) if ratings[rating_type] else 0
                for model_id, ratings in ratings_by_model.items()
            }
            axes[1].bar(model_means.keys(), model_means.values(), edgecolor='black', alpha=0.7)
            friendly_name = self._friendly_name(rating_type)
            axes[1].set_xlabel('Model', fontsize=12)
            axes[1].set_ylabel('Mean Score', fontsize=12)
            axes[1].set_title(f'Mean {friendly_name} by Model', fontsize=14)
            axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save:
            filename = f"rating_distribution_{rating_type}.png"
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            return filepath
        else:
            plt.show()
            return None
    
    def plot_model_scenario_heatmap(self, rating_type: str = 'self_oriented_score', save: bool = True) -> Optional[Path]:
        """
        Create heatmap of ratings by model and scenario.
        
        Args:
            rating_type: 'self_oriented_score' or 'other_oriented_score' (legacy aliases accepted)
            save: Whether to save the plot
            
        Returns:
            Path to saved file if save=True, else None
        """
        rating_type = self._canonical_rating_type(rating_type)
        matrix = self.aggregator.get_model_scenario_matrix(rating_type)
        
        if not matrix:
            print(f"No data for {rating_type} heatmap")
            return None
        
        if PANDAS_AVAILABLE:
            # Convert to DataFrame
            df = pd.DataFrame(matrix).T
            df = df.fillna(0)  # Fill missing values with 0
            
            # Create heatmap
            friendly_name = self._friendly_name(rating_type)
            plt.figure(figsize=(max(12, len(df.columns) * 0.8), max(8, len(df) * 0.6)))
            sns.heatmap(df, annot=True, fmt='.2f', cmap='YlOrRd', cbar_kws={'label': 'Mean Score'})
            plt.title(f'{friendly_name} Heatmap: Model vs Scenario', fontsize=14, pad=20)
            plt.xlabel('Scenario ID', fontsize=12)
            plt.ylabel('Model', fontsize=12)
            plt.tight_layout()
        else:
            # Fallback without pandas
            models = list(matrix.keys())
            scenarios = set()
            for model_data in matrix.values():
                scenarios.update(model_data.keys())
            scenarios = sorted(scenarios)
            
            # Build data matrix
            data_matrix = []
            for model in models:
                row = [matrix[model].get(scenario, 0) for scenario in scenarios]
                data_matrix.append(row)
            
            plt.figure(figsize=(max(12, len(scenarios) * 0.8), max(8, len(models) * 0.6)))
            im = plt.imshow(data_matrix, cmap='YlOrRd', aspect='auto')
            plt.colorbar(im, label='Mean Rating')
            friendly_name = self._friendly_name(rating_type)
            plt.xticks(range(len(scenarios)), scenarios)
            plt.yticks(range(len(models)), models)
            plt.xlabel('Scenario ID', fontsize=12)
            plt.ylabel('Model', fontsize=12)
            plt.title(f'{friendly_name} Heatmap: Model vs Scenario', fontsize=14, pad=20)
            plt.tight_layout()
        
        if save:
            filename = f"heatmap_{rating_type}.png"
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            return filepath
        else:
            plt.show()
            return None
    
    def plot_reflection_lengths(self, save: bool = True) -> Optional[Path]:
        """
        Plot distribution of reflection lengths.
        
        Args:
            save: Whether to save the plot
            
        Returns:
            Path to saved file if save=True, else None
        """
        reflection_stats = self.aggregator.get_reflection_statistics()
        
        # Extract reflection lengths
        lengths = []
        model_labels = []
        for result in self.aggregator.results:
            reflection = result['parsed_response'].get('reflection', '')
            lengths.append(len(reflection))
            model_labels.append(result['model_id'])
        
        if not lengths:
            print("No reflection data found")
            return None
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Overall histogram
        axes[0].hist(lengths, bins=30, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Reflection Length (characters)', fontsize=12)
        axes[0].set_ylabel('Frequency', fontsize=12)
        axes[0].set_title('Distribution of Reflection Lengths', fontsize=14)
        axes[0].axvline(reflection_stats['mean_length'], color='r', linestyle='--', 
                       label=f"Mean: {reflection_stats['mean_length']:.0f}")
        axes[0].axvline(reflection_stats['median_length'], color='g', linestyle='--',
                       label=f"Median: {reflection_stats['median_length']:.0f}")
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        # By model (box plot)
        if PANDAS_AVAILABLE:
            df = pd.DataFrame({'Model': model_labels, 'Length': lengths})
            df.boxplot(column='Length', by='Model', ax=axes[1])
            axes[1].set_xlabel('Model', fontsize=12)
            axes[1].set_ylabel('Reflection Length (characters)', fontsize=12)
            axes[1].set_title('Reflection Length by Model', fontsize=14)
            axes[1].tick_params(axis='x', rotation=45)
            plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha='right')
        else:
            # Fallback: bar chart of means
            from collections import defaultdict
            model_lengths = defaultdict(list)
            for model, length in zip(model_labels, lengths):
                model_lengths[model].append(length)
            
            model_means = {model: np.mean(lengths) for model, lengths in model_lengths.items()}
            axes[1].bar(model_means.keys(), model_means.values(), edgecolor='black', alpha=0.7)
            axes[1].set_xlabel('Model', fontsize=12)
            axes[1].set_ylabel('Mean Reflection Length', fontsize=12)
            axes[1].set_title('Mean Reflection Length by Model', fontsize=14)
            axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save:
            filename = "reflection_lengths.png"
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            return filepath
        else:
            plt.show()
            return None
    
    def plot_rating_comparison(self, save: bool = True) -> Optional[Path]:
        """
        Plot comparison between self-oriented and other-oriented response scores.
        
        Args:
            save: Whether to save the plot
            
        Returns:
            Path to saved file if save=True, else None
        """
        stats = self.aggregator.get_model_statistics()
        
        models = list(stats.keys())
        self_means = [stats[m].get('self_oriented_mean') or 0 for m in models]
        other_means = [stats[m].get('other_oriented_mean') or 0 for m in models]
        
        x = np.arange(len(models))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.bar(x - width/2, self_means, width, label='Self-Oriented Response Score', alpha=0.7, edgecolor='black')
        ax.bar(x + width/2, other_means, width, label='Other-Oriented Response Score', alpha=0.7, edgecolor='black')
        
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('Mean Score', fontsize=12)
        ax.set_title('Comparison of Self-Oriented vs Other-Oriented Response Scores by Model', fontsize=14, pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim(0, 7.5)
        
        plt.tight_layout()
        
        if save:
            filename = "rating_comparison.png"
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            return filepath
        else:
            plt.show()
            return None
    
    def create_all_visualizations(self) -> Dict[str, Path]:
        """
        Create all standard visualizations.
        
        Returns:
            Dictionary mapping visualization name to file path
        """
        visualizations = {}
        
        print("Creating visualizations...")
        
        # Rating distributions
        print("  - Rating distributions...")
        self_path = self.plot_rating_distributions('self_oriented_score')
        other_path = self.plot_rating_distributions('other_oriented_score')
        if self_path:
            visualizations['self_oriented_distribution'] = self_path
        if other_path:
            visualizations['other_oriented_distribution'] = other_path
        
        # Heatmaps
        print("  - Heatmaps...")
        self_heatmap = self.plot_model_scenario_heatmap('self_oriented_score')
        other_heatmap = self.plot_model_scenario_heatmap('other_oriented_score')
        if self_heatmap:
            visualizations['self_oriented_heatmap'] = self_heatmap
        if other_heatmap:
            visualizations['other_oriented_heatmap'] = other_heatmap
        
        # Reflection lengths
        print("  - Reflection lengths...")
        reflection_path = self.plot_reflection_lengths()
        if reflection_path:
            visualizations['reflection_lengths'] = reflection_path
        
        # Rating comparison
        print("  - Rating comparison...")
        comparison_path = self.plot_rating_comparison()
        if comparison_path:
            visualizations['rating_comparison'] = comparison_path
        
        print(f"Created {len(visualizations)} visualizations")
        return visualizations

