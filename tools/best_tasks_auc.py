"""
Analyze per-class AUC across AL iterations to identify high-performing tasks.
"""
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

tox21_class_names = [
    "NR.AhR", "NR.AR", "NR.AR.LBD", "NR.Aromatase", "NR.ER", "NR.ER.LBD",
    "NR.PPAR.gamma", "SR.ARE", "SR.ATAD5", "SR.HSE", "SR.MMP", "SR.p53"
]

def load_all_experiments(experiments_root="C:\\FILES\\jku\\Semester 6\\Practical work\\realistic-al-open-source\\experiments\\test"):
    """Load test_metrics_long.csv from all experiment directories."""
    all_data = []
    
    for exp_dir in glob.glob(os.path.join(experiments_root, "*")):
        if not os.path.isdir(exp_dir):
            continue
        
        # Check for test_metrics_long.csv
        metrics_path = os.path.join(exp_dir, "test_metrics_long.csv")
        if not os.path.exists(metrics_path):
            continue
        
        try:
            df = pd.read_csv(metrics_path)
            
            # Extract method from config
            config_path = os.path.join(exp_dir, '.hydra', 'config.yaml')
            method = "Unknown"
            if os.path.exists(config_path):
                from omegaconf import OmegaConf
                cfg = OmegaConf.load(config_path)
                query_name = cfg.get('query', {}).get('name', 'unknown')
                if 'rank' in query_name.lower():
                    method = "BALD_Rank"
                elif 'pareto' in query_name.lower():
                    method = "BALD_Pareto"
                elif 'random' in query_name.lower():
                    method = "Random"
            
            df['method'] = method
            df['experiment'] = os.path.basename(exp_dir)
            all_data.append(df)
        
        except Exception as e:
            print(f"⚠️ Error loading {exp_dir}: {e}")
            continue
    
    if not all_data:
        print("No experiment data found!")
        return None
    
    return pd.concat(all_data, ignore_index=True)


def analyze_final_auc_by_class(df):
    """Compute final AUC (last iteration) for each class across all methods."""
    # Group by experiment and class, take last iteration
    final_aucs = df.groupby(['experiment', 'class', 'method']).agg({
        'auc': 'last',  # Take last iteration
        'iteration': 'max'
    }).reset_index()
    
    # Compute statistics per class across all experiments
    stats = final_aucs.groupby('class')['auc'].agg(['mean', 'std', 'min', 'max', 'count']).reset_index()
    stats['class_name'] = stats['class'].map(lambda x: tox21_class_names[x])
    
    # Sort by mean AUC descending
    stats = stats.sort_values('mean', ascending=False)
    
    return stats, final_aucs


def plot_final_auc_distribution(stats, output_dir="analysis"):
    """Plot bar chart of mean final AUC per class with error bars."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(stats))
    means = stats['mean'].values
    stds = stats['std'].values
    
    bars = ax.bar(x, means, yerr=stds, capsize=5, alpha=0.7, 
                   color='steelblue', edgecolor='black')
    
    # Color bars based on performance threshold
    for i, (bar, mean_val) in enumerate(zip(bars, means)):
        if mean_val >= 0.8:
            bar.set_color('green')
        elif mean_val >= 0.7:
            bar.set_color('orange')
        else:
            bar.set_color('red')
    
    ax.set_xticks(x)
    ax.set_xticklabels(stats['class_name'], rotation=45, ha='right')
    ax.set_ylabel('Final AUC (Mean ± Std)', fontsize=12)
    ax.set_title('Final AUC by Tox21 Task (Across All Methods)', fontsize=14, fontweight='bold')
    ax.axhline(0.8, color='green', linestyle='--', linewidth=1, alpha=0.5, label='Target: 0.8')
    ax.axhline(0.7, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='Target: 0.7')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "final_auc_by_class.png"), dpi=300)
    print(f"✓ Saved: {output_dir}/final_auc_by_class.png")
    plt.close()


def plot_auc_evolution_by_class(df, output_dir="analysis"):
    """Plot AUC evolution curves for each class."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(3, 4, figsize=(20, 12), sharex=True)
    axes = axes.flatten()
    
    for class_idx in range(12):
        ax = axes[class_idx]
        class_data = df[df['class'] == class_idx]
        
        # Plot mean AUC evolution across all experiments
        mean_auc = class_data.groupby('iteration')['auc'].mean()
        std_auc = class_data.groupby('iteration')['auc'].std()
        
        iterations = mean_auc.index
        ax.plot(iterations, mean_auc.values, marker='o', linewidth=2)
        ax.fill_between(iterations, 
                        mean_auc.values - std_auc.values, 
                        mean_auc.values + std_auc.values, 
                        alpha=0.3)
        
        ax.set_title(tox21_class_names[class_idx], fontsize=12)
        ax.axhline(0.8, color='green', linestyle='--', linewidth=1, alpha=0.3)
        ax.axhline(0.7, color='orange', linestyle='--', linewidth=1, alpha=0.3)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.5, 1.0)
        
        if class_idx >= 8:
            ax.set_xlabel('AL Iteration', fontsize=10)
        if class_idx % 4 == 0:
            ax.set_ylabel('AUC', fontsize=10)
    
    fig.suptitle('AUC Evolution by Task (Mean ± Std)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "auc_evolution_by_class.png"), dpi=300)
    print(f"✓ Saved: {output_dir}/auc_evolution_by_class.png")
    plt.close()


def main():
    print("Loading experiment data...")
    df = load_all_experiments("experiments/test")
    
    if df is None:
        return
    
    print(f"✓ Loaded {df['experiment'].nunique()} experiments with {len(df)} data points")
    
    print("\nAnalyzing final AUC by class...")
    stats, final_aucs = analyze_final_auc_by_class(df)
    
    print("\n" + "="*80)
    print("FINAL AUC BY CLASS (sorted by mean)")
    print("="*80)
    print(stats.to_string(index=False))
    print("="*80)
    
    # Save stats
    os.makedirs("analysis", exist_ok=True)
    stats.to_csv("analysis/final_auc_by_class.csv", index=False)
    print("\n✓ Saved: analysis/final_auc_by_class.csv")
    
    # Identify high-performing tasks
    high_perf = stats[stats['mean'] >= 0.7]['class'].tolist()
    print(f"\n✅ High-performing tasks (AUC ≥ 0.7): {len(high_perf)}")
    print(f"   Classes: {high_perf}")
    print(f"   Names: {[tox21_class_names[i] for i in high_perf]}")
    
    # Generate plots
    print("\nGenerating plots...")
    plot_final_auc_distribution(stats, "analysis")
    plot_auc_evolution_by_class(df, "analysis")
    
    print("\n✓ Analysis complete!")


if __name__ == "__main__":
    main()