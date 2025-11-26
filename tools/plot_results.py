import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import glob
import os
from pathlib import Path
import argparse
from sklearn.metrics import roc_auc_score

sns.set_theme(style="whitegrid")

n_classes = 12
tox21_class_names = [
    "NR.AhR", "NR.AR", "NR.AR.LBD", "NR.Aromatase", "NR.ER", "NR.ER.LBD",
    "NR.PPAR.gamma", "SR.ARE", "SR.ATAD5", "SR.HSE", "SR.MMP", "SR.p53"
]

def load_experiment_data(exp_dir):
    """Load test_predictions.csv from loop directories and compute AUCs."""
    stored_path = os.path.join(exp_dir, "stored.npz")
    num_samples = None
    if os.path.exists(stored_path):
        try:
            num_samples = np.load(stored_path)["num_samples"]
        except Exception:
            pass

    loop_dirs = sorted(
        [d for d in os.listdir(exp_dir) if d.startswith("loop-") and os.path.isdir(os.path.join(exp_dir, d))],
        key=lambda x: int(x.split("-")[1])
    )

    results = []
    for i, loop_dir in enumerate(loop_dirs):
        pred_path = os.path.join(exp_dir, loop_dir, "test_predictions.csv")
        if not os.path.exists(pred_path):
            continue

        try:
            df = pd.read_csv(pred_path)
        except Exception:
            continue

        num_labeled = None
        if num_samples is not None and i < len(num_samples):
            num_labeled = int(num_samples[i])

        # Compute per-class AUC
        class_aucs = []
        for class_idx in range(n_classes):
            y_true_col = f"true_target_{class_idx}"
            y_pred_col = f"pred_target_{class_idx}"
            if y_true_col in df.columns and y_pred_col in df.columns:
                y_true = df[y_true_col].values
                y_pred = df[y_pred_col].values
                auc = np.nan
                vals = np.unique(y_true)
                if vals.size >= 2:
                    try:
                        auc = roc_auc_score(y_true, y_pred)
                    except Exception:
                        auc = np.nan
                class_aucs.append(auc)
            else:
                class_aucs.append(np.nan)

        # Compute macro AUC (mean over valid class AUCs)
        valid_aucs = [a for a in class_aucs if not np.isnan(a)]
        macro_auc = np.mean(valid_aucs) if valid_aucs else np.nan

        results.append({
            'loop': i,
            'num_labeled': num_labeled,
            'macro_auc': macro_auc,
            'class_aucs': class_aucs
        })

    return results

def find_experiments(experiments_root="experiments/test"):
    """Find all experiment directories."""
    exp_dirs = []
    for d in glob.glob(os.path.join(experiments_root, "*")):
        if os.path.isdir(d):
            # Check if it has loop directories
            has_loops = any(os.path.isdir(os.path.join(d, ld)) for ld in os.listdir(d) if ld.startswith("loop-"))
            if has_loops:
                exp_dirs.append(d)
    return sorted(exp_dirs)

def extract_method_name(exp_dir):
    """Extract method name from experiment directory with timestamp."""
    dirname = os.path.basename(exp_dir)
    # Parse timestamp from dirname (format: YYYY-MM-DD_HH-MM-SS-microsec)
    parts = dirname.split('_')
    if len(parts) >= 2:
        date = parts[0]  # YYYY-MM-DD
        time = parts[1].split('-')[:2]  # HH-MM
        timestamp = f"{date} {time[0]}:{time[1]}"
    else:
        timestamp = dirname
    
    # Detect method from config or dirname
    config_path = os.path.join(exp_dir, '.hydra', 'config.yaml')
    method = "Unknown"
    if os.path.exists(config_path):
        try:
            from omegaconf import OmegaConf
            cfg = OmegaConf.load(config_path)
            query_name = cfg.get('query', {}).get('name', 'unknown')
            if 'rank' in query_name.lower():
                method = "BALD Rank"
            elif 'pareto' in query_name.lower():
                method = "BALD Pareto"
            elif 'random' in query_name.lower():
                method = "Random"
        except Exception:
            pass
    
    # Fallback to dirname parsing
    if method == "Unknown":
        dirname_lower = dirname.lower()
        if "rank" in dirname_lower or "bald" in dirname_lower:
            method = "BALD Rank"
        elif "pareto" in dirname_lower:
            method = "BALD Pareto"
        elif "random" in dirname_lower:
            method = "Random"
    
    return f"{method} ({timestamp})"

def plot_learning_curves(experiments_data, output_dir="plots"):
    """Plot macro AUC learning curves for all experiments."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for exp_dir, results in experiments_data.items():
        if not results:
            continue
        label = extract_method_name(exp_dir)
        loops = [r['loop'] for r in results]
        macro_aucs = [r['macro_auc'] for r in results]
        ax.plot(loops, macro_aucs, marker='o', label=label, linewidth=2, markersize=8)
    
    ax.set_xlabel('AL Iteration', fontsize=12)
    ax.set_ylabel('Macro AUC', fontsize=12)
    ax.set_title('Active Learning: Macro AUC vs Iteration', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.5, 1.0)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "macro_auc_curves.png"), dpi=300)
    print(f"Saved: {output_dir}/macro_auc_curves.png")
    plt.close()

def plot_per_class_auc_grid(experiments_data, output_dir="plots"):
    """Plot per-class AUC evolution in a 3x4 grid for each experiment."""
    os.makedirs(output_dir, exist_ok=True)
    
    for exp_dir, results in experiments_data.items():
        if not results:
            continue
        
        label = extract_method_name(exp_dir)
        
        fig, axes = plt.subplots(3, 4, figsize=(20, 12), sharex=True)
        axes = axes.flatten()
        
        for class_idx in range(n_classes):
            ax = axes[class_idx]
            ax.set_title(tox21_class_names[class_idx], fontsize=12)
            ax.grid(True, alpha=0.3)
            
            loops = [r['loop'] for r in results]
            class_aucs = [r['class_aucs'][class_idx] for r in results]
            
            ax.plot(loops, class_aucs, marker='o', linewidth=2, markersize=6)
            ax.set_ylim(0.5, 1.0)
            
            if class_idx >= 8:  # Bottom row
                ax.set_xlabel('AL Iteration', fontsize=10)
            if class_idx % 4 == 0:  # Left column
                ax.set_ylabel('AUC', fontsize=10)
        
        fig.suptitle(f'Per-Class AUC Evolution: {label}', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        safe_label = label.replace(' ', '_').replace('/', '_')
        plt.savefig(os.path.join(output_dir, f"per_class_auc_{safe_label}.png"), dpi=300)
        print(f"Saved: {output_dir}/per_class_auc_{safe_label}.png")
        plt.close()

def plot_auc_gain_per_iteration(experiments_data, output_dir="plots"):
    """Plot AUC gain (delta) per iteration for each method."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    has_data = False
    for exp_dir, results in experiments_data.items():
        if not results or len(results) < 2:
            continue
        
        label = extract_method_name(exp_dir)
        macro_aucs = [r['macro_auc'] for r in results]
        
        # Filter out NaN values
        valid_aucs = []
        valid_loops = []
        for i, auc in enumerate(macro_aucs):
            if not np.isnan(auc):
                valid_aucs.append(auc)
                valid_loops.append(results[i]['loop'])
        
        if len(valid_aucs) < 2:
            continue
        
        # Compute gains (delta between consecutive iterations)
        gains = np.diff(valid_aucs)
        iterations = valid_loops[1:]  # Skip first iteration (no previous to compare)
        
        ax.plot(iterations, gains, marker='o', label=label, linewidth=2, markersize=8)
        has_data = True
    
    if not has_data:
        print("⚠️ No valid data for AUC gain plot")
        plt.close()
        return
    
    ax.set_xlabel('AL Iteration', fontsize=12)
    ax.set_ylabel('AUC Gain (Δ)', fontsize=12)
    ax.set_title('AUC Gain per AL Iteration', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "auc_gain_per_iteration.png"), dpi=300)
    print(f"✓ Saved: {output_dir}/auc_gain_per_iteration.png")
    plt.close()


def plot_mi_distributions(mi_dumps_dir="C:/temp/mi_dumps", output_dir="plots"):
    """Plot MI distributions from saved .npz files."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if directory exists
    if not os.path.exists(mi_dumps_dir):
        print(f"⚠️ MI dumps directory not found: {mi_dumps_dir}")
        return
    
    mi_files = sorted(glob.glob(os.path.join(mi_dumps_dir, "mi_dump_*.npz")))
    if not mi_files:
        print(f"⚠️ No MI dumps found in {mi_dumps_dir}")
        return
    
    print(f"✓ Found {len(mi_files)} MI dump files")
    
    all_mi = []
    all_mc_std = []
    
    # Load up to 50 files
    for f in mi_files[:50]:
        try:
            d = np.load(f, allow_pickle=True)
            if 'MI' in d.files:
                mi_data = d['MI']
                if mi_data.size > 0:
                    all_mi.append(mi_data)
            if 'MC_std' in d.files:
                mc_std_data = d['MC_std']
                if mc_std_data.size > 0:
                    all_mc_std.append(mc_std_data)
        except Exception as e:
            print(f"⚠️ Error loading {os.path.basename(f)}: {e}")
            continue
    
    if not all_mi and not all_mc_std:
        print("⚠️ No valid MI/MC_std data found in dumps")
        return
    
    # Plot MI distributions
    if all_mi:
        try:
            mi_concat = np.concatenate(all_mi, axis=0)
            print(f"✓ Loaded MI data: shape={mi_concat.shape}")
            
            # Ensure we have the right number of classes
            n_tasks = min(mi_concat.shape[1], n_classes)
            
            # Per-class MI distribution (boxplot)
            fig, ax = plt.subplots(figsize=(14, 6))
            bp_data = [mi_concat[:, i] for i in range(n_tasks)]
            bp = ax.boxplot(bp_data, labels=tox21_class_names[:n_tasks], 
                           showfliers=True, patch_artist=True)
            
            # Color boxes
            for patch in bp['boxes']:
                patch.set_facecolor('steelblue')
                patch.set_alpha(0.7)
            
            ax.set_xlabel('Task/Class', fontsize=12)
            ax.set_ylabel('Mutual Information (MI)', fontsize=12)
            ax.set_title('Per-Class MI Distribution', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "mi_distribution_per_class.png"), dpi=300)
            print(f"✓ Saved: {output_dir}/mi_distribution_per_class.png")
            plt.close()
            
            # Mean MI histogram
            mean_mi = mi_concat.mean(axis=1)
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Plot histogram
            counts, bins, patches = ax.hist(mean_mi, bins=50, alpha=0.7, 
                                           edgecolor='black', color='steelblue')
            
            # Calculate statistics
            mean_val = mean_mi.mean()
            median_val = np.median(mean_mi)
            
            # Add vertical lines with labels
            line1 = ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, 
                              label=f'Mean: {mean_val:.6f}')
            line2 = ax.axvline(median_val, color='orange', linestyle='--', linewidth=2,
                              label=f'Median: {median_val:.6f}')
            
            ax.set_xlabel('Mean MI (across tasks)', fontsize=12)
            ax.set_ylabel('Frequency', fontsize=12)
            ax.set_title('Distribution of Mean MI per Sample', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add legend
            ax.legend(loc='upper right', fontsize=10)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "mi_distribution_mean_per_sample.png"), dpi=300)
            print(f"✓ Saved: {output_dir}/mi_distribution_mean_per_sample.png")
            plt.close()
            
        except Exception as e:
            print(f"⚠️ Error plotting MI distributions: {e}")
            import traceback
            traceback.print_exc()
    
    # Plot MC Std distributions
    if all_mc_std:
        try:
            mc_std_concat = np.concatenate(all_mc_std, axis=0)
            print(f"✓ Loaded MC_std data: shape={mc_std_concat.shape}")
            
            n_tasks = min(mc_std_concat.shape[1], n_classes)
            
            fig, ax = plt.subplots(figsize=(14, 6))
            bp_data = [mc_std_concat[:, i] for i in range(n_tasks)]
            bp = ax.boxplot(bp_data, labels=tox21_class_names[:n_tasks],
                           showfliers=True, patch_artist=True)
            
            # Color boxes
            for patch in bp['boxes']:
                patch.set_facecolor('coral')
                patch.set_alpha(0.7)
            
            ax.set_xlabel('Task/Class', fontsize=12)
            ax.set_ylabel('MC Std (dropout variability)', fontsize=12)
            ax.set_title('Per-Class MC Std Distribution', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "mc_std_distribution_per_class.png"), dpi=300)
            print(f"✓ Saved: {output_dir}/mc_std_distribution_per_class.png")
            plt.close()
            
        except Exception as e:
            print(f"⚠️ Error plotting MC_std distributions: {e}")
            import traceback
            traceback.print_exc()

def print_summary_table(experiments_data):
    """Print summary table."""
    print("\n" + "="*80)
    print("EXPERIMENT SUMMARY")
    print("="*80)
    print(f"{'Method':<30} {'Iterations':<12} {'Initial AUC':<15} {'Final AUC':<15} {'Gain':<15}")
    print("-"*80)
    
    for exp_dir, results in experiments_data.items():
        if not results:
            continue
        label = extract_method_name(exp_dir)
        n_iters = len(results)
        initial_auc = results[0]['macro_auc']
        final_auc = results[-1]['macro_auc']
        gain = final_auc - initial_auc
        print(f"{label:<30} {n_iters:<12} {initial_auc:<15.4f} {final_auc:<15.4f} {gain:<15.4f}")
    
    print("="*80 + "\n")

def main():
    parser = argparse.ArgumentParser(description="Plot AL experiment results")
    parser.add_argument("--experiments-root", type=str, default="experiments/test")
    parser.add_argument("--mi-dumps-dir", type=str, default="C:/temp/mi_dumps")
    parser.add_argument("--output-dir", type=str, default="plots")
    args = parser.parse_args()
    
    print(f"Searching for experiments in: {args.experiments_root}")
    experiments = find_experiments(args.experiments_root)
    
    if not experiments:
        print("No experiments found!")
        return
    
    print(f"Found {len(experiments)} experiments:")
    for exp in experiments:
        print(f"  - {exp}")
    
    # Load all experiment data
    experiments_data = {}
    for exp_dir in experiments:
        results = load_experiment_data(exp_dir)
        if results:
            experiments_data[exp_dir] = results
            print(f"Loaded {len(results)} iterations from {os.path.basename(exp_dir)}")
    
    if not experiments_data:
        print("No valid experiment data found!")
        return
    
    print("\nGenerating plots...")
    plot_learning_curves(experiments_data, args.output_dir)
    plot_per_class_auc_grid(experiments_data, args.output_dir)
    plot_auc_gain_per_iteration(experiments_data, args.output_dir)
    plot_mi_distributions(args.mi_dumps_dir, args.output_dir)
    
    print_summary_table(experiments_data)
    
    print(f"\nAll plots saved to: {args.output_dir}/")

if __name__ == "__main__":
    main()