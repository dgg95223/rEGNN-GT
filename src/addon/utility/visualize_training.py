import json
from pyexpat import model
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
import numpy as np
import re

def load_all_seeds_data(log_dir, seeds=range(8)):
    """Load metrics from all seed directories"""
    all_metrics = {}
    for seed in seeds:
        seed_dir = Path(log_dir) / str(seed)
        if seed_dir.exists():
            metrics = load_log_data(seed_dir)
            if metrics:
                all_metrics[seed] = metrics
    return all_metrics

def determine_metrics_to_plot(log_dir):
    """Determine which metrics to plot based on directory name and dataset type"""
    log_dir_str = str(log_dir).lower()
    
    # Determine dataset type
    is_qm9_extend = 'qm9_ex' in log_dir_str or 'ocelot' in log_dir_str
    is_qm9 = 'qm9' in log_dir_str and not is_qm9_extend
    
    # Define available metrics for each dataset
    if is_qm9_extend:
        available_metrics = ['mae_E_HOMO', 'mae_E_LUMO', 'mae_E_GS_tot', 
                           'mae_E_S1_tot', 'mae_E_T1_tot', 'mae_E_S1', 'mae_E_T1']
    else:  # Default to QM9
        available_metrics = ['mae_E_HOMO', 'mae_E_LUMO', 'mae_E_L-H']
    
    # Define keyword to metric mapping
    keyword_to_metric = {
        'homo': 'mae_E_HOMO',
        'lumo': 'mae_E_LUMO', 
        'gap': 'mae_E_L-H',
        'gs': 'mae_E_GS_tot',
        's1': 'mae_E_S1_tot',
        't1': 'mae_E_T1_tot',
        'es1': 'mae_E_S1',
        'et1': 'mae_E_T1'
    }
    
    # Check for specific tags in the directory path
    found_metrics = []
    for keyword, metric in keyword_to_metric.items():
        # Only consider metrics that are available for the current dataset
        if metric in available_metrics and re.search(keyword, log_dir_str, re.IGNORECASE):
            found_metrics.append(metric)
    
    # Remove duplicates while preserving order
    found_metrics = list(dict.fromkeys(found_metrics))
    
    # If specific metrics were found, return them; otherwise return all available metrics
    if found_metrics:
        return found_metrics
    else:
        return available_metrics

def plot_multiseed_metrics(all_metrics, save_name, metrics_to_plot):
    """Plot metrics grid with max 5 seeds per row, all metrics vertically per seed"""
    sns.set_style("whitegrid")
    plt.rcParams.update({'font.size': 12})
    
    # Get metrics and seeds
    seeds = sorted(all_metrics.keys())
    n_metrics = len(metrics_to_plot)
    n_seeds = len(seeds)
    
    # Calculate grid layout - max 5 seeds per row
    max_seeds_per_row = 7
    n_seed_rows = (n_seeds + max_seeds_per_row - 1) // max_seeds_per_row
    n_cols = min(n_seeds, max_seeds_per_row)
    n_rows = n_seed_rows * n_metrics  # Each seed row will have metric rows
    
    # Create figure with subplots
    fig, axes = plt.subplots(n_rows, n_cols, 
                           figsize=(3.5*n_cols, 2.5*n_rows), 
                           dpi=300,
                           squeeze=False)
    
    # Find global y-limits for consistent scaling
    y_lims = {}
    for metric in metrics_to_plot:
        all_values = []
        for seed_metrics in all_metrics.values():
            for split_df in [pd.DataFrame(data) for data in seed_metrics.values()]:
                if metric in split_df.columns:
                    all_values.extend(split_df[metric].values)
        if all_values:  # Only set limit if there are values
            y_lims[metric] = (0, np.percentile(all_values, 95)*1.1)  # Auto-scale with 5% margin
        else:
            y_lims[metric] = (0, 1)  # Default if no values
    
    # Plot each seed and metric combination
    for seed_idx, seed in enumerate(seeds):
        seed_metrics = all_metrics[seed]
        seed_col = seed_idx % max_seeds_per_row
        seed_row_offset = (seed_idx // max_seeds_per_row) * n_metrics
        
        # Combine all splits for this seed
        combined_df = pd.concat([
            pd.DataFrame(data).assign(split=split) 
            for split, data in seed_metrics.items()
        ])
        
        for metric_idx, metric in enumerate(metrics_to_plot):
            row = seed_row_offset + metric_idx
            col = seed_col
            ax = axes[row, col]
            
            # Plot each split
            for split in seed_metrics.keys():
                split_df = combined_df[combined_df['split'] == split]
                if metric in split_df.columns:
                    ax.plot(split_df['epoch'], split_df[metric], 
                            label=f'{split.capitalize()}')
            
            # Set titles and labels
            if metric_idx == 0:
                ax.set_title(f'Seed {seed}', fontsize=12)
            if seed_col == 0:
                # Format metric name for display
                display_name = metric.replace('mae_E_', '').replace('_', ' ')
                ax.set_ylabel(display_name.upper(), fontsize=12)
            if row == n_rows - 1 or (row + 1) % n_metrics == 0:
                ax.set_xlabel('Epoch', fontsize=12)
            
            ax.set_xlim(-0.5, 900)
            # ax.set_ylim(y_lims[metric])
            ax.set_ylim(0, 0.1)
            ax.grid(True)
            
            # Only show legend on first subplot
            if seed_idx == max_seeds_per_row-1 and metric_idx == 0:
                ax.legend(fontsize=10, framealpha=1)
    
    # Hide empty subplots if any
    for row in range(n_rows):
        for col in range(n_cols):
            # Calculate which seed this position would belong to
            seed_row = row // n_metrics
            seed_col_pos = col
            seed_idx = seed_row * max_seeds_per_row + seed_col_pos
            
            # If this position exceeds our seeds or is not the right column for a seed
            if seed_idx >= n_seeds or col != (seed_idx % max_seeds_per_row):
                axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'graph/{save_name}', bbox_inches='tight')
    plt.close()

def load_log_data(log_dir):
    """Load metrics from train/val/test stats.json files"""
    metrics = {}
    for split in ['val', 'test', 'train']:
        log_file = Path(log_dir) / split / 'stats.json'
        if log_file.exists():
            with open(log_file) as f:
                metrics[split] = [json.loads(line) for line in f]
    return metrics

def main(log_dir='./'):
    exp_id     = str(Path(log_dir).parent).split('/')[1]
    model_type = [i for i in exp_id.split('_') if i][0]
    exp_id     = '_'.join([i for i in exp_id.split('_') if i][3:])
    if 'GPS' in log_dir:
        model_type  = 'GPS_' + model_type
    img_type   = 'png'

    save_name = f'training_curves_{model_type}_{exp_id}.{img_type}'
    
    # Determine which metrics to plot based on directory name
    metrics_to_plot = determine_metrics_to_plot(log_dir)
    print(f"Plotting metrics: {metrics_to_plot}")
    
    # Load data for all seeds (0-7)
    all_metrics = load_all_seeds_data(log_dir, seeds=range(66,68))
    
    if not all_metrics:
        print("No valid seed directories found")
        return
    
    print(f"Loaded metrics for {len(all_metrics)} seeds")
    plot_multiseed_metrics(all_metrics, save_name, metrics_to_plot)
    print(f"Saved training curves to graph/{save_name}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--log-dir', default='./', 
                       help='Parent directory containing seed folders (0-7)')
    args = parser.parse_args()
    
    main(args.log_dir)