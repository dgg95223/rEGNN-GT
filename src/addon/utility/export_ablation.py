import json
import pandas as pd
from pathlib import Path
import numpy as np
import argparse
import re
import os

# --- Configuration for Default Paths ---
ROOT_DIR = "results/EGNN_ckpt_best_dim_128_layer_7"
DIR_PREFIX = "qm9_ex-GPS-EGNN-ckpt_best_dim_128_layer_7"
# DIR_PREFIX = "infer_qm9_ex-GPS-EGNN-fc"

# List the specific variations (suffixes) here
VARIANTS = [
    "_fc_homo-lumo-gs-s1-t1_tot", # MO and total energy
    "_fc_homo-lumo-gs-s1_tot",    # MO and total energy
    '_fc_homo-lumo-s1_tot',
    "_fc_homo-lumo",
    "_fc_gs-s1-t1_tot",           # Total energy
    "_fc_gs-s1-es1",              # GS, S1 total energy and gap
    "_fc_gs-t1-et1",              # GS, T1 total energy and gap
    "_fc_gs-s1_tot",              # GS, S1 total energy 
    "_fc_gs-t1_tot",              # GS, T1 total energy
    "_fc_s1-es1",                 # S1 total and excitation energy
    "_fc_es1-et1",                # S1, T1 excitation energy   
    "_fc_s1_tot",                 # S1 total energy
    "_fc_t1_tot",                 # T1 total energy
    "_fc_es1",
    "_fc_et1",
    "_fc",                        # FC graph, All
    "_radius_2",
    "_radius_4",
    "_radius_6",
    "_radius_8",
    "_radius_10",
    "_radius_12",
    "_ea",                        # use edge_attr, All
    ""                            # Topological graph
]

# Generate full paths dynamically
DEFAULT_PATHS = [str(Path(ROOT_DIR) / (DIR_PREFIX + v)) for v in VARIANTS]

# Full list of QM9_extend metrics to ensure columns exist in CSV
QM9_EX_METRICS = [
    'mae_E_HOMO', 
    'mae_E_LUMO', 
    'mae_E_L-H', 
    'mae_E_GS_tot', 
    'mae_E_S1_tot', 
    'mae_E_T1_tot', 
    'mae_E_S1', 
    'mae_E_T1'
]

def get_best_epoch(seed_dir):
    """Get the best epoch number from the ckpt filenames in the seed directory."""
    ckpt_dir = seed_dir / "ckpt"
    if not ckpt_dir.exists():
        return None
    
    ckpt_files = list(ckpt_dir.glob("*.ckpt"))
    if not ckpt_files:
        return None
    
    # Attempt to extract epoch from filename (e.g., epoch=123.ckpt)
    ckpt_file = ckpt_files[0]
    file_name = ckpt_file.stem
    
    epoch_match = re.search(r'epoch[=_]?(\d+)', file_name)
    if epoch_match:
        return int(epoch_match.group(1))
    else:
        # Fallback: find any number in the filename
        num_match = re.search(r'(\d+)', file_name)
        if num_match:
            return int(num_match.group(1))
    return None

def load_log_data(seed_dir, use_best_epoch=False):
    """Load metrics from stats.json files."""
    metrics = {}
    epoch_to_load = None
    
    if use_best_epoch:
        epoch_to_load = get_best_epoch(seed_dir)
    
    for split in ['train', 'val', 'test']:
        log_file = seed_dir / split / 'stats.json'
        if log_file.exists():
            try:
                with open(log_file) as f:
                    lines = [json.loads(line) for line in f]
                    if not lines:
                        continue
                        
                    if epoch_to_load is not None:
                        # Find the specific epoch
                        found = False
                        for line_data in lines:
                            if line_data.get('epoch') == epoch_to_load:
                                metrics[split] = line_data
                                found = True
                                break
                        if not found:
                            metrics[split] = lines[-1]
                    else:
                        # Default to the last epoch
                        metrics[split] = lines[-1]
            except (json.JSONDecodeError, IndexError) as e:
                print(f"Error loading {log_file}: {str(e)}")
    return metrics

def get_experiment_label(path_str):
    """Extract readable label from path (substring after '_fc_')."""
    if '_fc_' in path_str:
        return path_str.split('_fc_')[-1]
    return Path(path_str).name

def collect_data(paths, use_best_epoch=False):
    """Iterate through paths and collect raw data."""
    all_rows = []
    
    # List to track experiment order for sorting later
    exp_order = []

    for path_str in paths:
        path = Path(path_str)
        if not path.exists():
            print(f"Warning: Path not found: {path}")
            continue

        exp_label = get_experiment_label(path_str)
        if exp_label not in exp_order:
            exp_order.append(exp_label)
            
        seed_dirs = [d for d in path.iterdir() if d.is_dir() and d.name.isdigit()]
        
        if not seed_dirs:
            print(f"No seed directories found in {path}")
            continue

        print(f"Processing {exp_label}: found {len(seed_dirs)} seeds")

        for seed_dir in seed_dirs:
            seed = int(seed_dir.name)
            seed_metrics = load_log_data(seed_dir, use_best_epoch)
            
            for split, metrics_dict in seed_metrics.items():
                row = {
                    'Experiment': exp_label,
                    'Seed': seed,
                    'Split': split.capitalize()
                }
                
                # Force fill all QM9 metrics, use NaN if missing
                for key in QM9_EX_METRICS:
                    row[key] = metrics_dict.get(key, np.nan)
                
                all_rows.append(row)

    return pd.DataFrame(all_rows), exp_order

def main():
    parser = argparse.ArgumentParser(description='Export averaged ablation metrics to CSV')
    parser.add_argument('--paths', nargs='+', default=DEFAULT_PATHS,
                       help='List of directory paths to process (overrides default list)')
    parser.add_argument('--output', default='ablation_results.csv',
                       help='Output CSV filename')
    parser.add_argument('--best', action='store_true',
                       help='Use best epoch metrics (from ckpt name) instead of last epoch')
    
    args = parser.parse_args()
    
    print("Loading data...")
    df, exp_order = collect_data(args.paths, args.best)
    
    if df.empty:
        print("No valid data found.")
        return

    # Define Split order
    split_order = ['Train', 'Val', 'Test']
    # split_order = ['Test']
    
    # Convert Experiment and Split to Categorical to enforce custom sorting
    df['Experiment'] = pd.Categorical(df['Experiment'], categories=exp_order, ordered=True)
    df['Split'] = pd.Categorical(df['Split'], categories=split_order, ordered=True)

    print("Calculating averages across seeds...")
    # Group by Experiment and Split, calculate mean (ignores NaNs)
    # observed=True ensures we only look at existing categories
    avg_df = df.groupby(['Experiment', 'Split'], observed=True)[QM9_EX_METRICS].mean()
    
    # Reset index to make it a flat table
    output_df = avg_df.reset_index()
    
    # Sort according to the defined order
    output_df = output_df.sort_values(['Experiment', 'Split'])

    # Save to file
    output_path = args.output
    # na_rep='' ensures NaN values appear as blank cells in the CSV
    output_df.to_csv(output_path, index=False, float_format='%.4f', na_rep='')
    
    print("-" * 40)
    print(f"Successfully saved to: {output_path}")
    print("Format: CSV (Missing metrics left blank)")
    print("-" * 40)

    # Print a preview of the Test split
    print("Preview (Test Split):")
    # Hide columns that are entirely blank in the preview for cleaner view
    test_view = output_df[output_df['Split'] == 'Test'].dropna(axis=1, how='all')
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(test_view)

if __name__ == '__main__':
    main()