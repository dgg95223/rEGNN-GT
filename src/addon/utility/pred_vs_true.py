from dis import show_code
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import numpy as np
import seaborn as sns
import argparse
import os
import matplotlib.ticker as ticker
import re
from math import floor,ceil

from addon.loader.qm9_extend import QM9_extend
from addon.loader.chromophore import Chromophore
from addon.loader.csd import CSD


prop_format = {
        'E_HOMO': r'$E_{\rmHOMO}$',
        'E_LUMO': r'$E_{\rmLUMO}$',
        'E_L-H': r'$E_{\rmGap}$',
        'E_GS_tot': r'$E_{\rmGS\_tot}$',
        'E_S1_tot': r'$E_{\rmS_1\_tot}$',
        'E_T1_tot': r'$E_{\rmT_1\_tot}$',
        'E_S1': r'$E_{\rmS_1}$',
        'E_T1': r'$E_{\rmT_1}$'
    }

def get_data(dataset_name, root='/home/jingheng/projects/gps_test/datasets/'):
    if 'qm9_extend' in dataset_name.lower():
        dataset = QM9_extend(root=root+'QM9_extend')
    elif dataset_name.lower() in ['chromophore', 'ocelot']  :
        dataset = Chromophore(root=root+'Chromophore')
    elif 'csd' in dataset_name.lower():
        dataset = CSD(root=root+'CSD')
    else:
        print('The specified dataset is not available.')
        raise ValueError
    return dataset

def check_aromatic(data):
    '''
    Check if the molecule is aromatic: if it contains aromatic bonds
    which determined by using openbabel and rdkit.
    Input:
        data: a PyG data object
    Return:
        Bool, True or False
    '''
    edge_attr = data.edge_attr
    is_aromatic = 3 in edge_attr

    return is_aromatic

def determine_properties_to_plot(log_dir):
    """Determine which properties to plot based on directory name and dataset type"""
    log_dir_str = str(log_dir)
    
    # First, determine dataset type
    dataset_type = "qm9"
    if ("qm9_ex" in log_dir_str.lower()) or ('ocelot' in log_dir_str.lower()) or ('chromophore' in log_dir_str.lower()):
        if 'qm9' in log_dir_str.lower():
            dataset_type = "qm9_ex"
        else:
            dataset_type = 'ocelot'
    
    # Define keyword to property mapping
    keyword_to_property = {
        'homo': 'E_HOMO',
        'lumo': 'E_LUMO', 
        'gap': 'E_L-H',
        'gs': 'E_GS_tot',
        's1': 'E_S1_tot',
        't1': 'E_T1_tot',
        'es1': 'E_S1',
        'et1': 'E_T1'
    }
    
    # Check for specific tags in the directory path
    found_properties =[]
    for keyword, prop in keyword_to_property.items():
        if re.search(r'\b' + keyword + r'\b', log_dir_str, re.IGNORECASE):
            found_properties.append(prop)
    
    # If specific properties were found via keywords, use them
    if found_properties:
        return found_properties, dataset_type
    
    # Otherwise, use default properties based on dataset type
    if (dataset_type == "qm9_ex") or (dataset_type == "ocelot"):
        return['E_HOMO', 'E_LUMO', 'E_GS_tot', 'E_S1_tot', 'E_T1_tot', 'E_S1', 'E_T1'], dataset_type
    else:  # qm9
        return['E_HOMO', 'E_LUMO', 'E_L-H'], dataset_type

def get_num_properties(log_dir):
    """Get the number of properties based on dataset type"""
    properties, dataset_type = determine_properties_to_plot(log_dir)
    return len(properties)

def plot_scatter_comparison(log_dir, exp_id, selected_seeds=None, show_aromatic=False):
    """Plot scatter plots comparing predictions vs true values for selected seeds"""
    sns.set_style("whitegrid")
    plt.rcParams.update({
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8
    })
    
    # Determine properties to analyze based on dataset type
    properties, dataset_type = determine_properties_to_plot(log_dir)
    num_props = len(properties)

    dataset = None
    name_to_idx = {}
    if show_aromatic:
        print(f"Loading dataset {dataset_type} for aromaticity check...")
        dataset = get_data(dataset_type)
        name_to_idx = {str(dataset[i].name): i for i in range(len(dataset))}
    
    print(f"Plotting properties: {properties}")
    print(f"Number of properties: {num_props}")
    
    split_tags = ['train', 'val', 'test']
    tag_colors = ['blue', 'green', 'red']  # Colors for each split
    
    # If no seeds are selected, try to detect available seeds
    if selected_seeds is None or len(selected_seeds) == 0:
        selected_seeds = detect_available_seeds(log_dir)
        if not selected_seeds:
            print("No seed directories found. Please specify seeds with --seeds.")
            return
    
    # For each property, create a separate figure
    for prop in properties:
        # Create figure with subplots for each seed
        n_seeds = len(selected_seeds)
        max_cols = 4

        if show_aromatic:
            n_rows = (n_seeds + max_cols - 1) // max_cols
            n_cols = min(n_seeds, max_cols)
            if n_seeds <= max_cols / 2:
                n_cols = 2 * n_cols
            else:
                n_rows = 2 * n_rows
        else:
            if n_seeds < max_cols:
                max_cols = n_seeds
            n_rows = (n_seeds + max_cols - 1) // max_cols
            n_cols = min(n_seeds, max_cols)     
        
        # Create figure only if we have seeds to plot
        if n_seeds == 0:
            print(f"No seeds to plot for {prop}")
            continue
            
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.7 * n_cols, 3.0 * n_rows), dpi=360)
        
        # ========================================================
        # 【核心修复】：安全重塑子图数组，完美兼容单 Seed + 双子图
        # ========================================================
        if isinstance(axes, np.ndarray):
            axes = axes.reshape(n_rows, n_cols)
        else:
            axes = np.array([[axes]])
        
        fig.suptitle(f'Prediction vs True Value for {prop_format[prop]}', fontsize=14)
        
        # Collect all data to determine global axis limits for this property
        all_true_values = []
        all_pred_values =[]
        
        # First pass: collect all data for consistent axis limits
        for seed in selected_seeds:
            for split in split_tags:
                csv_path = Path(log_dir) / str(seed) / split / 'results.csv'
                if not csv_path.exists():
                    continue
                    
                try:
                    # Read CSV and process
                    df = pd.read_csv(csv_path, header=None)
                    
                    # Determine number of properties based on dataset type
                    num_props = get_num_properties(log_dir)
                    
                    # Extract the first num_props columns (pred) and last num_props columns (true), 
                    # skipping the empty column in between
                    pred_df = df.iloc[:, 1 : num_props+1]
                    true_df = df.iloc[:, num_props+2 : num_props+2 + num_props]               
                    
                    # Generate column names based on properties
                    pred_columns = [f'pred_{p}' for p in properties]
                    true_columns =[f'true_{p}' for p in properties]
                    
                    # Combine into a single DataFrame with proper column names
                    combined_df = pd.concat([pred_df, true_df], axis=1)
                    combined_df.columns = pred_columns + true_columns
                    
                    # Convert all columns to numeric, coerce errors to NaN
                    for col in combined_df.columns:
                        combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')
                    
                    # Filter finite values for this property
                    true_col = f'true_{prop}'
                    pred_col = f'pred_{prop}'
                    finite_mask = np.isfinite(combined_df[true_col]) & np.isfinite(combined_df[pred_col])
                    df_finite = combined_df[finite_mask]
                    
                    if len(df_finite) > 0:
                        all_true_values.extend(df_finite[true_col].values)
                        all_pred_values.extend(df_finite[pred_col].values)
                    
                except Exception as e:
                    print(f"Error processing {csv_path}: {str(e)}")
                    continue
        
        # Determine global min and max for this property
        if len(all_true_values) > 0:
            all_vals = np.concatenate([all_true_values, all_pred_values])
            finite_vals = all_vals[np.isfinite(all_vals)]
            
            min_val = np.percentile(finite_vals, 0)
            max_val = np.percentile(finite_vals, 100)
            
            # Add 10% margin
            margin = (max_val - min_val) * 0.0
            axis_limits = (floor(min_val - margin), ceil(max_val + margin))
            
            # Print metric value range information
            true_min = np.min(all_true_values)
            true_max = np.max(all_true_values)
            pred_min = np.min(all_pred_values)
            pred_max = np.max(all_pred_values)
            print(f"Property {prop}: True values range from {true_min:.4f} to {true_max:.4f}")
            print(f"Property {prop}: Predicted values range from {pred_min:.4f} to {pred_max:.4f}")
            print(f"Property {prop}: Using axis limits: {axis_limits[0]:.4f} to {axis_limits[1]:.4f}")
        else:
            print(f"Warning: No finite values found for {prop}. Using default range.")
            axis_limits = (-10, 10)
        
        # Second pass: plot each selected seed
        has_data_for_any_seed = False
        for seed_idx, seed in enumerate(selected_seeds):
            row_idx = seed_idx // n_cols
            col_idx = seed_idx % n_cols
            
            # For single seed case
            if show_aromatic:
                if n_seeds * 2 <= max_cols:
                    ax_aro = axes[0, seed_idx * 2]
                    ax_non = axes[0, seed_idx * 2 + 1]
                    curr_axes =[ax_aro, ax_non]
                else:
                    ax_aro = axes[row_idx * 2, col_idx]
                    ax_non = axes[row_idx * 2 + 1, col_idx]
                    curr_axes = [ax_aro, ax_non]
            elif n_seeds == 1:
                ax = axes[0][0]
                curr_axes =[ax]
            else:
                ax = axes[row_idx, col_idx]
                curr_axes = [ax]
            
            has_data_for_this_seed = False

            n_aro = 0
            n_non = 0
            
            # Plot val and test data for this seed
            for split, color in zip(split_tags, tag_colors):
                csv_path = Path(log_dir) / str(seed) / split / 'results.csv'
                if not csv_path.exists():
                    continue
                    
                try:
                    # Read CSV and process
                    df = pd.read_csv(csv_path, header=None)
                    
                    num_props = get_num_properties(log_dir)
                    
                    name_df = df.iloc[:, 0]
                    pred_df = df.iloc[:, 1 :num_props+1]
                    true_df = df.iloc[:, num_props+2: num_props+3+num_props]
                    
                    pred_columns = [f'pred_{p}' for p in properties]
                    true_columns =[f'true_{p}' for p in properties]
                    
                    combined_df = pd.concat([pred_df, true_df], axis=1)
                    combined_df.columns = pred_columns + true_columns
                    
                    for col in combined_df.columns:
                        combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')
                    
                    true_col = f'true_{prop}'
                    pred_col = f'pred_{prop}'
                    finite_mask = np.isfinite(combined_df[true_col]) & np.isfinite(combined_df[pred_col])
                    df_finite = combined_df[finite_mask]
                    
                    if len(df_finite) > 0:
                        if show_aromatic and dataset is not None:
                            current_names = name_df[finite_mask.values].astype(str).values
                            is_aro = np.array([check_aromatic(dataset[name_to_idx[n]]) if n in name_to_idx else False for n in current_names])
                            n_aro += is_aro.sum()
                            n_non += (~is_aro).sum()
                            
                            ax_aro.scatter(
                                df_finite[true_col][is_aro], df_finite[pred_col][is_aro], 
                                s=12, alpha=0.4, color=color, marker='x',
                                label=f'{split.capitalize()} (Aro)'
                            )
                            ax_non.scatter(
                                df_finite[true_col][~is_aro], df_finite[pred_col][~is_aro], 
                                s=8, alpha=0.1, color=color, marker='o',
                                label=f'{split.capitalize()} (Non)'
                            )
                            curr_axes =[ax_aro, ax_non]
                        else:
                            ax.scatter(
                                df_finite[true_col], df_finite[pred_col], 
                                s=8, alpha=0.1, color=color,
                                label=f'{split.capitalize()}'
                            )
                            curr_axes = [ax]
                        print(f'Seed {seed}, Split {split}: {len(df_finite[true_col])} points')
                        has_data_for_this_seed = True
                        has_data_for_any_seed = True
                    
                except Exception as e:
                    print(f"Error processing {csv_path}: {str(e)}")
                    continue
            
            if not has_data_for_this_seed:
                for a in curr_axes:
                    a.axis('off')
            else:
                for a in curr_axes:
                    a.set_xlim(np.dot(axis_limits , 1))
                    a.set_ylim(np.dot(axis_limits , 1))
                    
                    tick_min  = np.round(axis_limits[0])
                    tick_max  = np.round(axis_limits[1])
                    num_ticks = 5
                    tick_positions = np.linspace(tick_min, tick_max, num_ticks)
                    a.set_xticks(tick_positions)
                    a.set_yticks(tick_positions)
                    a.xaxis.set_major_formatter(ticker.FormatStrFormatter('%2.1f'))
                    a.yaxis.set_major_formatter(ticker.FormatStrFormatter('%2.1f'))
                    a.set_aspect('equal')
                    
                    a.plot((-20,20),  (-20,20), '-', lw=1, alpha=1, c='black')
                    
                    a.set_title(f'Seed {seed}', fontsize=10)
                    if row_idx == n_rows - 1 or (n_seeds == 1 and row_idx == 0):
                        a.set_xlabel('True Value (eV)', fontsize=9)
                    if col_idx == 0 or n_seeds == 1:
                        a.set_ylabel('Predicted Value (eV)', fontsize=9)
                    
                    a.grid(True, linestyle='--', alpha=0.3)
                    
                    if seed_idx == 0:
                        a.legend(loc='best', fontsize=8)
                    if (seed == selected_seeds[-1]) and (show_aromatic is True):
                        if a == ax_aro:
                            n_mol = n_aro
                            tag   = r'$N_{aro}$'
                        else:
                            n_mol = n_non
                            tag   = r'$N_{non}$'
                        a.annotate(f'{tag}={n_mol}', xy=(0.95, 0.05), xycoords='axes fraction', ha='right')
        
        if show_aromatic is False:
            for seed_idx in range(n_seeds, n_rows * n_cols):
                row_idx = seed_idx // n_cols
                col_idx = seed_idx % n_cols
                if n_seeds > 1:  
                    axes[row_idx, col_idx].axis('off')
        else:
            pass

        if has_data_for_any_seed:
            os.makedirs('graph', exist_ok=True)
            seeds_str = '_'.join(map(str, selected_seeds))
            aro = "_aro" if show_aromatic else ""
            save_path = f'graph/{exp_id}_{dataset_type}_{prop}{aro}_seeds_{seeds_str}.png'
            
            plt.tight_layout() 
            plt.savefig(save_path, bbox_inches='tight')
            plt.close()
            print(f"Saved scatter plot for {prop} to {save_path}")
        else:
            print(f"No data found for {prop}, skipping plot")
            plt.close()

def detect_available_seeds(log_dir):
    available_seeds =[]
    log_path = Path(log_dir)
    
    if not log_path.exists():
        print(f"Log directory not found: {log_dir}")
        return available_seeds
    
    for item in log_path.iterdir():
        if item.is_dir() and item.name.isdigit():
            seed = int(item.name)
            for split in['train', 'val', 'test']:
                csv_path = item / split / 'results.csv'
                if csv_path.exists():
                    available_seeds.append(seed)
                    break  
    
    print(f"Detected available seeds: {available_seeds}")
    return sorted(available_seeds)

def main(log_dir='./', seeds=None, show_aromatic=False):
    exp_id     = str(Path(log_dir).parent).split('/')[0]
    model_type =[i for i in exp_id.split('_') if i][1]
    if 'GPS' in log_dir:
        model_type  = 'GPS_' + model_type
    exp_id     = model_type + '_'.join([i for i in exp_id.split('_') if i][3:])
    
    if not Path(log_dir).exists():
        print(f"Log directory not found: {log_dir}")
        return
    
    print(f"Generating scatter plots for experiment: {exp_id}")
    
    selected_seeds = []
    if seeds:
        try:
            selected_seeds =[int(seed) for seed in seeds.split(',')]
            print(f"Using user-specified seeds: {selected_seeds}")
        except ValueError:
            print("Invalid seed format. Please use comma-separated integers.")
            return
    
    plot_scatter_comparison(log_dir, exp_id, selected_seeds, show_aromatic=show_aromatic)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate scatter plots comparing predictions vs true values'
    )
    parser.add_argument('--log-dir', default='./', 
                       help='Parent directory containing seed folders')
    parser.add_argument('--seeds', default=None,
                       help='Comma-separated list of seeds to plot (e.g., 0,1,3)')
    parser.add_argument('--show-aromatic', action='store_true', help='Highlight aromatic molecules')

    args = parser.parse_args()
    
    main(log_dir=args.log_dir, seeds=args.seeds, show_aromatic=args.show_aromatic)

