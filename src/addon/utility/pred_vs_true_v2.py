import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import numpy as np
import seaborn as sns
import argparse
import os
import matplotlib.ticker as ticker
import re
from math import floor, ceil
from sklearn.metrics import r2_score, mean_absolute_error

from addon.loader.qm9_extend import QM9_extend
from addon.loader.chromophore import Chromophore
from addon.loader.csd import CSD


prop_format = {
        'E_HOMO': r'$E_{\rm HOMO}$',
        'E_LUMO': r'$E_{\rm LUMO}$',
        'E_L-H': r'$E_{\rm Gap}$',
        'E_GS_tot': r'$E_{\rm GS, tot}$',
        'E_S1_tot': r'$E_{\rm S_1, tot}$',
        'E_T1_tot': r'$E_{\rm T_1, tot}$',
        'E_S1': r'$E_{\rm S_1}$',
        'E_T1': r'$E_{\rm T_1}$'
    }

def get_data(dataset_name, root='/home/jingheng/projects/gps_test/datasets/'):
    if 'qm9_ex' in dataset_name.lower():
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
    edge_attr = data.edge_attr
    is_aromatic = 3 in edge_attr
    return is_aromatic

def _norm_id(name):
    '''Normalise a molecule identifier so that an integer ID written without
    leading zeros ('4097') matches a zero-padded dataset tag ('04097').'''
    s = str(name).strip()
    try:
        return str(int(s))
    except (ValueError, TypeError):
        return s

def determine_properties_to_plot(log_dir):
    log_dir_str = str(log_dir)
    
    dataset_type = "qm9"
    for i in ["qm9_ex",'ocelot','chromophore','csd']:
        if i in log_dir_str.lower():
            if 'qm9' in log_dir_str.lower():
                dataset_type = "qm9_ex"
            elif 'ocelot' in log_dir_str.lower():
                dataset_type = 'ocelot'
            else:
                dataset_type = 'csd'
    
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
    
    found_properties = []
    for keyword, prop in keyword_to_property.items():
        if re.search(r'\b' + keyword + r'\b', log_dir_str, re.IGNORECASE):
            found_properties.append(prop)
    
    if found_properties:
        return found_properties, dataset_type
    
    if (dataset_type in ["qm9_ex","ocelot","csd"]):
        return ['E_HOMO', 'E_LUMO', 'E_GS_tot', 'E_S1_tot', 'E_T1_tot', 'E_S1', 'E_T1'], dataset_type
    else:
        return ['E_HOMO', 'E_LUMO', 'E_L-H'], dataset_type

def get_num_properties(log_dir):
    properties, dataset_type = determine_properties_to_plot(log_dir)
    return len(properties)

def plot_scatter_comparison(log_dir, exp_id, selected_seeds=None, show_aromatic=False):
    # ====================================================================
    # UI Configuration (Nature Computational Science style)
    # ====================================================================
    import matplotlib as mpl
    sns.set_theme(style="ticks", context="paper") 
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'], 
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.labelsize': 12,
        'axes.labelweight': 'bold',
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 9,
        'legend.frameon': True,
        'legend.edgecolor': 'white',
        'axes.linewidth': 1.0,           
        'axes.edgecolor': '#333333',     
        'xtick.color': '#333333',
        'ytick.color': '#333333',
        'text.color': '#333333',
        'figure.dpi': 300,               
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1
    })
    
    properties, dataset_type = determine_properties_to_plot(log_dir)
    num_props = len(properties)

    dataset = None
    name_to_idx = {}
    if show_aromatic:
        print(f"Loading dataset {dataset_type} for aromaticity check...")
        dataset = get_data(dataset_type)
        name_to_idx = {_norm_id(dataset[i].name): i for i in range(len(dataset))}
    
    print(f"Plotting properties: {properties}")
    print(f"Number of properties: {num_props}")
    
    split_tags = ['train', 'val', 'test']
    
    # Updated color palette for better contrast between Train and Val
    # Train: Steel Blue, Val: Goldenrod, Test: Crimson Red
    tag_colors = ["#65A4CD", "#72B04A", "#F79D7C"]
    
    if selected_seeds is None or len(selected_seeds) == 0:
        selected_seeds = detect_available_seeds(log_dir)
        if not selected_seeds:
            print("No seed directories found. Please specify seeds with --seeds.")
            return
    
    for prop in properties:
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
        
        if n_seeds == 0:
            print(f"No seeds to plot for {prop}")
            continue
            
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 3.5 * n_rows), dpi=360)
        
        if isinstance(axes, np.ndarray):
            axes = axes.reshape(n_rows, n_cols)
        else:
            axes = np.array([[axes]])
        
        # fig.suptitle(f'Prediction vs True Value for {prop_format[prop]}', 
                    #  fontsize=15, fontweight='bold', color='#2C3E50', y=1.02)
        
        all_true_values = []
        all_pred_values = []
        
        # First pass: collect values to determine axis limits
        for seed in selected_seeds:
            for split in split_tags:
                csv_path = Path(log_dir) / str(seed) / split / 'results.csv'
                if not csv_path.exists(): continue
                try:
                    df = pd.read_csv(csv_path, header=None)
                    pred_df = df.iloc[:, 1 : num_props+1]
                    true_df = df.iloc[:, -num_props:]               
                    pred_columns = [f'pred_{p}' for p in properties]
                    true_columns = [f'true_{p}' for p in properties]
                    combined_df = pd.concat([pred_df.reset_index(drop=True), true_df.reset_index(drop=True)], axis=1)
                    combined_df.columns = pred_columns + true_columns
                    for col in combined_df.columns:
                        combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')
                    finite_mask = np.isfinite(combined_df[f'true_{prop}']) & np.isfinite(combined_df[f'pred_{prop}'])
                    df_finite = combined_df[finite_mask]
                    if len(df_finite) > 0:
                        all_true_values.extend(df_finite[f'true_{prop}'].values)
                        all_pred_values.extend(df_finite[f'pred_{prop}'].values)
                except Exception as e:
                    print(f"Error processing {csv_path}: {str(e)}")
                    continue
        
        if len(all_true_values) > 0:
            all_vals = np.concatenate([all_true_values, all_pred_values])
            finite_vals = all_vals[np.isfinite(all_vals)]
            min_val = np.percentile(finite_vals, 0)
            max_val = np.percentile(finite_vals, 100)
            margin = (max_val - min_val) * 0.0  
            axis_limits = (floor(min_val - margin), ceil(max_val + margin))
        else:
            axis_limits = (-10, 10)
        
        has_data_for_any_seed = False
        
        # Second pass: plotting
        for seed_idx, seed in enumerate(selected_seeds):
            row_idx = seed_idx // n_cols
            col_idx = seed_idx % n_cols
            
            if show_aromatic:
                if n_seeds * 2 <= max_cols:
                    ax_aro = axes[0, seed_idx * 2]
                    ax_non = axes[0, seed_idx * 2 + 1]
                    curr_axes = [ax_aro, ax_non]
                else:
                    ax_aro = axes[row_idx * 2, col_idx]
                    ax_non = axes[row_idx * 2 + 1, col_idx]
                    curr_axes = [ax_aro, ax_non]
            elif n_seeds == 1:
                ax = axes[0][0]
                curr_axes = [ax]
            else:
                ax = axes[row_idx, col_idx]
                curr_axes = [ax]
            
            has_data_for_this_seed = False
            n_aro, n_non = 0, 0
            
            # Dictionary to store data for R2 calculation
            split_data_aro = {split: {'true': [], 'pred': []} for split in split_tags}
            split_data_non = {split: {'true': [], 'pred': []} for split in split_tags}
            split_data_all = {split: {'true': [], 'pred': []} for split in split_tags}
            
            for split, color in zip(split_tags, tag_colors):
                csv_path = Path(log_dir) / str(seed) / split / 'results.csv'
                if not csv_path.exists(): continue
                try:
                    df = pd.read_csv(csv_path, header=None)
                    name_df = df.iloc[:, 0]
                    pred_df = df.iloc[:, 1 : num_props+1]
                    true_df = df.iloc[:, -num_props:]
                    pred_columns = [f'pred_{p}' for p in properties]
                    true_columns = [f'true_{p}' for p in properties]
                    combined_df = pd.concat([pred_df.reset_index(drop=True), true_df.reset_index(drop=True)], axis=1)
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
                            norm_names = np.array([_norm_id(n) for n in current_names])
                            known = np.array([k in name_to_idx for k in norm_names])
                            if not known.all():
                                missing = sorted(set(current_names[~known].tolist()))[:10]
                                print(f"[WARNING] {int((~known).sum())}/{len(current_names)} molecule IDs failed to map "
                                      f"(e.g. {missing}); they default to non-aromatic - fix the ID serialisation.",
                                      file=sys.stderr)
                            is_aro = np.array([check_aromatic(dataset[name_to_idx[k]]) if k in name_to_idx else False
                                               for k in norm_names])
                            n_aro += is_aro.sum()
                            n_non += (~is_aro).sum()
                            
                            # Store data for R2 calculation
                            split_data_aro[split]['true'].extend(df_finite[true_col][is_aro].values)
                            split_data_aro[split]['pred'].extend(df_finite[pred_col][is_aro].values)
                            split_data_non[split]['true'].extend(df_finite[true_col][~is_aro].values)
                            split_data_non[split]['pred'].extend(df_finite[pred_col][~is_aro].values)
                            
                            ax_aro.scatter(df_finite[true_col][is_aro], df_finite[pred_col][is_aro], 
                                           s=12, alpha=0.45, color=color, marker='o', edgecolors='none', label=f'{split.capitalize()}')
                            ax_non.scatter(df_finite[true_col][~is_aro], df_finite[pred_col][~is_aro], 
                                           s=12, alpha=0.45, color=color, marker='o', edgecolors='none', label=f'{split.capitalize()}')
                            curr_axes = [ax_aro, ax_non]
                        else:
                            # Store data for overall R2 calculation
                            split_data_all[split]['true'].extend(df_finite[true_col].values)
                            split_data_all[split]['pred'].extend(df_finite[pred_col].values)
                            
                            ax.scatter(df_finite[true_col], df_finite[pred_col], 
                                       s=12, alpha=0.45, color=color, edgecolors='none', label=f'{split.capitalize()}')
                            curr_axes = [ax]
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
                    a.set_xlim(axis_limits)
                    a.set_ylim(axis_limits)
                    a.set_aspect('equal', adjustable='box')
                    
                    num_ticks = 5
                    tick_positions = np.linspace(axis_limits[0], axis_limits[1], num_ticks)
                    a.set_xticks(tick_positions)
                    a.set_yticks(tick_positions)
                    a.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
                    a.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
                    
                    a.plot(axis_limits, axis_limits, linestyle='--', lw=1.5, alpha=0.6, color='#7F8C8D', zorder=0)
                    
                    a.grid(True, linestyle='--', alpha=0.3, color='#BDC3C7', zorder=0)
                    sns.despine(ax=a, top=True, right=True)
                    
                    # Force legend to top-left
                    if seed_idx == 0:
                        a.legend(loc='upper left', fontsize=9, framealpha=0.9, markerscale=1.5, handletextpad=0.2)
                    
                    # Process Sub-titles, Tags, and R2 values
                    if show_aromatic is True:
                        if a == ax_aro:
                            n_mol = n_aro
                            sub_title = "Aromatic"
                            # Calculate R2 for Aromatic
                            r2_text = ""
                            for split in split_tags:
                                if split in ['train','val']:
                                    continue
                                if len(split_data_aro[split]['true']) > 1:
                                    r2 = r2_score(split_data_aro[split]['true'], split_data_aro[split]['pred'])
                                    mae = mean_absolute_error(split_data_aro[split]['true'], split_data_aro[split]['pred'])
                                    r2_text += f"{split.capitalize()} $R^2$: {r2:.3f}\n"
                                    r2_text += f"{split.capitalize()} MAE: {mae:.3f} eV\n"
                        else:
                            n_mol = n_non
                            sub_title = "Non-Aromatic"
                            # Calculate R2 for Non-Aromatic
                            r2_text = ""
                            for split in split_tags:
                                if split in ['train','val']:
                                    continue                
                                if len(split_data_non[split]['true']) > 1:
                                    r2 = r2_score(split_data_non[split]['true'], split_data_non[split]['pred'])
                                    mae = mean_absolute_error(split_data_non[split]['true'], split_data_non[split]['pred'])
                                    r2_text += f"{split.capitalize()} $R^2$: {r2:.3f}\n"
                                    r2_text += f"{split.capitalize()} MAE: {mae:.3f} eV\n"
                        
                        a.set_title(sub_title, fontsize=12, fontweight='bold', color='#34495E', pad=10)
                        
                        # Annotate N and R2 values in the bottom-right corner
                        full_annotation = f"$N = {n_mol}$\n{r2_text.strip()}"
                        a.annotate(full_annotation, xy=(0.95, 0.05), xycoords='axes fraction', 
                                   ha='right', va='bottom', fontsize=9, color='#333333')
                        
                    else:
                        # a.set_title(f'Seed {seed}', fontsize=12, fontweight='bold', color='#34495E', pad=10)
                        a.set_title('  ', fontsize=12, fontweight='bold', color='#34495E', pad=10)
                        # Calculate Overall R2
                        r2_text = ""
                        for split in split_tags:
                            if split in ['train','val']:
                                continue
                            if len(split_data_all[split]['true']) > 1:
                                r2 = r2_score(split_data_all[split]['true'], split_data_all[split]['pred'])
                                mae = mean_absolute_error(split_data_all[split]['true'], split_data_all[split]['pred'])
                                r2_text += f"{split.capitalize()} $R^2$: {r2:.3f}\n"
                                r2_text += f"{split.capitalize()} MAE: {mae:.3f} eV\n"                                
                        
                        a.annotate(r2_text.strip(), xy=(0.95, 0.05), xycoords='axes fraction', 
                                   ha='right', va='bottom', fontsize=9, color='#333333')
                    
                    if row_idx == n_rows - 1 or (n_seeds == 1 and row_idx == 0):
                        a.set_xlabel('True Value (eV)', fontsize=11, fontweight='bold')
                    if col_idx == 0 or n_seeds == 1:
                        a.set_ylabel('Predicted Value (eV)', fontsize=11, fontweight='bold')

        if show_aromatic is False:
            for seed_idx in range(n_seeds, n_rows * n_cols):
                row_idx = seed_idx // n_cols
                col_idx = seed_idx % n_cols
                if n_seeds > 1:  
                    axes[row_idx, col_idx].axis('off')

        if has_data_for_any_seed:
            os.makedirs('graph', exist_ok=True)
            seeds_str = '_'.join(map(str, selected_seeds))
            aro = "_aro" if show_aromatic else ""
            save_path = f'graph/{exp_id}_{dataset_type}_{prop}{aro}_seeds_{seeds_str}'
            
            plt.tight_layout(pad=1.5)
            plt.savefig(save_path + '.png')
            plt.savefig(save_path + '.pdf') 
            plt.close()
            print(f"✅ Enhanced scatter plot saved: {save_path}.pdf")
        else:
            print(f"❌ No data found for {prop} (Data length was 0), skipping plot")
            plt.close()

def detect_available_seeds(log_dir):
    available_seeds = []
    log_path = Path(log_dir)
    if not log_path.exists():
        print(f"Log directory not found: {log_dir}")
        return available_seeds
    for item in log_path.iterdir():
        if item.is_dir() and item.name.isdigit():
            seed = int(item.name)
            for split in ['train', 'val', 'test']:
                csv_path = item / split / 'results.csv'
                if csv_path.exists():
                    available_seeds.append(seed)
                    break  
    print(f"Detected available seeds: {available_seeds}")
    return sorted(available_seeds)

def main(log_dir='./', seeds=None, show_aromatic=False):
    clean_path = os.path.normpath(log_dir)
    path_parts = clean_path.split(os.sep)
    
    if len(path_parts) >= 3:
        framework = path_parts[-3]   
        model_arch = path_parts[-2]  
        dataset_folder = path_parts[-1] 
    else:
        framework = "Exp"
        model_arch = path_parts[-2] if len(path_parts) >= 2 else "Model"
        dataset_folder = path_parts[-1]
        
    if "qm9" in dataset_folder.lower():
        dataset_base = "QM9"
    elif "chromophore" in dataset_folder.lower():
        dataset_base = "Chromophore"
    elif "csd" in dataset_folder.lower():
        dataset_base = "CSD"
    
    exp_id = f"{framework}_{model_arch}_{dataset_base}"
    
    if not Path(log_dir).exists():
        print(f"Log directory not found: {log_dir}")
        return
    
    print(f"Generating scatter plots for experiment: {exp_id}")
    
    selected_seeds = []
    if seeds:
        try:
            selected_seeds = [int(seed) for seed in seeds.split(',')]
            print(f"Using user-specified seeds: {selected_seeds}")
        except ValueError:
            print("Invalid seed format. Please use comma-separated integers.")
            return
    
    plot_scatter_comparison(log_dir, exp_id, selected_seeds, show_aromatic=show_aromatic)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate scatter plots comparing predictions vs true values'
    )
    parser.add_argument('--log-dir', default='./', help='Parent directory containing seed folders')
    parser.add_argument('--seeds', default=None, help='Comma-separated list of seeds to plot (e.g., 0,1,3)')
    parser.add_argument('--show-aromatic', action='store_true', help='Highlight aromatic molecules')

    args = parser.parse_args()
    main(log_dir=args.log_dir, seeds=args.seeds, show_aromatic=args.show_aromatic)