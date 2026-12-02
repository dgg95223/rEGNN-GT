import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D

# ==========================================
# 1. 核心数据录入
# ==========================================
data = {
    'Model': [
        'GatedGCN', 'EGNN', 'rEGNN', 
        'EGNN+', 'EGNN-GT', 
        'rEGNN+', r'rEGNN-GT (Ours)', 'DimeNet++'
    ],
    'Params': [0.59, 0.94, 1.05, 1.40, 1.87, 1.52, 1.98, 3.09], # X 轴数据
    # 'QM9_Time': [74.81, 97.83, 104.82, 124.16, 186.63, 141.70, 203.62, 204.67], # 气泡大小
    'QM9_Mem': [860, 1136, 1278, 1188, 1214, 1330, 1374, 3550], # 气泡大小
    'QM9_MAE': [0.0337, 0.0174, 0.0175, 0.0160, 0.0156, 0.0166, 0.0163, 0.0142], # Y 轴数据
    # 'Chromo_Time': [9.67, 12.28, 13.14, 16.21, 25.09, 18.07, 25.74, 25.47],     # 气泡大小
    'Chromo_Mem': [1256, 1802, 2116, 2014, 2070, 2274, 2396, 6548],     # 气泡大小
    'Chromo_MAE': [0.0714, 0.0534, 0.0473, 0.0524, 0.0483, 0.0464, 0.0415, 0.0430], # Y 轴数据
    # 'CSD_Time': [9.67, 12.28, 13.14, 16.21, 25.09, 18.07, 25.74, 25.47],     # 气泡大小
    'CSD_Mem': [1700, 2674, 3176, 2990, 3342, 3392, 4068, 11670],     # 气泡大小
    'CSD_MAE': [0.1081, 0.0841, 0.0676, 0.0748, 0.0690, 0.0628, 0.0579, 0.0664] # Y 轴数据
}

df = pd.DataFrame(data)

# ==========================================
# 2. 色彩映射策略
# ==========================================
color_palette = {
    r'rEGNN-GT (Ours)': '#E64B35',      # 深珊瑚红
    'DimeNet++': '#4DBBD5', # 亮海蓝
    'rEGNN Variants': '#00A087',         # 质感翠绿
    'Standard Baselines': '#95A5A6'      # 高级灰
}

def assign_color(model_name):
    if 'Ours' in model_name: return color_palette[r'rEGNN-GT (Ours)']
    if 'DimeNet++' in model_name: return color_palette['DimeNet++']
    if 'rEGNN' in model_name: return color_palette['rEGNN Variants']
    return color_palette['Standard Baselines']

df['Color'] = df['Model'].apply(assign_color)

# 气泡大小缩放系数
TIME_SCALE_QM9 = 1/1024 * 100
TIME_SCALE_CHROMO = 1/1024 * 100

# ==========================================
# 3. 极简排版字典 (应对不同分布)
# ==========================================
offsets_qm9 = {
    'GatedGCN': (12, 0, False, 'left', 'center'),      
    'EGNN': (-15, -5, True, 'right', 'center'),         
    'rEGNN': (10, 15, True, 'center', 'bottom'),        
    'EGNN+': (-5, -20, True, 'center', 'top'),         
    'rEGNN+': (-5, 15, True, 'center', 'bottom'),       
    'EGNN-GT': (5, -15, False, 'center', 'top'),     
    r'rEGNN-GT (Ours)': (45, 15, True, 'center', 'bottom'), 
    'DimeNet++': (0, -20, False, 'center', 'top')  
}

offsets_chromo = {
    'GatedGCN': (12, 0, False, 'left', 'center'),      
    'EGNN': (-10, 0, False, 'right', 'center'),        
    'rEGNN': (0, -15, False, 'center', 'top'),        
    'EGNN+': (0, 15, False, 'center', 'bottom'),        
    'rEGNN+': (0, -20, False, 'center', 'top'),       
    'EGNN-GT': (-5, 20, False, 'center', 'bottom'),           
    'DimeNet++': (-5, 20, False, 'center', 'bottom'),     
    r'rEGNN-GT (Ours)': (20, -20, False, 'center', 'top') 
}

offsets_csd = {
    'GatedGCN': (12, 0, False, 'left', 'center'),      
    'EGNN': (-10, 0, False, 'right', 'center'),        
    'rEGNN': (0, -15, False, 'center', 'top'),        
    'EGNN+': (0, 15, False, 'center', 'bottom'),        
    'rEGNN+': (0, -20, False, 'center', 'top'),       
    'EGNN-GT': (-5, 20, False, 'center', 'bottom'),           
    'DimeNet++': (-5, 20, False, 'center', 'bottom'),     
    r'rEGNN-GT (Ours)': (20, -20, False, 'center', 'top') 
}

# ==========================================
# 4. 计算帕累托前沿
# ==========================================
def get_pareto_frontier(Xs, Ys):
    sorted_indices = np.argsort(Xs)
    pareto_front_x, pareto_front_y = [], []
    min_y = float('inf')
    for idx in sorted_indices:
        x, y = Xs[idx], Ys[idx]
        if y < min_y:  
            pareto_front_x.append(x)
            pareto_front_y.append(y)
            min_y = y
    return pareto_front_x, pareto_front_y

# ==========================================
# 5. 动态数据集注册 (想要单图，只需注释掉其中一个即可)
# ==========================================
datasets = [
    ('QM9-extend', 'Params', 'QM9_MAE', 'QM9_Mem', TIME_SCALE_QM9, offsets_qm9),
    # ('OCELOT Chromophore sub', 'Params', 'Chromo_MAE', 'Chromo_Mem', TIME_SCALE_CHROMO, offsets_chromo),
    # ('Padula\'s CSD sub', 'Params', 'CSD_MAE', 'CSD_Mem', TIME_SCALE_CHROMO, offsets_csd)
]

# ==========================================
# 6. 自适应动态画布生成
# ==========================================
sns.set_theme(style="ticks", context="paper")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 14,
    'axes.linewidth': 1.8,
    'axes.edgecolor': '#2C3E50',
    'axes.titlesize': 20,          
    'axes.labelsize': 17,          
    'xtick.labelsize': 14,         
    'ytick.labelsize': 14,
    'figure.dpi': 300
})

n_datasets = len(datasets)
# 动态调整画幅：单图 7.5x7.5，双图 15x7.5
fig_width = 10 * n_datasets
fig, axes = plt.subplots(1, n_datasets, figsize=(fig_width, 7.5), dpi=300)

# 防御性转换：确保 axes 始终是一个可迭代的 List，解决单图报错问题
if n_datasets == 1:
    axes = [axes]
else:
    axes = axes.flatten()

plt.subplots_adjust(bottom=0.25, wspace=0.18, top=0.9, left=0.08, right=0.95)

# ==========================================
# 7. 绘图主循环
# ==========================================
for idx, (ax, dataset_info) in enumerate(zip(axes, datasets)):
    title, x_col, y_col, time_col, scale, offsets_dict = dataset_info
    
    Xs, Ys = df[x_col].values, df[y_col].values
    Sizes = df[time_col].values * scale  
    Colors = df['Color'].values
    Labels = df['Model'].values
    
    ax.margins(x=0.22, y=0.22) 
    
    label_text = f"{chr(97 + idx)})" # 97 is 'a'
    x_pos = -0.14 if idx == 0 else -0.06
    ax.text(x_pos, 1.0, label_text, transform=ax.transAxes, 
            fontsize=24, fontweight='bold', color='#111111', 
            va='bottom', ha='right')

    # 帕累托线
    px, py = get_pareto_frontier(Xs, Ys)
    ax.plot(px, py, '--', color='#95A5A6', linewidth=2.5, zorder=1, label='Pareto Frontier')
    
    # 散点气泡
    ax.scatter(Xs, Ys, s=Sizes, c=Colors, alpha=0.85, edgecolors='white', linewidths=1.5, zorder=3)
    # 文本标注
    for i, label in enumerate(Labels):
        if label in ['EGNN+','rEGNN','EGNN-GT']:
            pass
        dx, dy, use_arrow, ha, va = offsets_dict.get(label, (0, 0, False, 'center', 'center'))
        fontweight = 'bold' if 'Ours' in label or 'DimeNet++' in label else 'normal'
        arrowprops = dict(arrowstyle="-", color='#7F8C8D', lw=1.2, shrinkA=5, shrinkB=2) if use_arrow else None
        
        ax.annotate(
            label, xy=(Xs[i], Ys[i]), xytext=(dx, dy), textcoords='offset points',
            fontsize=13.5, fontweight=fontweight, color='#2C3E50', zorder=5,
            ha=ha, va=va, bbox=dict(boxstyle="round,pad=0.2", fc=(1,1,1,0.75), ec="none"),
            arrowprops=arrowprops
        )

    ax.set_title(title, fontweight='bold', pad=20)
    ax.set_xlabel('Parameter Count (Millions)', fontweight='bold')
    
    # 动态Y轴标签：仅给最左侧的子图加上 Y 轴标签
    if idx == 0:
        ax.set_ylabel('Overall Test MAE (eV)', fontweight='bold')
        
    ax.grid(True, linestyle='--', alpha=0.3, color='#BDC3C7', zorder=0)
    sns.despine(ax=ax, top=True, right=True)

# ==========================================
# 8. 全局底侧图例的自适应布局
# ==========================================
# Pareto 线图例固定在第一个子图右上角
axes[0].legend(loc='upper right', frameon=False, fontsize=14)

# 颜色图例
color_handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=c, markersize=13, label=l) 
                 for l, c in color_palette.items()]
# 大小图例 (这里以 OCELOT 的缩放系数为视觉标尺)
# plt.show()
# time_anchors = [50, 150, 250]
# time_anchors = [5, 15, 25]
time_anchors = np.array([1, 2, 3])*1024
size_handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor='#95A5A6', 
                       markersize=1 * np.sqrt(t * TIME_SCALE_CHROMO), label=f'{t//1024} GiB') for t in time_anchors]

# 动态坐标挂载 (核心处理单图双图的图例避让)
if n_datasets == 1:
    # 单图模式：颜色放左边，尺寸放右边，挂载在同一个 axes[0] 下，且利用 add_artist 防止覆盖
    leg1 = axes[0].legend(handles=color_handles, loc='upper center', bbox_to_anchor=(0.25, -0.15), 
                          ncol=2, frameon=False, fontsize=13)
    leg1.get_title().set_fontweight('bold')
    leg1.set_title("Model Architecture Families", prop={'weight':'bold', 'size':14})
    axes[0].add_artist(leg1) # 保存第一个图例
    
    leg2 = axes[0].legend(handles=size_handles, loc='upper center', bbox_to_anchor=(0.80, -0.15), 
                          ncol=3, frameon=False, fontsize=13)
    leg2.get_title().set_fontweight('bold')
    leg2.set_title("GPU Memory Cost", prop={'weight':'bold', 'size':14})
    leg2._legend_box.sep = 18  
    axes[0].add_artist(leg2) # 保存第二个图例
else:
    # 多图模式：颜色挂左图底下，尺寸挂右图底下
    leg1 = axes[0].legend(handles=color_handles, loc='upper center', bbox_to_anchor=(0.5, -0.15), 
                          ncol=2, frameon=False, fontsize=14)
    leg1.get_title().set_fontweight('bold')
    leg1.set_title("Model Architecture Families", prop={'weight':'bold', 'size':15})

    leg2 = axes[-1].legend(handles=size_handles, loc='upper center', bbox_to_anchor=(0.5, -0.15), 
                          ncol=3, frameon=False, fontsize=14)
    leg2.get_title().set_fontweight('bold')
    leg2._legend_box.sep = 18  

    leg2.set_title("GPU Memory Cost", prop={'weight':'bold', 'size':15})

# 保存
save_path = "graph/pdf/pareto_frontier_params_accuracy.pdf"
plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
plt.savefig(save_path.replace('pdf', 'png'), bbox_inches='tight', pad_inches=0.1)
print(f"✅ 帕累托图生成完毕！保存在 {save_path}")
