import subprocess
import os
import re
import pandas as pd
from joblib import Parallel, delayed
from multiprocessing import Manager

# ==========================================
# 1. 全局与目标配置
# ==========================================
dataset_name = "CSD"  # 目标数据集: "QM9_extend", "CSD", "Chromophore"
# 【核心控制开关】：你要评测纯 GNN 还是带 Transformer 的 GPS 架构？
SEARCH_TARGET = "GPS"  # 可选项: "GNN" 或 "GPS"
YAML_PATH = f"{dataset_name}_{SEARCH_TARGET}.yaml"

FIXED_SEED = 0

NUM_GPUS = 4  # 你实际使用的显卡总数

# ==========================================
# 2. 待测试的架构集合 (Task List)
# ==========================================
# 基础 3D 引擎集合 (按需修改)
# BASE_GNN_ARCHS = ['CustomGatedGCN']

# 动态生成需要评测的架构列表
if SEARCH_TARGET.upper() == "GNN":
    BASE_GNN_ARCHS = ['rEGNN', 'EGNN','gatedgcnconv']
    ARCH_CHOICES = BASE_GNN_ARCHS
elif SEARCH_TARGET.upper() == "GPS":
    # GPS 模式下，包含 +Transformer 和 +None(仅FF)
    BASE_GNN_ARCHS = ['rEGNN', 'EGNN']
    ARCH_CHOICES = [f"{arch}+Transformer" for arch in BASE_GNN_ARCHS] + \
                   [f"{arch}+None" for arch in BASE_GNN_ARCHS]
else:
    raise ValueError("SEARCH_TARGET 必须是 'GNN' 或 'GPS'")

# ==========================================
# 3. 固定的超参数 (请填入你 HPO 出来的最佳配置)
# ==========================================
FIXED_USE_RWSE = False
FIXED_LR = 0.9e-3 # ocelot: 9e-4, qm9: 7e-4         # 填入固定的 Base LR
FIXED_WD = 7e-3 # ocelot: 7e-3, qm9: 4e-3         # 填入固定的 Weight Decay
FIXED_DROPOUT = 0.1      # 填入固定的 Dropout
FIXED_ATTN_DROP = 0.3    # 填入固定的 Attention Dropout

if "qm9" in dataset_name.lower():
    BATCH_SIZE = 64
else:
    BATCH_SIZE = 64

# ==========================================
# 4. 单个实验运行核心函数
# ==========================================
def run_experiment(gnn_arch_full, gpu_id):
    # --- A. 架构解析 (保持与原版绝对一致) ---
    if "+" in gnn_arch_full:
        local_gnn, global_tag = gnn_arch_full.split("+", 1)
        has_global = True
    else:
        local_gnn = gnn_arch_full
        global_tag = None
        has_global = False

    if local_gnn.startswith("SC-EGNN"):
        if local_gnn == "SC-EGNN":
            scegnn_engine = "EGNN"
        elif local_gnn == "SC-EGNN-r":
            scegnn_engine = "rEGNN"
        elif local_gnn == "SC-EGNN-cr":
            scegnn_engine = "crEGNN"
        else:
            raise ValueError(f"未知的 SC-EGNN 变体: {local_gnn}")
        layer_type = f"SCEGNN+{global_tag}" if has_global else "SCEGNN"
    else:
        layer_type = gnn_arch_full
        scegnn_engine = "rEGNN"  # 非 SC-EGNN 给个默认值即可

    node_encoder_name = "TypeDictNode+RWSE" if FIXED_USE_RWSE else "TypeDictNode"

    # 输出文件夹 (改为 Eval 目录，与 HPO 结果区分开)
    out_dir = f"{SEARCH_TARGET}/{gnn_arch_full}/"

    # --- B. 组装命令 ---
    cmd = [
        "python", "main.py",
        "--cfg", YAML_PATH,
        "--seed", str(FIXED_SEED),  
        "--accelerator", "0",
        "wandb.use", "False",
        "out_dir", out_dir,
        'dataset.format', f"PyG-{dataset_name}",
        "dataset.name", dataset_name,
        
        # 架构绑定
        "dataset.node_encoder_name", node_encoder_name,
        "dataset.radius", "4", # Unify the radius to r=5 or r=4
        "gt.layer_type", layer_type,             
        "gnn.layer_type", layer_type,             
        "gnn.egnn.r_cut", "4.0", 
        
        # 固定的属性设定
        "posenc_RWSE.enable", str(FIXED_USE_RWSE),
        "train.batch_size", str(BATCH_SIZE),
        "optim.base_lr", str(FIXED_LR),
        "optim.weight_decay", str(FIXED_WD),
        "gt.dropout", str(FIXED_DROPOUT),
        "gt.attn_dropout", str(FIXED_ATTN_DROP),
    ]

    print(f"\n[GPU {gpu_id}] ▶ 开始评测架构: {gnn_arch_full}")
    print(f"命令: {' '.join(cmd)}")
    
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id

    try:
        # 执行子进程
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        stdout_output = result.stdout

        # 正则表达式抓取 "Best so far" 的 MAE 结果
        matches = re.findall(r"train_mae:\s*([0-9.]+).*val_mae:\s*([0-9.]+)", stdout_output)

        if matches:
            final_train_mae = float(matches[-1][0])
            final_val_mae = float(matches[-1][1])
            gap = max(0, final_val_mae - final_train_mae)
            
            print(f"[GPU {gpu_id}] ✅ {gnn_arch_full} 运行完成 | Train MAE: {final_train_mae:.4f} | Val MAE: {final_val_mae:.4f} | Gap: {gap:.4f}")
            
            return {
                "Architecture": gnn_arch_full,
                "Train MAE": final_train_mae,
                "Val MAE": final_val_mae,
                "Gen Gap": gap
            }
        else:
            print(f"[GPU {gpu_id}] ❌ {gnn_arch_full} 抓取失败，未找到 'Best so far' 行。")
            # 你可以取消注释下一行来查看报错的末尾日志
            # print("\n".join(stdout_output.splitlines()[-10:]))
            return {"Architecture": gnn_arch_full, "Train MAE": None, "Val MAE": None, "Gen Gap": None}
            
    except Exception as e:
        print(f"[GPU {gpu_id}] ❌ {gnn_arch_full} 发生异常: {e}")
        return {"Architecture": gnn_arch_full, "Train MAE": None, "Val MAE": None, "Gen Gap": None}


# ==========================================
# 5. Worker 队列化分配包装器 (完美防撞车)
# ==========================================
def worker_wrapper(arch, gpu_queue):
    # 阻塞等待，直到从队列中成功领到一个空闲的 GPU ID
    gpu_id = gpu_queue.get()
    try:
        # 拿到对应的显卡后，开始跑实验
        return run_experiment(arch, gpu_id)
    finally:
        # 【极其重要】无论实验是成功还是报错异常，跑完务必将这张卡归还给队列，给下一个任务用
        gpu_queue.put(gpu_id)


if __name__ == "__main__":
    print("="*80)
    print(f"🚀 开始批量评测 {SEARCH_TARGET} 模型 | 数据集: {dataset_name}")
    print(f"📌 固定超参: LR={FIXED_LR}, WD={FIXED_WD}, Dropout={FIXED_DROPOUT}, AttnDrop={FIXED_ATTN_DROP}")
    print(f"📦 共计 {len(ARCH_CHOICES)} 个架构需要在 {NUM_GPUS} 张卡上运行...")
    print("="*80)

    # 1. 创建进程安全的队列，并将可用的显卡 ID (0 到 NUM_GPUS-1) 放进去
    manager = Manager()
    gpu_queue = manager.Queue()
    for i in range(NUM_GPUS):
        gpu_queue.put(str(i))

    # 2. 启动多卡并发执行任务 (进程数 = 显卡数，确保最大化利用)
    results = Parallel(n_jobs=NUM_GPUS)(
        delayed(worker_wrapper)(arch, gpu_queue) for arch in ARCH_CHOICES
    )

    # ==========================================
    # 6. 结果汇总与保存
    # ==========================================
    print("\n" + "="*80)
    print("🎯 评测完成！最终结果汇总：")
    print("="*80)
    
    # 转为 Pandas DataFrame 以便漂亮地展示
    df_results = pd.DataFrame(results)
    
    # 在控制台打印表格
    print(df_results.to_string(index=False))
    
    # 保存至 CSV 文件
    csv_filename = f"results_{dataset_name}_{SEARCH_TARGET}_eval.csv"
    df_results.to_csv(csv_filename, index=False)
    
    print("\n" + "="*80)
    print(f"💾 详细结果已保存至同级目录下的: {csv_filename}")
    print("="*80)
