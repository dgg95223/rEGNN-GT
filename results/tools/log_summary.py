import re
import ast
import os, glob, sys
import pandas as pd

gnn = sys.argv[1]

# ==========================================
# 1. 文件解析函数
# ==========================================
def parse_log_file(file_path):
    test_records = {}
    best_epoch = None

    test_pattern = re.compile(r"^val:\s*(\{.*\})")
    best_pattern = re.compile(r"Best so far:\s*epoch\s+(\d+)")

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()

                test_match = test_pattern.match(line)
                if test_match:
                    dict_str = test_match.group(1)
                    try:
                        metrics = ast.literal_eval(dict_str)
                        test_records[metrics['epoch']] = metrics
                    except Exception:
                        continue

                best_match = best_pattern.search(line)
                if best_match:
                    best_epoch = int(best_match.group(1))

        if best_epoch is not None and best_epoch in test_records:
            return test_records[best_epoch]
        else:
            return None

    except Exception as e:
        print(f"解析 {file_path} 时出错: {e}")
        return None

# ==========================================
# 2. 自动搜索与汇总主逻辑
# ==========================================
def main():
    search_pattern = os.path.join(gnn, "*", "*_*", "*", "logging.log")
    print(search_pattern)
    log_files = glob.glob(search_pattern, recursive=True)

    if not log_files:
        print(f"❌ 在 '{gnn}' 目录下及其子目录中未找到任何 '*/logging.log' 文件。")
        return

    print(f"🔍 自动扫描到 {len(log_files)} 个日志文件，开始解析...\n")

    seed_records = []

    for log_path in log_files:
        rel_path = os.path.relpath(log_path, gnn)
        parts = rel_path.split(os.sep)
        if len(parts) < 4:
            continue
        arch = parts[0]
        dataset_task = parts[1]
        seed = parts[2]

        if not seed.isdigit():
            continue

        metrics = parse_log_file(log_path)
        if metrics is None:
            continue

        record = {
            "Dataset_Task": dataset_task,
            "Model": arch,
            "Seed": int(seed),
            "Best Epoch": metrics.get('epoch'),
            "Overall MAE": metrics.get('mae'),
            "E_HOMO": metrics.get('mae_E_HOMO'),
            "E_LUMO": metrics.get('mae_E_LUMO'),
            "E_S1": metrics.get('mae_E_S1'),
            "E_T1": metrics.get('mae_E_T1'),
            "E_GS_tot": metrics.get('mae_E_GS_tot'),
            "E_S1_tot": metrics.get('mae_E_S1_tot'),
            "E_T1_tot": metrics.get('mae_E_T1_tot'),
        }
        seed_records.append(record)

    if not seed_records:
        print("⚠️ 没有成功解析出任何种子的测试结果。")
        return

    df = pd.DataFrame(seed_records)

    metric_cols = [
        "Best Epoch", "Overall MAE", "E_HOMO", "E_LUMO", "E_S1", "E_T1",
        "E_GS_tot", "E_S1_tot", "E_T1_tot"
    ]

    grouped = df.groupby(["Dataset_Task", "Model"])[metric_cols].agg(['mean', 'std'])

    summary_rows = []
    for (dataset, model), row in grouped.iterrows():
        summary = {
            "Dataset_Task": dataset,
            "Model": model,
        }
        for col in metric_cols:
            mean_val = row[(col, 'mean')]
            std_val = row[(col, 'std')]
            if pd.isna(mean_val):
                summary[col] = "No data"
            elif pd.isna(std_val):
                summary[col] = f"{mean_val:.4f}"
            else:
                summary[col] = f"{mean_val:.4f}±{std_val:.4f}"
        summary_rows.append(summary)

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(by=["Dataset_Task", "Model"]).reset_index(drop=True)

    print("="*140)
    print("🎯 多模型 Test 误差自动汇总表 (单位: eV, mean±std)")
    print("="*140)

    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 300)

    print(summary_df.to_string(index=False, na_rep="--"))

    out_csv = "summary_mean_std_results.csv"
    summary_df.to_csv(out_csv, index=False)
    print("\n" + "="*140)
    print(f"💾 汇总结果（mean±std）已保存至: {out_csv}")

    detail_csv = "seed_details.csv"
    df.to_csv(detail_csv, index=False)
    print(f"💾 各种子详细结果已保存至: {detail_csv}")

if __name__ == "__main__":
    main()
