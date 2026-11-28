# -*- coding: utf-8 -*-
import json
import re
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from collections import defaultdict

# =========================
# 1. 配置
# =========================

LABELS = ["happy", "sad", "neutral", "angry", "surprise", "disgust", "fear"]

critique_json_path = "/home/yuanquan/critique_experiments/critique_1883_no_reason.json"
human_xlsx_path = "/home/yuanquan/critique_experiments/annotation.xlsx"
output_json_path = "/home/yuanquan/critique_experiments/eval_budget.json"

# 固定人工预算为 20%
TARGET_BUDGET = 0.20

# 随机抽样重复次数
RANDOM_REPEATS = 10

# =========================
# 2. 读取批判结果
# =========================

with open(critique_json_path, "r", encoding="utf-8") as f:
    critique_data = json.load(f)

print(f"Loaded {len(critique_data)} critique records.")

# =========================
# 3. 读取人类标注表
# =========================

df = pd.read_excel(human_xlsx_path)
print(f"Loaded human annotation table: {df.shape}")

human_dist_dict = {}
human_label_dict = {}
human_label_col_dict = {}

for _, row in df.iterrows():
    order = int(row["order"])
    counts = [float(row[l]) for l in LABELS]
    total = sum(counts)
    if total <= 0:
        continue
    dist = [c / total for c in counts]
    human_dist_dict[order] = dist
    human_label_dict[order] = LABELS[int(np.argmax(dist))]
    
    label_val = int(row["label"]) if "label" in df.columns else 0
    human_label_col_dict[order] = label_val

print(f"Built human distribution for {len(human_dist_dict)} orders.")

# =========================
# 4. 辅助函数
# =========================

def extract_order(video_name):
    if video_name is None:
        return None
    m = re.search(r'(\d+)', str(video_name))
    return int(m.group(1)) if m else None

def jsd(p, q):
    p = np.array(p, dtype=float) + 1e-9
    q = np.array(q, dtype=float) + 1e-9
    p = p / p.sum()
    q = q / q.sum()
    return float(jensenshannon(p, q))

def get_dominant(distribution):
    if distribution is None or len(distribution) != len(LABELS):
        return None
    return LABELS[int(np.argmax(distribution))]

# =========================
# 5. 构造样本列表
# =========================

all_samples = []       # 用于 JSD 计算（全量）
clear_samples = []     # 用于 Acc、F1、P@B、R@B 计算（仅明确硬标签）
missing_count = 0      
ambiguous_count = 0    

for item in critique_data:
    video_name = item.get("video_name")
    order = extract_order(video_name)
    
    if order is None or order not in human_dist_dict:
        missing_count += 1
        continue

    machine_dist = item.get("distribution")
    if machine_dist is None or len(machine_dist) != len(LABELS):
        missing_count += 1
        continue

    label_val = human_label_col_dict.get(order, 0)
    machine_label = get_dominant(machine_dist)
    human_dist = human_dist_dict[order]
    human_label = human_label_dict[order]
    error_risk = item.get("risk_soft", 0.5)

    sample_data = {
        "video_name": video_name,
        "order": order,
        "machine_distribution": machine_dist,
        "machine_label": machine_label,
        "human_distribution": human_dist,
        "human_label": human_label,
        "error_risk": float(error_risk),
        "is_clear": (label_val != 0)
    }

    all_samples.append(sample_data)
    if label_val != 0:
        clear_samples.append(sample_data)
    else:
        ambiguous_count += 1

print("\n" + "=" * 60)
print("Data Filtering Statistics:")
print(f"Total critique records: {len(critique_data)}")
print(f"Missing/Invalid records: {missing_count}")
print(f"All valid samples (for JSD): {len(all_samples)}")
print(f"Clear samples (for Acc/F1/P/R): {len(clear_samples)} (Ambiguous skipped: {ambiguous_count})")
print("=" * 60 + "\n")

if len(all_samples) == 0 or len(clear_samples) == 0:
    print("Error: Not enough samples for evaluation. Exiting.")
    exit()

# 分别排序（按风险分数从高到低）
samples_sorted_all = sorted(all_samples, key=lambda x: x["error_risk"], reverse=True)
samples_sorted_clear = sorted(clear_samples, key=lambda x: x["error_risk"], reverse=True)

# =========================
# 6. 评估函数 (针对任意预算)
# =========================

def evaluate_metrics(samples, budget, mode="act", seed=42):
    
    N = len(samples)
    num_review = int(round(N * budget))
    num_review = max(0, min(num_review, N))

    if mode == "random":
        rng = np.random.default_rng(seed)
        review_indices = set(rng.choice(N, size=num_review, replace=False).tolist())
    else:
        review_indices = set(range(num_review))

    # 获取最终经过复核（或未复核）的标签
    final_labels = []
    for i, s in enumerate(samples):
        if i in review_indices:
            final_labels.append(s["human_label"])
        else:
            final_labels.append(s["machine_label"])

    # --- 1. 计算 Accuracy ---
    accs = [int(final_labels[i] == samples[i]["human_label"]) for i in range(N)]
    accuracy = float(np.mean(accs))

    # --- 2. 计算 Macro-F1 ---
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    for i, s in enumerate(samples):
        true_label = s["human_label"]
        pred_label = final_labels[i]
        if pred_label == true_label:
            tp[true_label] += 1
        else:
            fp[pred_label] += 1
            fn[true_label] += 1

    f1_scores = []
    for label in LABELS:
        precision = tp[label] / (tp[label] + fp[label]) if (tp[label] + fp[label]) > 0 else 0.0
        recall = tp[label] / (tp[label] + fn[label]) if (tp[label] + fn[label]) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
    macro_f1 = float(np.mean(f1_scores))

    # --- 3. 计算 Precision@B 和 Recall@B ---
    # 整体真实的错误总数
    total_real_errors = sum(1 for s in samples if s["machine_label"] != s["human_label"])
    # Top-B 中抓出的真实错误数
    errors_in_top_b = sum(1 for i in review_indices if samples[i]["machine_label"] != samples[i]["human_label"])
    
    precision_at_b = float(errors_in_top_b / num_review) if num_review > 0 else 0.0
    recall_at_b = float(errors_in_top_b / total_real_errors) if total_real_errors > 0 else 0.0

    return accuracy, macro_f1, precision_at_b, recall_at_b


def evaluate_jsd(samples, budget, mode="act", seed=42):
    
    N = len(samples)
    num_review = int(round(N * budget))
    num_review = max(0, min(num_review, N))

    if mode == "random":
        rng = np.random.default_rng(seed)
        review_indices = set(rng.choice(N, size=num_review, replace=False).tolist())
    else:
        review_indices = set(range(num_review))

    corrected_dists = []
    for i, s in enumerate(samples):
        if i in review_indices:
            corrected_dists.append(s["human_distribution"])
        else:
            corrected_dists.append(s["machine_distribution"])

    jsds = [jsd(corrected_dists[i], samples[i]["human_distribution"]) for i in range(N)]
    return float(np.mean(jsds))

# =========================
# 7. 在固定预算下评估
# =========================

print(f"Evaluating at Fixed Budget = {TARGET_BUDGET*100:.0f}%\n")

# 1. 计算 ACT 条件下的指标
act_acc, act_f1, act_p_at_b, act_r_at_b = evaluate_metrics(samples_sorted_clear, TARGET_BUDGET, mode="act")
act_jsd = evaluate_jsd(samples_sorted_all, TARGET_BUDGET, mode="act")

# 2. 计算 Random 条件下的指标（多次重复取均值）
rand_metrics = [evaluate_metrics(samples_sorted_clear, TARGET_BUDGET, mode="random", seed=s) for s in range(RANDOM_REPEATS)]
rand_jsds = [evaluate_jsd(samples_sorted_all, TARGET_BUDGET, mode="random", seed=s) for s in range(RANDOM_REPEATS)]

rand_acc = float(np.mean([m[0] for m in rand_metrics]))
rand_f1 = float(np.mean([m[1] for m in rand_metrics]))
rand_p_at_b = float(np.mean([m[2] for m in rand_metrics]))
rand_r_at_b = float(np.mean([m[3] for m in rand_metrics]))
rand_jsd = float(np.mean(rand_jsds))

# =========================
# 8. 打印最终结果
# =========================

print("=" * 60)
print(f"Evaluation Results at {TARGET_BUDGET*100:.0f}% Budget")
print("=" * 60)
print(f"{'Metric':<20} | {'ACT':<12} | {'Random':<12}")
print("-" * 60)
print(f"{'Accuracy':<20} | {act_acc:.4f} | {rand_acc:.4f}")
print(f"{'Macro-F1':<20} | {act_f1:.4f} | {rand_f1:.4f}")
print(f"{'Precision@B':<20} | {act_p_at_b:.4f} | {rand_p_at_b:.4f}")
print(f"{'Recall@B':<20} | {act_r_at_b:.4f} | {rand_r_at_b:.4f}")
print(f"{'JSD (All Data)':<20} | {act_jsd:.4f} | {rand_jsd:.4f}")
print("=" * 60)

# =========================
# 9. 保存结果
# =========================

output = {
    "statistics": {
        "target_budget": TARGET_BUDGET,
        "total_critique": len(critique_data),
        "missing_invalid": missing_count,
        "all_valid_samples": len(all_samples),
        "clear_samples": len(clear_samples),
        "ambiguous_samples": ambiguous_count
    },
    "results": {
        "act": {
            "accuracy": act_acc,
            "macro_f1": act_f1,
            "precision_at_b": act_p_at_b,
            "recall_at_b": act_r_at_b,
            "avg_jsd": act_jsd
        },
        "random": {
            "accuracy": rand_acc,
            "macro_f1": rand_f1,
            "precision_at_b": rand_p_at_b,
            "recall_at_b": rand_r_at_b,
            "avg_jsd": rand_jsd
        }
    }
}

with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print(f"\nResults saved to {output_json_path}")