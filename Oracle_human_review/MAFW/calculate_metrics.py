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

# MAFW 的 11 个类别
LABELS = [
    "anger", "disgust", "fear", "happiness", "neutral", 
    "sadness", "surprise", "contempt", "anxiety", "helplessness", "disappointment"
]

# 输入的 JSON 文件路径和 Excel 表格路径
critique_json_path = "/home/yuanquan/critique_experiments/MAFW/critique_MAFW_hierarchical.json"
human_xlsx_path = "/home/yuanquan/critique_experiments/MAFW/single-set.xlsx"
output_json_path = "/home/yuanquan/critique_experiments/MAFW/eval_budget_MAFW.json"

# 固定人工预算为 20%
TARGET_BUDGET = 0.20
RANDOM_REPEATS = 10
BOOST_VALUE = 0.5  # 软标签重分配参数

# =========================
# 2. 辅助函数
# =========================

def extract_video_name(name):
    
    if name is None: return None
    return str(name).split('.')[0]

def jsd(p, q):
    p = np.array(p, dtype=float) + 1e-9
    q = np.array(q, dtype=float) + 1e-9
    p = p / p.sum()
    q = q / q.sum()
    return float(jensenshannon(p, q))

def get_dominant(distribution):
    if distribution is None or len(distribution) != len(LABELS): return None
    return LABELS[int(np.argmax(distribution))]

def apply_human_review(machine_dist, true_label, boost_value=BOOST_VALUE):
    if get_dominant(machine_dist) == true_label:
        return machine_dist
    
    dist = np.array(machine_dist, dtype=float)
    true_idx = LABELS.index(true_label)
    dist[true_idx] += boost_value
    dist = dist / dist.sum()
    return [round(x, 4) for x in dist.tolist()]

# =========================
# 3. 读取人类标注表并建立映射
# =========================

print(f"Loading human annotations from {human_xlsx_path}...")
df_human = pd.read_excel(human_xlsx_path)

human_label_dict = {}
for _, row in df_human.iterrows():
    video_name = extract_video_name(row.get("clip"))
    single_label_val = row.get("single_label")
    
    if not video_name or pd.isna(single_label_val):
        continue
        
    try:
        # single_label 是 1~11，转为 0~10 索引
        label_idx = int(single_label_val) - 1
        if 0 <= label_idx < len(LABELS):
            human_label_dict[video_name] = LABELS[label_idx]
    except Exception:
        pass

print(f"Built human label mapping for {len(human_label_dict)} records.")

# =========================
# 4. 读取批判结果并构造样本列表
# =========================

print(f"Loading {critique_json_path}...")
with open(critique_json_path, "r", encoding="utf-8") as f:
    critique_data = json.load(f)

all_samples = []
missing_count = 0

for item in critique_data:
    
    video_name = extract_video_name(item.get("video_name"))
    machine_dist = item.get("distribution")
    error_risk = item.get("risk_hard", 0.5)
    
    # 只有在 9172 条明确标签数据里存在的，才计算
    if video_name not in human_label_dict:
        missing_count += 1
        continue
        
    human_label = human_label_dict[video_name]
    if not machine_dist or len(machine_dist) != len(LABELS):
        missing_count += 1
        continue

    # 构造 One-hot 的人类分布
    human_dist = [0.0] * len(LABELS)
    human_dist[LABELS.index(human_label)] = 1.0

    all_samples.append({
        "video_name": video_name,
        "machine_distribution": machine_dist,
        "machine_label": get_dominant(machine_dist),
        "human_distribution": human_dist,
        "human_label": human_label,
        "error_risk": float(error_risk)
    })

print(f"Valid samples: {len(all_samples)}, Missing/Invalid: {missing_count}")

# 按风险分数从高到低排序
samples_sorted = sorted(all_samples, key=lambda x: x["error_risk"], reverse=True)

# =========================
# 5. 各项指标评估函数
# =========================

def evaluate_acc(samples, budget, mode="act", seed=42):
    N = len(samples)
    num_review = int(round(N * budget))
    
    if mode == "random":
        rng = np.random.default_rng(seed)
        review_indices = set(rng.choice(N, size=num_review, replace=False).tolist())
    else:
        review_indices = set(range(num_review))

    corrected_labels = []
    for i, s in enumerate(samples):
        if i in review_indices:
            corrected_labels.append(s["human_label"])
        else:
            corrected_labels.append(s["machine_label"])

    accs = [int(corrected_labels[i] == samples[i]["human_label"]) for i in range(N)]
    return float(np.mean(accs))

def evaluate_macro_f1(samples, budget, mode="act", seed=42):
    N = len(samples)
    num_review = int(round(N * budget))
    
    if mode == "random":
        rng = np.random.default_rng(seed)
        review_indices = set(rng.choice(N, size=num_review, replace=False).tolist())
    else:
        review_indices = set(range(num_review))

    final_labels = []
    for i, s in enumerate(samples):
        if i in review_indices:
            final_labels.append(s["human_label"])
        else:
            final_labels.append(s["machine_label"])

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
        
    return float(np.mean(f1_scores))

def evaluate_precision_recall_at_b(samples, budget, mode="act", seed=42):
    N = len(samples)
    num_review = int(round(N * budget))
    
    if mode == "random":
        rng = np.random.default_rng(seed)
        review_indices = set(rng.choice(N, size=num_review, replace=False).tolist())
    else:
        review_indices = set(range(num_review))

    total_real_errors = sum(1 for s in samples if s["machine_label"] != s["human_label"])
    errors_in_top_b = sum(1 for i in review_indices if samples[i]["machine_label"] != samples[i]["human_label"])
    
    precision_at_b = errors_in_top_b / num_review if num_review > 0 else 0.0
    recall_at_b = errors_in_top_b / total_real_errors if total_real_errors > 0 else 0.0
    
    return float(precision_at_b), float(recall_at_b)

def evaluate_jsd(samples, budget, mode="act", seed=42):
    N = len(samples)
    num_review = int(round(N * budget))
    
    if mode == "random":
        rng = np.random.default_rng(seed)
        review_indices = set(rng.choice(N, size=num_review, replace=False).tolist())
    else:
        review_indices = set(range(num_review))

    corrected_dists = []
    for i, s in enumerate(samples):
        if i in review_indices:
            corrected_dists.append(apply_human_review(s["machine_distribution"], s["human_label"]))
        else:
            corrected_dists.append(s["machine_distribution"])

    jsds = [jsd(corrected_dists[i], samples[i]["human_distribution"]) for i in range(N)]
    return float(np.mean(jsds))

def avg_metric(metric_func, samples, budget, repeats=RANDOM_REPEATS, has_two_outputs=False):
    vals = [metric_func(samples, budget, mode="random", seed=s) for s in range(repeats)]
    if has_two_outputs:
        p_list, r_list = zip(*vals)
        return float(np.mean(p_list)), float(np.mean(r_list))
    return float(np.mean(vals))

# =========================
# 6. 在固定预算下评估
# =========================

print(f"\nEvaluating at Fixed Budget = {TARGET_BUDGET*100:.0f}% (N={len(all_samples)})")

# ACT
act_acc = evaluate_acc(samples_sorted, TARGET_BUDGET, mode="act")
act_f1 = evaluate_macro_f1(samples_sorted, TARGET_BUDGET, mode="act")
act_p_at_b, act_r_at_b = evaluate_precision_recall_at_b(samples_sorted, TARGET_BUDGET, mode="act")
act_jsd = evaluate_jsd(samples_sorted, TARGET_BUDGET, mode="act")

# Random
rand_acc = avg_metric(evaluate_acc, samples_sorted, TARGET_BUDGET)
rand_f1 = avg_metric(evaluate_macro_f1, samples_sorted, TARGET_BUDGET)
rand_p_at_b, rand_r_at_b = avg_metric(evaluate_precision_recall_at_b, samples_sorted, TARGET_BUDGET, has_two_outputs=True)
rand_jsd = avg_metric(evaluate_jsd, samples_sorted, TARGET_BUDGET)

# =========================
# 7. 打印最终结果
# =========================

print("\n" + "=" * 60)
print(f"Evaluation Results (MAFW) at {TARGET_BUDGET*100:.0f}% Budget")
print("=" * 60)
print(f"{'Metric':<20} | {'ACT':<12} | {'Random':<12}")
print("-" * 60)
print(f"{'Accuracy':<20} | {act_acc:.4f} | {rand_acc:.4f}")
print(f"{'Macro-F1':<20} | {act_f1:.4f} | {rand_f1:.4f}")
print(f"{'Precision@B':<20} | {act_p_at_b:.4f} | {rand_p_at_b:.4f}")
print(f"{'Recall@B':<20} | {act_r_at_b:.4f} | {rand_r_at_b:.4f}")
print(f"{'JSD':<20} | {act_jsd:.4f} | {rand_jsd:.4f}")
print("=" * 60)

# =========================
# 8. 保存结果
# =========================

output = {
    "statistics": {
        "target_budget": TARGET_BUDGET,
        "total_valid_samples": len(all_samples),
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