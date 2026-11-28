# -*- coding: utf-8 -*-
import json
import numpy as np
from scipy.spatial.distance import jensenshannon
from collections import defaultdict

# =========================
# 1. 配置文件路径
# =========================

sample_json_path = "/home/yuanquan/critique_experiments/sample_1883.json"
annotate_json_path = "/home/yuanquan/critique_experiments/Intern_annotate_1883.json"

LABELS = ["happy", "sad", "neutral", "angry", "surprise", "disgust", "fear"]

# =========================
# 2. 读取数据
# =========================

print("Loading files...")
with open(sample_json_path, "r", encoding="utf-8") as f:
    sample_data = json.load(f)

with open(annotate_json_path, "r", encoding="utf-8") as f:
    annotate_data = json.load(f)

print(f"Sample file has {len(sample_data)} records.")
print(f"Annotate file has {len(annotate_data)} records.")

# 为了方便通过 index 匹配，将 annotate_data 转为字典
annotate_dict = {item["index"]: item for item in annotate_data}

# =========================
# 3. 计算指标
# =========================

correct_count = 0
clear_total_count = 0

jsd_list = []

# 用于计算 Macro-F1 的混淆矩阵
tp = defaultdict(int)
fp = defaultdict(int)
fn = defaultdict(int)

# 遍历 sample 数据进行匹配
for s_item in sample_data:
    idx = s_item.get("index")
    if idx not in annotate_dict:
        print(f"Warning: Index {idx} not found in annotate data. Skipping.")
        continue
    
    a_item = annotate_dict[idx]
    
    # ---------------------------
    # 1. 计算 JSD（所有数据）
    # ---------------------------
    s_dist = np.array(s_item.get("distribution", []), dtype=float)
    a_dist = np.array(a_item.get("distribution", []), dtype=float)
    
    if len(s_dist) == len(a_dist) == len(LABELS):
        # 归一化防御
        s_dist = s_dist / s_dist.sum()
        a_dist = a_dist / a_dist.sum()
        jsd_val = float(jensenshannon(s_dist, a_dist))
        jsd_list.append(jsd_val)

    # ---------------------------
    # 2. 计算准确率与 Macro-F1（仅明确标签数据）
    # ---------------------------
    gt_label = s_item.get("dominant_label")
    
    # 判断是否为明确硬标签（不为 0 且不为 "0" 字符串）
    if gt_label != 0 and str(gt_label) != "0":
        clear_total_count += 1
        
        # annotate 数据的预测标签 = 最大概率的类别
        a_dist_list = a_item.get("distribution", [])
        if len(a_dist_list) == len(LABELS):
            pred_label = LABELS[int(np.argmax(a_dist_list))]
            
            # 计算准确率
            if pred_label == gt_label:
                correct_count += 1
                tp[gt_label] += 1
            else:
                fp[pred_label] += 1
                fn[gt_label] += 1
        else:
            print(f"Warning: Invalid distribution format at index {idx}")

# =========================
# 4. 汇总与输出结果
# =========================

print("\n" + "=" * 50)
print("Evaluation Results")
print("=" * 50)

# 准确率结果
if clear_total_count > 0:
    accuracy = correct_count / clear_total_count
    print(f"Hard Label Accuracy (Clear Samples only):")
    print(f"Correct: {correct_count} / {clear_total_count}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Macro-F1 计算
    f1_scores = []
    for label in LABELS:
        precision = tp[label] / (tp[label] + fp[label]) if (tp[label] + fp[label]) > 0 else 0.0
        recall = tp[label] / (tp[label] + fn[label]) if (tp[label] + fn[label]) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
        
    macro_f1 = np.mean(f1_scores)
    print(f"Macro-F1: {macro_f1:.4f} ({macro_f1*100:.2f}%)")
else:
    print("No clear labels found to calculate accuracy or Macro-F1.")

# JSD 结果
if len(jsd_list) > 0:
    avg_jsd = np.mean(jsd_list)
    print(f"\nJSD Distance (All Samples):")
    print(f"Calculated on {len(jsd_list)} samples")
    print(f"Average JSD: {avg_jsd:.4f}")
else:
    print("\nNo valid distributions found to calculate JSD.")

print("=" * 50)