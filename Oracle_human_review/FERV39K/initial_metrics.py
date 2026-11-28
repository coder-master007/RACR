# -*- coding: utf-8 -*-
import json
import os
import re
import numpy as np
from collections import defaultdict

# =========================
# 1. 配置路径
# =========================

json_path = "/home/yuanquan/critique_experiments/FERV39K/qwen_annotate_FERV39K.json"

# FERV39K 的真实类别列（与 JSON 里的 LABELS 小写形式对应）
VALID_CLASSES = ["happy", "sad", "neutral", "angry", "surprise", "disgust", "fear"]

# =========================
# 2. 辅助函数
# =========================

def get_true_label_from_path(video_path):
    
    if not video_path:
        return None
    
    parts = video_path.replace("\\", "/").split("/")
    
    if len(parts) >= 2:
        folder_name = parts[-2].lower()
        if folder_name in VALID_CLASSES:
            return folder_name
            
    for part in reversed(parts):
        part_lower = part.lower()
        if part_lower in VALID_CLASSES:
            return part_lower
            
    return None

def get_predicted_label(distribution):
    
    if not distribution or len(distribution) != len(VALID_CLASSES):
        return None
    
    max_idx = int(np.argmax(distribution))
    return VALID_CLASSES[max_idx]

# =========================
# 3. 读取数据并计算
# =========================

print(f"Loading {json_path}...")
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

total_count = 0
correct_count = 0
missing_path_count = 0
invalid_path_count = 0
invalid_dist_count = 0

# 用于记录每个类别的统计
class_total = {c: 0 for c in VALID_CLASSES}
class_correct = {c: 0 for c in VALID_CLASSES}

# 用于计算 Macro-F1 的混淆矩阵相关指标
tp = defaultdict(int)
fp = defaultdict(int)
fn = defaultdict(int)

print("Evaluating metrics...")
for item in data:
    if "status" in item and item["status"] != "success":
        continue
        
    video_path = item.get("video_path", "")
    distribution = item.get("distribution")
    
    if not video_path:
        missing_path_count += 1
        continue
        
    true_label = get_true_label_from_path(video_path)
    if not true_label:
        invalid_path_count += 1
        continue
        
    pred_label = get_predicted_label(distribution)
    if not pred_label:
        invalid_dist_count += 1
        continue
        
    # 统计总体
    total_count += 1
    class_total[true_label] += 1
    
    if pred_label == true_label:
        correct_count += 1
        class_correct[true_label] += 1
        tp[true_label] += 1
    else:
        fp[pred_label] += 1
        fn[true_label] += 1

# =========================
# 4. 计算指标并打印结果
# =========================

if total_count == 0:
    print("Error: 没有匹配到有效的数据！")
else:
    # 计算总体 Accuracy
    overall_acc = correct_count / total_count * 100
    
    # 计算 Macro-F1
    f1_scores = []
    for label in VALID_CLASSES:
        precision = tp[label] / (tp[label] + fp[label]) if (tp[label] + fp[label]) > 0 else 0.0
        recall = tp[label] / (tp[label] + fn[label]) if (tp[label] + fn[label]) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
        
    macro_f1 = np.mean(f1_scores) * 100
    
    print("\n" + "=" * 60)
    print("FERV39K 原始标注评估报告")
    print("=" * 60)
    print(f"有效样本总数: {total_count}")
    print(f"预测正确总数: {correct_count}")
    print(f"总体硬标签准确率 (Overall Accuracy): {overall_acc:.2f}%")
    print(f"宏平均 F1 分数 (Macro-F1): {macro_f1:.2f}%")
    print("-" * 60)
    print("各个类别的详细指标:")
    print(f"{'类别':<10} | {'准确率':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 60)
    
    for i, label in enumerate(VALID_CLASSES):
        c_total = class_total[label]
        c_correct = class_correct[label]
        c_acc = (c_correct / c_total * 100) if c_total > 0 else 0.0
        
        c_precision = (tp[label] / (tp[label] + fp[label]) * 100) if (tp[label] + fp[label]) > 0 else 0.0
        c_recall = (tp[label] / (tp[label] + fn[label]) * 100) if (tp[label] + fn[label]) > 0 else 0.0
        c_f1 = f1_scores[i] * 100
        
        print(f"{label:<10} | {c_acc:>6.2f}%    | {c_precision:>6.2f}%    | {c_recall:>6.2f}%    | {c_f1:>6.2f}%")
            
    print("=" * 60)
    
    if missing_path_count > 0 or invalid_path_count > 0 or invalid_dist_count > 0:
        print(f"警告: {missing_path_count} 条无路径, {invalid_path_count} 条路径无标签, {invalid_dist_count} 条无有效分布")