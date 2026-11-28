# -*- coding: utf-8 -*-
import json
import re
import numpy as np
import pandas as pd
from collections import defaultdict

# =========================
# 1. 配置路径
# =========================

json_path = "/home/yuanquan/critique_experiments/MAFW/qwen_annotate_MAFW.json"
xlsx_path = "/home/yuanquan/critique_experiments/MAFW/single-set.xlsx"

# MAFW 的 11 个类别（必须与 JSON 中 distribution 的顺序严格一致）
LABELS = [
    "anger", "disgust", "fear", "happiness", "neutral", 
    "sadness", "surprise", "contempt", "anxiety", "helplessness", "disappointment"
]

# =========================
# 2. 辅助函数
# =========================

def extract_video_name(name):
    
    if name is None:
        return None
    # 去掉扩展名
    name = str(name).split('.')[0]
    return name

def get_predicted_label(distribution):
    
    if not distribution or len(distribution) != len(LABELS):
        return None
    max_idx = int(np.argmax(distribution))
    return LABELS[max_idx]

# =========================
# 3. 读取人类标注表 (Excel)
# =========================

print(f"Loading {xlsx_path}...")
df_human = pd.read_excel(xlsx_path)

# 建立 video_name -> (true_label, single_label) 的映射
human_data_dict = {}

# 遍历表格，提取我们需要的信息
for _, row in df_human.iterrows():
    clip_name = row["clip"]
    video_name = extract_video_name(clip_name)
    
    if not video_name:
        continue
        
    # 表格中的 single_label 列是 1~11 的数字
    # 假设 1->anger, 2->disgust, ... 11->disappointment
    # (如果列名是 anger(1) 这种形式，就直接用数字索引，注意转成 0-10)
    single_label_val = row.get("single_label")
    
    if pd.isna(single_label_val):
        continue
        
    try:
        label_idx = int(single_label_val) - 1  # 转为 0~10 的索引
        if 0 <= label_idx < len(LABELS):
            human_data_dict[video_name] = LABELS[label_idx]
    except Exception:
        pass

print(f"Built human label mapping for {len(human_data_dict)} records.")

# =========================
# 4. 读取 JSON 并进行比对
# =========================

print(f"Loading {json_path}...")
with open(json_path, "r", encoding="utf-8") as f:
    json_data = json.load(f)

total_count = 0
correct_count = 0
missing_count = 0

# 用于计算 Macro-F1 的混淆矩阵
tp = defaultdict(int)
fp = defaultdict(int)
fn = defaultdict(int)

print("Evaluating metrics...")
for item in json_data:
    # 跳过标注失败的数据
    if item.get("status") != "success":
        continue
        
    video_name = item.get("video_name")
    video_name = extract_video_name(video_name)
    
    # 只有在 9172 条明确标签数据里存在的，我们才计算
    if video_name not in human_data_dict:
        continue
        
    true_label = human_data_dict[video_name]
    distribution = item.get("distribution")
    pred_label = get_predicted_label(distribution)
    
    if not pred_label:
        continue

    total_count += 1
    
    if pred_label == true_label:
        correct_count += 1
        tp[true_label] += 1
    else:
        fp[pred_label] += 1
        fn[true_label] += 1

# =========================
# 5. 计算并打印最终结果
# =========================

if total_count == 0:
    print("Error: 没有在 JSON 中找到匹配的明确标签数据！")
else:
    # 1. 计算 Accuracy
    overall_acc = correct_count / total_count * 100
    
    # 2. 计算 Macro-F1
    f1_scores = []
    for label in LABELS:
        precision = tp[label] / (tp[label] + fp[label]) if (tp[label] + fp[label]) > 0 else 0.0
        recall = tp[label] / (tp[label] + fn[label]) if (tp[label] + fn[label]) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
        
    macro_f1 = np.mean(f1_scores) * 100

    print("\n" + "=" * 60)
    print("MAFW 原始标注模型 (Qwen) 评估报告")
    print("=" * 60)
    print(f"参与评估的明确样本总数: {total_count} (预期为 9172)")
    print(f"预测正确总数: {correct_count}")
    print(f"总体硬标签准确率 (Overall Accuracy): {overall_acc:.2f}%")
    print(f"宏平均 F1 分数 (Macro-F1): {macro_f1:.2f}%")
    print("-" * 60)
    print("各个类别的详细指标:")
    print(f"{'类别':<16} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 60)
    
    for i, label in enumerate(LABELS):
        c_precision = (tp[label] / (tp[label] + fp[label]) * 100) if (tp[label] + fp[label]) > 0 else 0.0
        c_recall = (tp[label] / (tp[label] + fn[label]) * 100) if (tp[label] + fn[label]) > 0 else 0.0
        c_f1 = f1_scores[i] * 100
        
        print(f"{label:<16} | {c_precision:>6.2f}% | {c_recall:>6.2f}% | {c_f1:>6.2f}%")
            
    print("=" * 60)