# -*- coding: utf-8 -*-
import json
import os
import re
import pandas as pd

# =========================
# 1. 配置路径与权重
# =========================

BASE_DIR = "/home/yuanquan/critique_experiments/FERV39K/"
GLM_JSON = os.path.join(BASE_DIR, "glm_critique_FERV39K.json")
INTERN_JSON = os.path.join(BASE_DIR, "intern_critique_FERV39K.json")
OUTPUT_JSON = os.path.join(BASE_DIR, "critique_FERV39K_rank_fusion.json")

# 设定四个维度的权重（总和不一定为 1，计算时会自动归一化）
# 目前设定的逻辑是：Intern 稍强，硬标签比软标签稍重，你可以根据后续实验调整
WEIGHTS = {
    "glm_hard": 0.40,
    "glm_soft": 0.30,
    "intern_hard": 0.20,
    "intern_soft": 0.10
}

def extract_number(filename):
    m = re.search(r'(\d+)', str(filename))
    return int(m.group(1)) if m else float('inf')

def safe_float(x, default=0.5):
    try:
        return float(x)
    except Exception:
        return default

# =========================
# 2. 读取数据
# =========================

print("Loading JSON files...")
with open(GLM_JSON, "r", encoding="utf-8") as f:
    glm_data = json.load(f)
with open(INTERN_JSON, "r", encoding="utf-8") as f:
    intern_data = json.load(f)

glm_map = {str(item["video_path"]): item for item in glm_data if "video_path" in item}
intern_map = {str(item["video_path"]): item for item in intern_data if "video_path" in item}

common_names = set(glm_map.keys()).intersection(set(intern_map.keys()))
print(f"Found {len(common_names)} common videos.")

# =========================
# 3. 构建数据表并计算排名
# =========================

records = []
for name in common_names:
    g_item = glm_map[name]
    i_item = intern_map[name]
    
    records.append({
        "video_path": name,
        "dominant_label": i_item.get("dominant_label"),
        "distribution": i_item.get("distribution"),
        "glm_hard": safe_float(g_item.get("risk_hard")),
        "glm_soft": safe_float(g_item.get("risk_soft")),
        "intern_hard": safe_float(i_item.get("risk_hard")),
        "intern_soft": safe_float(i_item.get("risk_soft"))
    })

df = pd.DataFrame(records)

# 计算百分位排名（pct=True，表示把最高分排为 1.0，最低分排为 0.0）
for key in WEIGHTS.keys():
    df[f"rank_{key}"] = df[key].rank(pct=True)

# 加权融合排名
df['weighted_rank'] = 0
total_weight = sum(WEIGHTS.values())
for key, weight in WEIGHTS.items():
    df['weighted_rank'] += df[f"rank_{key}"] * weight
df['weighted_rank'] = df['weighted_rank'] / total_weight

# 将最终加权排名映射回 0~1 的风险分数
# weighted_rank 越高（越接近 1），说明风险越大
df['error_risk'] = df['weighted_rank']

# =========================
# 4. 排序并保存
# =========================

df = df.sort_values(by="video_path", key=lambda x: x.map(lambda y: extract_number(str(y))))
final_results = []
for i, row in df.iterrows():
    final_results.append({
        "index": len(final_results),
        "video_path": row["video_path"],
        "dominant_label": row["dominant_label"],
        "distribution": row["distribution"],
        "error_risk": round(row["error_risk"], 4)
    })

def save_results(results, output_path):
    lines = ["["]
    for i, r in enumerate(results):
        entry_lines = []
        entry_lines.append("  {")
        entry_lines.append(f'"index": {r.get("index")},')
        entry_lines.append(f'"video_path": {json.dumps(r.get("video_path"), ensure_ascii=False)},')
        entry_lines.append(f'"dominant_label": {json.dumps(r.get("dominant_label"), ensure_ascii=False)},')
        entry_lines.append(f'"distribution": {json.dumps(r.get("distribution"))},')
        entry_lines.append(f'"error_risk": {r.get("error_risk")}')
        entry_lines.append("  }" + ("," if i < len(results) - 1 else ""))
        lines.append("\n".join(entry_lines))
    lines.append("]")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

save_results(final_results, OUTPUT_JSON)
print(f"Fusion complete! Results saved to: {OUTPUT_JSON}")