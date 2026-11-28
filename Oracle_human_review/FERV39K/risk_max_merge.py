# -*- coding: utf-8 -*-
import json
import os
import re

# =========================
# 1. 配置路径与权重
# =========================

BASE_DIR = "/home/yuanquan/critique_experiments/FERV39K/"
GLM_JSON = os.path.join(BASE_DIR, "glm_critique_FERV39K.json")
INTERN_JSON = os.path.join(BASE_DIR, "intern_critique_FERV39K.json")
OUTPUT_JSON = os.path.join(BASE_DIR, "critique_FERV39K_hierarchical.json")

# 融合系数（ALPHA 代表 Intern 的权重，1-ALPHA 代表 GLM 的权重）
ALPHA = 0.5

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

# 构建映射字典
glm_map = {str(item["video_path"]): item for item in glm_data if "video_path" in item}
intern_map = {str(item["video_path"]): item for item in intern_data if "video_path" in item}

common_names = set(glm_map.keys()).intersection(set(intern_map.keys()))
print(f"Found {len(common_names)} common videos.")

# =========================
# 3. 分层融合计算
# =========================

merged_results = []

for name in common_names:
    g_item = glm_map[name]
    i_item = intern_map[name]

    # 提取 4 个原始分数
    r_glm_hard = safe_float(g_item.get("risk_hard"))
    r_glm_soft = safe_float(g_item.get("risk_soft"))
    r_int_hard = safe_float(i_item.get("risk_hard"))
    r_int_soft = safe_float(i_item.get("risk_soft"))

    # 第一步：模型内部取最大值（该模型觉得最危险的程度）
    max_glm = max(r_glm_hard, r_glm_soft)
    max_intern = max(r_int_hard, r_int_soft)

    # 第二步：跨模型加权融合
    # 这里默认 Intern 权重为 ALPHA，GLM 权重为 (1 - ALPHA)
    final_risk = ALPHA * max_intern + (1 - ALPHA) * max_glm

    # 保留基础信息
    merged_results.append({
        "index": len(merged_results), # 临时 index，稍后重排
        "video_path": name,
        "dominant_label": i_item.get("dominant_label"),
        "distribution": i_item.get("distribution"),
        "error_risk": round(final_risk, 4) # 保留 4 位小数
    })

# =========================
# 4. 排序并保存
# =========================

merged_results.sort(key=lambda x: extract_number(x.get("video_path", "")))
for i, item in enumerate(merged_results):
    item["index"] = i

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

save_results(merged_results, OUTPUT_JSON)
print(f"Fusion complete! Results saved to: {OUTPUT_JSON}")