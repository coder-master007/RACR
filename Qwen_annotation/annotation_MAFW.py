# -*- coding: utf-8 -*-
import torch
import os
os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"
import json
import re
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
import time

# =========================
# 1. 配置参数
# =========================

# 【修改点 1】：将提示词更新为 11 类表情，并明确要求输出 11 个整数
prompt_text = (
    "You are an annotator of dynamic facial expression. "
    "Please analyze the expression of the people in the video. "
    "Think step-by-step and provide your reasoning. "
    "Then output 11 integer weights (each between 0 and 10) representing the relative likelihood "
    "of each expression category in this exact order: "
    "[anger, disgust, fear, happiness, neutral, sadness, surprise, contempt, anxiety, helplessness, disappointment]. "
    "A higher weight means the expression is more likely to be the dominant expression in the video. "
    "Example of the required output format is: [reasoning][1, 1, 2, 6, 0, 0, 0, 1, 2, 3, 1]. "
    "The first bracket contains your step-by-step reasoning, "
    "and the second bracket contains exactly 11 integers separated by commas. "
    "Do not return any other text."
)

# 【修改点 2】：将类别列表更新为 11 类
LABELS = [
    "anger", "disgust", "fear", "happiness", "neutral", 
    "sadness", "surprise", "contempt", "anxiety", "helplessness", "disappointment"
]

model_name = "/home/computer/yq/Qwen3-VL/Qwen3-VL-4B-Instruct/"

# 数据集根目录（MAFW 数据集）
DATASET_ROOT = "/data/datasets/MAFW/data/clips/"

# 输出 JSON
output_json_path = "/home/computer/yq/LLM-annotation/Qwen/annotate_MAFW.json"

VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv'}

# =========================
# 2. 加载模型
# =========================

print("Loading models...")

model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="cuda:0",
    attn_implementation="eager",
    trust_remote_code=True
)

processor = AutoProcessor.from_pretrained(
    model_name,
    trust_remote_code=True
)

print("Loading models complete!")

# =========================
# 3. 辅助函数
# =========================

def get_all_video_files(root_folder):
    
    video_files = []
    
    if not os.path.isdir(root_folder):
        return video_files

    for file in os.listdir(root_folder):
        file_path = os.path.join(root_folder, file)
        if os.path.isfile(file_path):
            ext = os.path.splitext(file)[1].lower()
            if ext in VIDEO_EXTENSIONS:
                video_name = os.path.splitext(file)[0]
                video_files.append((video_name, file_path))
                
    # 提取纯数字名称进行数值排序（例如 2, 10, 100 排序为 2, 10, 100）
    def sort_key(item):
        name = item[0]
        try:
            return (0, int(name))
        except ValueError:
            return (1, name)
            
    video_files.sort(key=sort_key)
    return video_files

def extract_number(filename):
    m = re.search(r'(\d+)', str(filename))
    return int(m.group(1)) if m else float('inf')

# =========================
# 4. 解析 + 归一化
# =========================

def parse_reasoning_and_weights(text, num_labels=11): # 【修改点 3】：默认解析 11 个
    if text is None:
        return None, None
    text = text.strip()
    bracket_blocks = re.findall(r'\[([^\[\]]*)\]', text)

    reasoning = None
    weights = None

    if len(bracket_blocks) >= 2:
        weights_str = bracket_blocks[-1]
        reasoning = "[" + bracket_blocks[0] + "]"
        weights = parse_weight_string(weights_str, num_labels)

    if weights is None:
        ints = re.findall(r'\b\d+\b', text)
        if len(ints) >= num_labels:
            weights = [int(x) for x in ints[-num_labels:]]

    if reasoning is None:
        reasoning = re.sub(r'\[[^\[\]]*\]\s*$', '', text).strip()

    return reasoning, weights

def parse_weight_string(s, num_labels=11): # 【修改点 4】：匹配 11 个
    try:
        parts = [p.strip() for p in s.split(',') if p.strip() != '']
        values = [int(float(p)) for p in parts]
        if len(values) == num_labels:
            return values
    except Exception:
        pass
    return None

def normalize_weights(weights):
    weights = [max(0, int(w)) for w in weights]
    total = sum(weights)
    if total <= 0:
        return None
    return [w / total for w in weights]

def enforce_sum_one(dist, decimals=4):
    if dist is None or len(dist) == 0:
        return None

    dist = [max(0.0, float(x)) for x in dist]
    total = sum(dist)
    if total <= 0:
        return None

    dist = [x / total for x in dist]
    dist = [round(x, decimals) for x in dist]

    current_sum = sum(dist)
    for i in range(len(dist) - 1, -1, -1):
        if dist[i] > 0:
            dist[i] = round(dist[i] + (1.0 - current_sum), decimals)
            break

    current_sum = sum(dist)
    if abs(current_sum - 1.0) > 1e-9:
        for i in range(len(dist) - 1, -1, -1):
            if dist[i] > 0:
                dist[i] = round(dist[i] + (1.0 - current_sum), decimals)
                break

    return dist

# =========================
# 5. 单个视频标注
# =========================

def annotate_single_video(video_path, processor, model):
    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_path,
                        "max_pixels": 128 * 28 * 28,
                        "nframes": 8,
                    },
                    {
                        "type": "text",
                        "text": prompt_text
                    }
                ]
            }
        ]

        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages,
            return_video_kwargs=True
        )

        if 'fps' in video_kwargs and isinstance(video_kwargs['fps'], list):
            del video_kwargs['fps']

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **video_kwargs
        )

        inputs = inputs.to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=256
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        # 【修改点 5】：用 len(LABELS) 保证一定解析出 11 个结果
        reasoning, weights = parse_reasoning_and_weights(output_text, num_labels=len(LABELS))
        distribution = normalize_weights(weights) if weights is not None else None
        distribution = enforce_sum_one(distribution, decimals=4) if distribution is not None else None

        del inputs, generated_ids, image_inputs, video_inputs
        torch.cuda.empty_cache()

        return {
            "raw_output": output_text,
            "reasoning": reasoning,
            "weights": weights,
            "distribution": distribution,
        }

    except Exception as e:
        print(f"Annotation failed: {str(e)}")
        torch.cuda.empty_cache()
        return None

# =========================
# 6. 保存结果（水平排列 + 严格和为 1）
# =========================

def save_results(results, output_path):
    lines = ["["]
    for i, r in enumerate(results):
        dist = r.get("distribution")
        if dist is not None:
            dist = enforce_sum_one(dist, decimals=4)
        else:
            dist = None

        entry_lines = []
        entry_lines.append("  {")
        entry_lines.append(f'"index": {r.get("index")},')
        entry_lines.append(f'"video_name": {json.dumps(r.get("video_name"), ensure_ascii=False)},')
        entry_lines.append(f'"raw_output": {json.dumps(r.get("raw_output"), ensure_ascii=False)},')
        entry_lines.append(f'"reasoning": {json.dumps(r.get("reasoning"), ensure_ascii=False)},')
        entry_lines.append(f'"weights": {json.dumps(r.get("weights"))},')
        entry_lines.append(f'"distribution": {json.dumps(dist)},')
        entry_lines.append(f'"labels": {json.dumps(r.get("labels"), ensure_ascii=False)},')
        entry_lines.append(f'"status": {json.dumps(r.get("status"))},')
        entry_lines.append(f'"time_seconds": {r.get("time_seconds")}')
        entry_lines.append("  }" + ("," if i < len(results) - 1 else ""))
        lines.append("\n".join(entry_lines))
    lines.append("]")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# =========================
# 7. 主函数
# =========================

def main():
    # 1. 扫描所有视频文件
    print(f"Scanning videos in {DATASET_ROOT}...")
    all_videos = get_all_video_files(DATASET_ROOT)
    
    if not all_videos:
        print(f"Error! No videos found in {DATASET_ROOT}")
        return

    print(f"Found {len(all_videos)} videos in total")
    print(f"Output: {output_json_path}")
    print("\nBegin annotating...\n")

    results = []
    success_count = 0
    fail_count = 0

    # 断点续跑：用 video_path 作为唯一标识（防止不同文件夹下视频同名）
    processed_paths = set()
    if os.path.exists(output_json_path):
        try:
            with open(output_json_path, 'r', encoding='utf-8') as f:
                existing_results = json.load(f)
            for r in existing_results:
                processed_paths.add(r.get("video_path", ""))
            results = existing_results
            success_count = sum(1 for r in results if r.get("status") == "success")
            fail_count = sum(1 for r in results if r.get("status") == "failed")
            print(f"Resuming: {len(processed_paths)} videos already processed")
        except Exception as e:
            print(f"Could not load existing results: {e}")

    for idx, (video_name, video_path) in enumerate(tqdm(all_videos, desc="process")):
        if video_path in processed_paths:
            continue

        start_time = time.time()
        annotation = annotate_single_video(video_path, processor, model)
        elapsed_time = time.time() - start_time

        if annotation is not None and annotation["distribution"] is not None:
            status = "success"
            success_count += 1
            tqdm.write(f"[{len(results)+1}] {video_name} complete ({elapsed_time:.1f}s)")
        else:
            status = "failed"
            fail_count += 1
            tqdm.write(f"[{len(results)+1}] {video_name} failed")

        result = {
            "index": len(results),
            "video_name": video_name,
            "raw_output": annotation["raw_output"] if annotation else None,
            "reasoning": annotation["reasoning"] if annotation else None,
            "weights": annotation["weights"] if annotation else None,
            "distribution": annotation["distribution"] if annotation else None,
            "labels": LABELS,          # 这里会保存 11 个类别
            "status": status,
            "time_seconds": round(elapsed_time, 2)
        }
        results.append(result)

        # 保存
        save_results(results, output_json_path)

        if len(results) % 5 == 0:
            torch.cuda.empty_cache()

    print("\n" + "=" * 50)
    print("Annotation complete!")
    print(f"Success: {success_count} videos")
    print(f"Failure: {fail_count} videos")
    print(f"Results saved: {output_json_path}")
    print("=" * 50)

# =========================
# 8. 运行
# =========================

if __name__ == "__main__":
    main()