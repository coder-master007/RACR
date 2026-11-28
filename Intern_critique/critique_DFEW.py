# -*- coding: utf-8 -*-
import torch
import numpy as np
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from decord import VideoReader, cpu
from transformers import AutoTokenizer, AutoModel
import os
import re
import json
import time
from tqdm import tqdm

# =========================
# 1. 配置
# =========================

MODEL_PATH = "/home/computer/yq/InternVL-main/InternVL3.5-8B"

# 输入：千问全量标注结果 JSON
ANNOTATION_JSON = "/home/computer/yq/LLM-annotation/Intern/Qwen_annotate_all.json"

# 视频文件夹根目录
VIDEO_FOLDER = "/home/computer/datasets/DFEW/Clip/original/data_part_1-11/"

# 输出：双视角批判结果 JSON
OUTPUT_JSON = "/home/computer/yq/LLM-annotation/Intern/critique_DFEW.json"

NUM_SEGMENTS = 4
INPUT_SIZE = 336
MAX_NUM = 1

LABELS = ["happy", "sad", "neutral", "angry", "surprise", "disgust", "fear"]

VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv'}

# =========================
# 2. 图像预处理
# =========================

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

# =========================
# 3. 视频加载
# =========================

def get_index(bound, fps, max_frame, first_idx=0, num_segments=32):
    if bound:
        start, end = bound[0], bound[1]
    else:
        start, end = -100000, 100000
    start_idx = max(first_idx, round(start * fps))
    end_idx = min(round(end * fps), max_frame)
    seg_size = float(end_idx - start_idx) / num_segments
    frame_indices = np.array([
        int(start_idx + (seg_size / 2) + np.round(seg_size * idx))
        for idx in range(num_segments)
    ])
    return frame_indices

def load_video(video_path, bound=None, input_size=224, max_num=1, num_segments=8):
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    max_frame = len(vr) - 1
    fps = float(vr.get_avg_fps())

    pixel_values_list, num_patches_list = [], []
    transform = build_transform(input_size=input_size)
    frame_indices = get_index(bound, fps, max_frame, first_idx=0, num_segments=num_segments)

    for frame_index in frame_indices:
        img = Image.fromarray(vr[frame_index].asnumpy()).convert('RGB')
        img = dynamic_preprocess(img, image_size=input_size, use_thumbnail=True, max_num=max_num)
        pixel_values = [transform(tile) for tile in img]
        pixel_values = torch.stack(pixel_values)
        num_patches_list.append(pixel_values.shape[0])
        pixel_values_list.append(pixel_values)

    pixel_values = torch.cat(pixel_values_list)
    return pixel_values, num_patches_list

# =========================
# 4. 加载模型
# =========================

print("Loading InternVL3.5-8B...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModel.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    device_map="auto",
    trust_remote_code=True,
    use_flash_attn=True
).eval()

print("Model loading complete!")

# =========================
# 5. 读取标注结果 + 匹配视频
# =========================

def extract_number(filename):
    m = re.search(r'(\d+)', str(filename))
    return int(m.group(1)) if m else float('inf')

def build_global_video_map(root_folder):
    video_map = {}
    for dirpath, _, filenames in os.walk(root_folder):
        for file in filenames:
            ext = os.path.splitext(file)[1].lower()
            if ext in VIDEO_EXTENSIONS:
                video_name = os.path.splitext(file)[0]
                video_map[video_name] = os.path.join(dirpath, file)
    return video_map

def get_dominant_label(distribution, labels):
    if distribution is None or len(distribution) != len(labels):
        return None
    max_idx = max(range(len(distribution)), key=lambda i: distribution[i])
    return labels[max_idx]

# =========================
# 6. 构造双视角批判提示词
# =========================

def build_critique_prompt(distribution, dominant_label):
    dist_str = ", ".join([f"{l}: {p:.2f}" for l, p in zip(LABELS, distribution)])

    prompt = (
        "You are a critical reviewer of dynamic facial expression annotation. "
        "A machine annotator has produced the following probability distribution over 7 expression categories "
        "for the given video, in this order: [happy, sad, neutral, angry, surprise, disgust, fear].\n\n"
        f"Annotated distribution: [{dist_str}]\n"
        f"The dominant expression (highest probability) is: {dominant_label}\n\n"
        "Your task is to watch the video and critically evaluate the annotation from TWO perspectives:\n"
        "1. Hard Label Critique: Is the dominant expression actually supported by the visual content? Could another category be a better fit?\n"
        "2. Soft Label Critique: Does the distribution correctly reflect the video? Is it over-concentrated, over-smoothed, or missing/over-emphasizing any present category?\n\n"
        "Then output two error risk scores (between 0 and 1, higher means worse):\n"
        "- risk_error_hard: risk that the dominant expression is wrong.\n"
        "- risk_error_soft: risk that the overall distribution is unreasonable.\n\n"
        "Think step-by-step. The required output format is: [reason][risk_error_hard][risk_error_soft]. "
        "The first bracket contains your reasoning, the second contains the hard label risk score, "
        "and the third contains the soft label risk score (e.g., [The video shows a happy expression but the distribution is too flat.][0.1][0.8]). "
        "Do not return any other text."
    )
    
    return prompt

# =========================
# 7. 单个视频批判
# =========================

def critique_single_video(video_path, distribution, dominant_label, tokenizer, model):
    try:
        pixel_values, num_patches_list = load_video(
            video_path,
            num_segments=NUM_SEGMENTS,
            max_num=MAX_NUM
        )
        pixel_values = pixel_values.to(torch.bfloat16).cuda()

        video_prefix = ''.join([f'Frame{i+1}: <image>\n' for i in range(len(num_patches_list))])
        question = video_prefix + build_critique_prompt(distribution, dominant_label)

        response, history = model.chat(
            tokenizer,
            pixel_values,
            question,
            generation_config={"max_new_tokens": 256, "do_sample": False},
            num_patches_list=num_patches_list,
            history=None,
            return_history=True
        )

        del pixel_values
        torch.cuda.empty_cache()

        return response.strip()

    except Exception as e:
        print(f"Critique failed: {str(e)}")
        torch.cuda.empty_cache()
        return None

# =========================
# 8. 解析双视角输出
# =========================

def parse_critique_output(text):
    if text is None:
        return None, None, None

    text = text.strip()
    bracket_blocks = re.findall(r'\[([^\[\]]*)\]', text)

    reason = None
    risk_hard = None
    risk_soft = None

    if len(bracket_blocks) >= 3:
        reason = "[" + bracket_blocks[0] + "]"
        risk_hard = parse_float(bracket_blocks[1].strip())
        risk_soft = parse_float(bracket_blocks[2].strip())

    # 回退逻辑
    if risk_hard is None or risk_soft is None:
        floats = re.findall(r'\b\d+\.\d+\b|\b\d+\b', text)
        if len(floats) >= 2:
            risk_hard = parse_float(floats[-2])
            risk_soft = parse_float(floats[-1])

    if reason is None:
        reason = re.sub(r'\[[^\[\]]*\]', '', text).strip()

    return reason, risk_hard, risk_soft

def parse_float(s):
    try:
        v = float(s)
        return max(0.0, min(1.0, v))
    except Exception:
        return None

# =========================
# 9. 保存结果
# =========================

def save_results(results, output_path):
    lines = ["["]
    for i, r in enumerate(results):
        risk_h = r.get("risk_hard")
        risk_s = r.get("risk_soft")
        
        if risk_h is not None: risk_h = round(float(risk_h), 2)
        if risk_s is not None: risk_s = round(float(risk_s), 2)

        entry_lines = []
        entry_lines.append("  {")
        entry_lines.append(f'"index": {r.get("index")},')
        entry_lines.append(f'"video_name": {json.dumps(r.get("video_name"), ensure_ascii=False)},')
        entry_lines.append(f'"dominant_label": {json.dumps(r.get("dominant_label"), ensure_ascii=False)},')
        entry_lines.append(f'"distribution": {json.dumps(r.get("distribution"))},')
        entry_lines.append(f'"raw_output": {json.dumps(r.get("raw_output"), ensure_ascii=False)},')
        entry_lines.append(f'"reason": {json.dumps(r.get("reason"), ensure_ascii=False)},')
        entry_lines.append(f'"risk_hard": {risk_h},')
        entry_lines.append(f'"risk_soft": {risk_s},')
        entry_lines.append(f'"status": {json.dumps(r.get("status"))},')
        entry_lines.append(f'"time_seconds": {r.get("time_seconds")}')
        entry_lines.append("  }" + ("," if i < len(results) - 1 else ""))
        lines.append("\n".join(entry_lines))
    lines.append("]")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# =========================
# 10. 主函数
# =========================

def main():
    print(f"Building global video map from {VIDEO_FOLDER}...")
    global_video_map = build_global_video_map(VIDEO_FOLDER)
    print(f"Found {len(global_video_map)} videos in dataset.")

    with open(ANNOTATION_JSON, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    print(f"Loaded {len(annotations)} annotations from {ANNOTATION_JSON}")

    annotations.sort(key=lambda x: extract_number(x.get("video_name", "")))

    results = []
    success_count = 0
    fail_count = 0

    processed_names = set()
    if os.path.exists(OUTPUT_JSON):
        try:
            with open(OUTPUT_JSON, 'r', encoding='utf-8') as f:
                existing_results = json.load(f)
            results = existing_results
            processed_names = {r.get("video_name", "") for r in results if r.get("status") == "success"}
            success_count = sum(1 for r in results if r.get("status") == "success")
            fail_count = sum(1 for r in results if r.get("status") == "failed")
            print(f"Resuming: {len(processed_names)} videos already successfully processed.")
        except Exception as e:
            print(f"Could not load existing results: {e}")

    for idx, ann in enumerate(tqdm(annotations, desc="critique")):
        video_name = ann.get("video_name")
        distribution = ann.get("distribution")

        if video_name is None or distribution is None:
            continue

        if video_name in processed_names:
            continue

        video_path = global_video_map.get(video_name)
        if video_path is None:
            tqdm.write(f"[{idx+1}] {video_name} video not found, skip.")
            fail_count += 1
            continue

        dominant_label = get_dominant_label(distribution, LABELS)
        if dominant_label is None:
            tqdm.write(f"[{idx+1}] {video_name} invalid distribution, skip.")
            fail_count += 1
            continue

        start_time = time.time()
        raw_output = critique_single_video(video_path, distribution, dominant_label, tokenizer, model)
        elapsed_time = time.time() - start_time

        reason, risk_hard, risk_soft = parse_critique_output(raw_output)

        if risk_hard is not None or risk_soft is not None:
            status = "success"
            success_count += 1
            r_h = risk_hard if risk_hard is not None else -1
            r_s = risk_soft if risk_soft is not None else -1
            tqdm.write(f"[{len(results)+1}] {video_name} dominant={dominant_label} hard={r_h:.2f} soft={r_s:.2f} ({elapsed_time:.1f}s)")
        else:
            status = "failed"
            fail_count += 1
            tqdm.write(f"[{len(results)+1}] {video_name} failed")

        result = {
            "index": len(results),
            "video_name": video_name,
            "dominant_label": dominant_label,
            "distribution": distribution,
            "raw_output": raw_output,
            "reason": reason,
            "risk_hard": risk_hard,
            "risk_soft": risk_soft,
            "status": status,
            "time_seconds": round(elapsed_time, 2)
        }
        results.append(result)

        if len(results) % 10 == 0 or idx == len(annotations) - 1:
            results.sort(key=lambda r: extract_number(r.get("video_name", "")))
            for i, r in enumerate(results):
                r["index"] = i
            save_results(results, OUTPUT_JSON)

        if len(results) % 5 == 0:
            torch.cuda.empty_cache()

    results.sort(key=lambda r: extract_number(r.get("video_name", "")))
    for i, r in enumerate(results):
        r["index"] = i
    save_results(results, OUTPUT_JSON)

    print("\n" + "=" * 50)
    print("Critique complete!")
    print(f"Success: {success_count} videos")
    print(f"Failure: {fail_count} videos")
    print(f"Results saved: {OUTPUT_JSON}")
    print("=" * 50)

# =========================
# 11. 运行
# =========================

if __name__ == "__main__":
    main()