# -*- coding: utf-8 -*-
import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"

import re
import gc
import json
import time
import numpy as np
import torch
from PIL import Image
import decord
from tqdm import tqdm
from modelscope import AutoProcessor, Glm4vForConditionalGeneration

# =========================
# 1. 配置参数
# =========================

MODEL_PATH = "/home/yuanquan/GLM-V-main/GLM-46V-Flash/"

# 输入：标注结果 JSON（含 distribution）
ANNOTATION_JSON = "/home/yuanquan/LLM-annotation/Qwen_annotate_2000.json"

# 视频文件夹根目录
VIDEO_DIR = "/home/yuanquan/DFEW_videos/"

# 输出：双视角批判结果 JSON
OUTPUT_JSON_PATH = "/home/yuanquan/LLM-annotation/critique_2000_two_perspectives.json"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}

# --- 参数 ---
NUM_FRAMES = 8          
RESIZE = (224, 224)     
MAX_NEW_TOKENS = 256    

LABELS = ["happy", "sad", "neutral", "angry", "surprise", "disgust", "fear"]

# =========================
# 2. 加载模型
# =========================

print("Loading models...")

processor = AutoProcessor.from_pretrained(MODEL_PATH)

model = Glm4vForConditionalGeneration.from_pretrained(
    pretrained_model_name_or_path=MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto",
    max_memory={0: "18GiB", 1: "20GiB"},
    low_cpu_mem_usage=True,
    attn_implementation="sdpa",
)

print("Loading models complete!")
print("hf_device_map:", model.hf_device_map)

# ------------------------------------------------------------------
# 修正 CPU 上的关键小模块
# ------------------------------------------------------------------
visual_device = next(model.model.visual.parameters()).device
embed_device = model.model.language_model.embed_tokens.weight.device
print(f"visual_device: {visual_device}, embed_device: {embed_device}")

lm_main_device = embed_device
if embed_device.type == "cpu":
    for p in model.model.language_model.parameters():
        if p.device.type == "cuda":
            lm_main_device = p.device
            break
    print(f"moving embed_tokens from {embed_device} to {lm_main_device}")
    model.model.language_model.embed_tokens = (
        model.model.language_model.embed_tokens.to(lm_main_device)
    )
    embed_device = model.model.language_model.embed_tokens.weight.device

try:
    rotary_inv_freq = model.model.language_model.rotary_emb.inv_freq
    if rotary_inv_freq.device.type == "cpu":
        print(f"moving rotary_emb.inv_freq to {lm_main_device}")
        model.model.language_model.rotary_emb.inv_freq = (
            rotary_inv_freq.to(lm_main_device)
        )
except AttributeError:
    pass

try:
    model.model.visual = torch.compile(model.model.visual, mode="reduce-overhead")
    print("torch.compile applied to visual encoder")
except Exception as e:
    print(f"torch.compile skipped: {e}")

print(f"after fix: embed_device={embed_device}")

# =========================
# 3. 辅助函数
# =========================

VISUAL_KEYS = {"pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"}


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
# 4. 构造双视角批判提示词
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
# 5. 单个视频批判
# =========================

def critique_single_video(video_path, distribution, dominant_label, processor, model):
    try:
        vr = decord.VideoReader(video_path)
        total = len(vr)
        if total == 0:
            raise RuntimeError(f"empty video: {video_path}")

        n = min(NUM_FRAMES, total)
        indices = np.linspace(0, total - 1, n, dtype=int).tolist()

        frames = []
        for idx in indices:
            arr = vr[idx].asnumpy()
            img = Image.fromarray(arr).convert("RGB").resize(RESIZE)
            frames.append(img)

        prompt = build_critique_prompt(distribution, dominant_label)

        messages = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": f} for f in frames],
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        inputs.pop("token_type_ids", None)

        for k, v in inputs.items():
            if not torch.is_tensor(v):
                continue
            target = visual_device if k in VISUAL_KEYS else lm_main_device
            inputs[k] = v.to(target)

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
            )

        generated_ids = generated_ids.to("cpu")
        output_text = processor.decode(
            generated_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        output_text = re.sub(r"<\|(begin|end)_of_box\|>", "", output_text).strip()

        del inputs, generated_ids

        return output_text

    except Exception as e:
        print(f"Critique failed: {str(e)}")
        torch.cuda.empty_cache()
        return None

# =========================
# 6. 解析双视角输出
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
# 7. 保存结果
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
# 8. 主函数
# =========================

def main():
    print(f"Building global video map from {VIDEO_DIR}...")
    global_video_map = build_global_video_map(VIDEO_DIR)
    print(f"Found {len(global_video_map)} videos in dataset.")

    with open(ANNOTATION_JSON, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    print(f"Loaded {len(annotations)} annotations from {ANNOTATION_JSON}")

    annotations.sort(key=lambda x: extract_number(x.get("video_name", "")))

    results = []
    success_count = 0
    fail_count = 0

    processed_names = set()
    if os.path.exists(OUTPUT_JSON_PATH):
        try:
            with open(OUTPUT_JSON_PATH, 'r', encoding='utf-8') as f:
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
        raw_output = critique_single_video(video_path, distribution, dominant_label, processor, model)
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

        results.sort(key=lambda r: extract_number(r.get("video_name", "")))
        for i, r in enumerate(results):
            r["index"] = i
        save_results(results, OUTPUT_JSON_PATH)

        if len(results) % 5 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    print("\n" + "=" * 50)
    print("Critique complete!")
    print(f"Success: {success_count} videos")
    print(f"Failure: {fail_count} videos")
    print(f"Results saved: {OUTPUT_JSON_PATH}")
    print("=" * 50)


if __name__ == "__main__":
    main()