# -*- coding: utf-8 -*-
import torch
import os
os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"
import json
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
import time

# =========================
# 1. 配置参数
# =========================

model_name = "/home/computer/yq/Qwen3-VL/Qwen3-VL-4B-Instruct/"
dataset_root = "/home/computer/datasets/DFEW/Clip/original/data_part_1-11/"
output_json_path = "/home/computer/yq/Qwen3-VL/DFEW_annotation.json"

VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv'}

prompt_text = (
    "You are an annotator of dynamic facial expression. "
    "Please analyze the expression of the people in the video. "
    "Think step-by-step and provide your reasoning. "
    "Then output 7 integer weights (each between 0 and 10) representing the relative likelihood "
    "of each expression category in this exact order: "
    "[happy, sad, neutral, angry, surprise, disgust, fear]. "
    "A higher weight means the expression is more likely to be the dominant expression in the video. "
    "Example of the required output format is: [reasoning][1, 1, 2, 6, 0, 0, 0]. "
    "The first bracket contains your step-by-step reasoning, "
    "and the second bracket contains exactly 7 integers separated by commas. "
    "Do not return any other text."
)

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
# 3. 辅助函数：递归获取所有视频文件
# =========================

def get_all_video_files(root_folder):
    
    video_files = []
    for dirpath, dirnames, filenames in os.walk(root_folder):
        dirnames.sort()
        for file in sorted(filenames):
            ext = os.path.splitext(file)[1].lower()
            if ext in VIDEO_EXTENSIONS:
                full_path = os.path.join(dirpath, file)
                video_name = os.path.splitext(file)[0]  # 去掉扩展名，只保留文件名
                video_files.append((video_name, full_path))
    return video_files

# =========================
# 4. 辅助函数：单个视频标注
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
                        "nframes": 16,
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
                max_new_tokens=16
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )

        del inputs, generated_ids, image_inputs, video_inputs
        torch.cuda.empty_cache()

        return output_text[0]

    except Exception as e:
        print(f"Annotation failed:{str(e)}")
        torch.cuda.empty_cache()
        return None

# =========================
# 5. 主函数
# =========================

def main():
    all_videos = get_all_video_files(dataset_root)

    if not all_videos:
        print(f"Error! No videos found in {dataset_root}")
        return

    print(f"Found {len(all_videos)} videos in total")
    print(f"Output: {output_json_path}")
    print("\nBegin annotating...\n")

    results = []
    success_count = 0
    fail_count = 0

    # 断点续传：用 video_name 作为唯一标识
    processed_names = set()
    if os.path.exists(output_json_path):
        try:
            with open(output_json_path, 'r', encoding='utf-8') as f:
                existing_results = json.load(f)
            for r in existing_results:
                processed_names.add(r.get("video_name", ""))
            results = existing_results
            success_count = sum(1 for r in results if r.get("status") == "success")
            fail_count = sum(1 for r in results if r.get("status") == "failed")
            print(f"Resuming: {len(processed_names)} videos already processed")
        except Exception as e:
            print(f"Could not load existing results: {e}")

    for video_name, video_path in tqdm(all_videos, desc="process"):
        # 断点续传：跳过已处理的视频
        if video_name in processed_names:
            continue

        start_time = time.time()
        annotation = annotate_single_video(video_path, processor, model)
        elapsed_time = time.time() - start_time

        result = {
            "video_name": video_name,
            "annotation": annotation,
            "status": "success" if annotation is not None else "failed",
            "time_seconds": round(elapsed_time, 2)
        }
        results.append(result)

        if annotation is not None:
            success_count += 1
            tqdm.write(f"{video_name} complete ({elapsed_time:.1f}s)")
        else:
            fail_count += 1
            tqdm.write(f"{video_name} failed")

        # 每处理完一个视频立即保存
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        if len(results) % 5 == 0:
            torch.cuda.empty_cache()

    print("\n" + "="*50)
    print("Annotation complete!")
    print(f"Success: {success_count} videos")
    print(f"Failure: {fail_count} videos")
    print(f"Results saved: {output_json_path}")
    print("="*50)

if __name__ == "__main__":
    main()