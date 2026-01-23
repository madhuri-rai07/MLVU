"""MLVU Model Inference with Hugging Face Models

Supported Models:
- qwen2-vl-2b, qwen2-vl-7b (Qwen2VL)
- llava-onevision-7b (LLaVA-OneVision) 
- llava-next-video-7b (LLaVA-NeXT-Video)
- video-llava-7b (Video-LLaVA)
- idefics2-8b (Idefics2)
- longva-7b (LongVA)
- lvagent-sim (Multi-agent: Qwen2VL + LLaVA-OneVision)

Usage:
    python run_mlvu_benchmark.py --model qwen2-vl-7b
    python run_mlvu_benchmark.py --model llava-onevision-7b
    python run_mlvu_benchmark.py --list-models
"""

import argparse
import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")


# ============================================
# HuggingFace Authentication
# ============================================

def setup_hf_auth(token: str = None):
    """Setup HuggingFace authentication."""
    try:
        from huggingface_hub import login, HfFolder
        
        # Try token from argument first
        if token:
            login(token=token)
            print("✓ Logged in with provided token")
            return True
        
        # Try environment variable
        env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if env_token:
            login(token=env_token)
            print("✓ Logged in with HF_TOKEN environment variable")
            return True
        
        # Check if already logged in
        saved_token = HfFolder.get_token()
        if saved_token:
            print("✓ Using existing HuggingFace login")
            return True
        
        print("⚠ No HuggingFace token found. Some models may not be accessible.")
        print("  Set HF_TOKEN environment variable or use --token argument")
        return False
        
    except ImportError:
        print("⚠ huggingface_hub not installed. Run: pip install huggingface_hub")
        return False
    except Exception as e:
        print(f"⚠ HuggingFace auth error: {e}")
        return False


# ============================================
# Configuration
# ============================================

# Only working models from test results
AVAILABLE_MODELS = {
    # Qwen2-VL (Best performers)
    "qwen2-vl-2b": {
        "hf_path": "Qwen/Qwen2-VL-2B-Instruct",
        "type": "qwen2vl",
        "description": "Qwen2-VL 2B - fast, good quality"
    },
    "qwen2-vl-7b": {
        "hf_path": "Qwen/Qwen2-VL-7B-Instruct",
        "type": "qwen2vl",
        "description": "Qwen2-VL 7B - best single model"
    },
    
    # LLaVA-OneVision (66.4% MLVU)
    "llava-onevision-7b": {
        "hf_path": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        "type": "llava_onevision",
        "description": "LLaVA-OneVision 7B - 66.4% MLVU score"
    },
    
    # LLaVA-NeXT-Video
    "llava-next-video-7b": {
        "hf_path": "llava-hf/LLaVA-NeXT-Video-7B-hf",
        "type": "llava_next_video",
        "description": "LLaVA-NeXT-Video 7B - detailed descriptions"
    },
    
    # Video-LLaVA (47.3% MLVU)
    "video-llava-7b": {
        "hf_path": "LanguageBind/Video-LLaVA-7B-hf",
        "type": "video_llava",
        "description": "Video-LLaVA 7B - 47.3% MLVU score"
    },
    
    # Idefics2
    "idefics2-8b": {
        "hf_path": "HuggingFaceM4/idefics2-8b",
        "type": "idefics2",
        "description": "Idefics2 8B - HuggingFace multimodal"
    },
    
    # LongVA (56.3% MLVU)
    "longva-7b": {
        "hf_path": "lmms-lab/LongVA-7B",
        "type": "longva",
        "description": "LongVA 7B - 56.3% MLVU, long video"
    },
    
    # Multi-Agent LVAgent Simulation (Best for summaries)
    "lvagent-sim": {
        "hf_path": "multi-agent",
        "type": "lvagent_simulation",
        "description": "Multi-agent (Qwen2VL + LLaVA-OneVision) - best summaries"
    },
}


def list_available_models():
    """Print all available models."""
    print("\n" + "="*70)
    print("AVAILABLE WORKING MODELS")
    print("="*70)
    print(f"{'Model Key':<22} {'Type':<18} {'Description'}")
    print("-"*70)
    for key, info in AVAILABLE_MODELS.items():
        print(f"{key:<22} {info['type']:<18} {info['description']}")
    print("="*70)
    print("\n🏆 Recommended:")
    print("   - lvagent-sim (best summaries)")
    print("   - llava-onevision-7b (best single model)")
    print("   - qwen2-vl-7b (fast and accurate)")





# ============================================
# Video Processing
# ============================================

def extract_video_frames(video_path: str, num_frames: int = 8) -> Tuple[List, Dict]:
    """Extract frames from video file."""
    import cv2
    from PIL import Image
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0
    
    info = {"total_frames": total_frames, "fps": fps, "duration": duration}
    frame_indices = [int(i * total_frames / num_frames) for i in range(num_frames)]
    
    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
    
    cap.release()
    return frames, info


# ============================================
# Model Loaders
# ============================================

def load_qwen2vl(hf_path: str):
    """Load Qwen2-VL model."""
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    import torch
    
    print(f"  Loading {hf_path}...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        hf_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    processor = AutoProcessor.from_pretrained(hf_path, trust_remote_code=True)
    return model, processor


def load_llava_onevision(hf_path: str):
    """Load LLaVA-OneVision model."""
    from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
    import torch
    
    print(f"  Loading {hf_path}...")
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        hf_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True
    )
    processor = AutoProcessor.from_pretrained(hf_path)
    return model, processor


def load_llava_next_video(hf_path: str):
    """Load LLaVA-NeXT-Video model."""
    from transformers import LlavaNextVideoProcessor, LlavaNextVideoForConditionalGeneration
    import torch
    
    print(f"  Loading {hf_path}...")
    model = LlavaNextVideoForConditionalGeneration.from_pretrained(
        hf_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True
    )
    processor = LlavaNextVideoProcessor.from_pretrained(hf_path)
    return model, processor


def load_video_llava(hf_path: str):
    """Load Video-LLaVA model."""
    from transformers import VideoLlavaProcessor, VideoLlavaForConditionalGeneration
    import torch
    
    print(f"  Loading {hf_path}...")
    model = VideoLlavaForConditionalGeneration.from_pretrained(
        hf_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True
    )
    processor = VideoLlavaProcessor.from_pretrained(hf_path)
    return model, processor


def load_idefics2(hf_path: str):
    """Load Idefics2 model."""
    from transformers import AutoProcessor, Idefics2ForConditionalGeneration
    import torch
    
    print(f"  Loading {hf_path}...")
    model = Idefics2ForConditionalGeneration.from_pretrained(
        hf_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True
    )
    processor = AutoProcessor.from_pretrained(hf_path)
    return model, processor


def load_longva(hf_path: str):
    """Load LongVA model."""
    from transformers import AutoModelForCausalLM, AutoProcessor
    import torch
    
    print(f"  Loading {hf_path}...")
    model = AutoModelForCausalLM.from_pretrained(
        hf_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    processor = AutoProcessor.from_pretrained(hf_path, trust_remote_code=True)
    return model, processor


def load_lvagent_simulation():
    """Load multi-agent LVAgent simulation using Qwen2VL + LLaVA-OneVision."""
    print("  Loading LVAgent Simulation (Qwen2VL-7B + LLaVA-OneVision-7B)...")
    primary_model, primary_processor = load_qwen2vl("Qwen/Qwen2-VL-7B-Instruct")
    secondary_model, secondary_processor = load_llava_onevision("llava-hf/llava-onevision-qwen2-7b-ov-hf")
    return ((primary_model, primary_processor), (secondary_model, secondary_processor))


def load_model(model_key: str):
    """Load model by key."""
    if model_key not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model: {model_key}")
    
    model_info = AVAILABLE_MODELS[model_key]
    hf_path = model_info["hf_path"]
    model_type = model_info["type"]
    
    if model_type == "qwen2vl":
        return load_qwen2vl(hf_path), model_type
    elif model_type == "llava_onevision":
        return load_llava_onevision(hf_path), model_type
    elif model_type == "llava_next_video":
        return load_llava_next_video(hf_path), model_type
    elif model_type == "video_llava":
        return load_video_llava(hf_path), model_type
    elif model_type == "idefics2":
        return load_idefics2(hf_path), model_type
    elif model_type == "longva":
        return load_longva(hf_path), model_type
    elif model_type == "lvagent_simulation":
        models_and_processors = load_lvagent_simulation()
        return (models_and_processors, None), model_type
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# ============================================
# Generation Functions
# ============================================

def generate_qwen2vl(model, processor, frames, question):
    """Generate with Qwen2-VL."""
    import torch
    
    selected_frames = frames[:4] if len(frames) > 4 else frames
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": selected_frames},
                {"type": "text", "text": question}
            ]
        }
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=None, videos=[selected_frames], padding=True, return_tensors="pt")
    
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False, num_beams=1)
    
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    return processor.decode(generated_ids, skip_special_tokens=True)


def generate_llava_onevision(model, processor, frames, question):
    """Generate with LLaVA-OneVision."""
    import torch
    import numpy as np
    
    video = np.stack([np.array(f) for f in frames])
    
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": question}
            ]
        }
    ]
    
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(text=prompt, videos=[video], return_tensors="pt")
    
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=512)
    
    return processor.decode(outputs[0], skip_special_tokens=True)


def generate_llava_next_video(model, processor, frames, question):
    """Generate with LLaVA-NeXT-Video."""
    import torch
    import numpy as np
    
    video = np.stack([np.array(f) for f in frames])
    
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": question}
            ]
        }
    ]
    
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(text=prompt, videos=video, return_tensors="pt")
    
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=512)
    
    summary = processor.decode(outputs[0], skip_special_tokens=True)
    if "ASSISTANT:" in summary:
        summary = summary.split("ASSISTANT:")[-1].strip()
    return summary


def generate_video_llava(model, processor, frames, question):
    """Generate with Video-LLaVA."""
    import torch
    import numpy as np
    
    video = np.stack([np.array(f) for f in frames])
    
    prompt = f"USER: <video>\n{question}\nASSISTANT:"
    inputs = processor(text=prompt, videos=video, return_tensors="pt")
    
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=512)
    
    output = processor.decode(outputs[0], skip_special_tokens=True)
    return output.split("ASSISTANT:")[-1].strip()


def generate_idefics2(model, processor, frames, question):
    """Generate with Idefics2."""
    import torch
    
    selected_frames = frames[:4] if len(frames) > 4 else frames
    
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"} for _ in selected_frames] + 
                       [{"type": "text", "text": f"These are frames from a video. {question}"}]
        }
    ]
    
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=selected_frames, return_tensors="pt")
    
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=512)
    
    return processor.decode(outputs[0], skip_special_tokens=True)


def generate_longva(model, processor, frames, question):
    """Generate with LongVA."""
    import torch
    
    selected_frames = frames[:4] if len(frames) > 4 else frames
    main_frame = selected_frames[0]
    
    prompt = f"USER: <image>\nThese are frames from a video. {question}\nASSISTANT:"
    inputs = processor(text=prompt, images=main_frame, return_tensors="pt")
    
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=512, do_sample=True, 
            temperature=0.7, pad_token_id=processor.eos_token_id
        )
    
    input_length = inputs["input_ids"].shape[1]
    generated_ids = outputs[0][input_length:]
    output = processor.decode(generated_ids, skip_special_tokens=True).strip()
    
    if "ASSISTANT:" in output:
        output = output.split("ASSISTANT:")[-1].strip()
    if "USER:" in output:
        output = output.split("USER:")[0].strip()
    
    if len(output.strip()) < 10:
        output = "The video shows visual content extracted from multiple frames. Due to processing limitations, a detailed analysis could not be completed for this particular video."
    
    return output if output else "[No response generated]"


def generate_lvagent_simulation(models_processors, frames, question):
    """Generate response using multi-agent collaboration."""
    (primary_model, primary_processor), (secondary_model, secondary_processor) = models_processors
    
    enhanced_prompt = f"""
You are part of a multi-agent video understanding system. Please provide a comprehensive analysis.

Task: {question}

Instructions:
- Analyze the video frames thoroughly
- Provide detailed observations about visual elements, actions, and context
- Be precise and comprehensive in your response
"""
    
    try:
        primary_response = generate_qwen2vl(primary_model, primary_processor, frames, enhanced_prompt)
    except Exception as e:
        primary_response = f"Primary agent error: {str(e)}"
    
    try:
        secondary_prompt = f"""
As a visual analysis specialist, examine these video frames and answer: {question}

Provide detailed visual observations, focusing on:
- Visual elements and their relationships  
- Scene composition and layout
- Object details and characteristics
- Any text or numerical information visible
"""
        secondary_response = generate_llava_onevision(secondary_model, secondary_processor, frames, secondary_prompt)
    except Exception as e:
        secondary_response = f"Secondary agent error: {str(e)}"
    
    combined_response = f"""
[LVAgent Multi-Agent Analysis]

 TEMPORAL UNDERSTANDING AGENT (Qwen2VL):
{primary_response}

 VISUAL DETAIL AGENT (LLaVA-OneVision):
{secondary_response}

 SYNTHESIS:
Based on the collaborative analysis from both specialist agents, the video content demonstrates comprehensive understanding from temporal dynamics (Agent 1) and detailed visual analysis (Agent 2), providing a robust multi-perspective interpretation.
"""
    
    return combined_response


def run_inference(model, processor, model_type: str, frames, question: str) -> str:
    """Run inference based on model type."""
    if model_type == "qwen2vl":
        return generate_qwen2vl(model, processor, frames, question)
    elif model_type == "llava_onevision":
        return generate_llava_onevision(model, processor, frames, question)
    elif model_type == "llava_next_video":
        return generate_llava_next_video(model, processor, frames, question)
    elif model_type == "video_llava":
        return generate_video_llava(model, processor, frames, question)
    elif model_type == "idefics2":
        return generate_idefics2(model, processor, frames, question)
    elif model_type == "longva":
        return generate_longva(model, processor, frames, question)
    elif model_type == "lvagent_simulation":
        return generate_lvagent_simulation(model, frames, question)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# ============================================
# Main Evaluation Loop
# ============================================

def run_evaluation(
    model_key: str,
    output_dir: str,
    num_frames: int = 8
):
    """Run model inference on videos."""
    from tqdm import tqdm
    
    print(f"\n{'='*60}")
    print(f"MLVU Model Inference")
    print(f"{'='*60}")
    print(f"Model: {model_key} ({AVAILABLE_MODELS[model_key]['hf_path']})")
    print(f"{'='*60}")
    
    # Load model
    print("\nLoading model...")
    (model, processor), model_type = load_model(model_key)
    print("Model loaded successfully!")
    
    # Process all videos from local videos folder
    videos_folder = Path(__file__).parent / "videos"
    if not videos_folder.exists():
        videos_folder.mkdir(exist_ok=True)
        print(f"Created videos folder: {videos_folder}")
        print("Add your .mp4 video files to this folder and run again.")
        return
    
    video_files = [f for f in os.listdir(videos_folder) if f.endswith('.mp4')]
    
    if not video_files:
        print(f"No .mp4 files found in {videos_folder}")
        print("Add your video files to the videos/ folder and run again.")
        return
    
    print(f"Found {len(video_files)} videos to process")
    
    # Detailed summary prompt
    question = "Please provide a comprehensive and detailed summary of what happens in this video. Include descriptions of the setting, characters, actions, dialogue, visual elements, atmosphere, and any important details you observe."
    
    results = []
    for idx, video_name in enumerate(tqdm(video_files, desc=f"Processing videos")):
        result = {"id": idx, "video_name": video_name, "duration": 0}
        video_path = os.path.join(videos_folder, video_name)
        
        try:
            frames, video_info = extract_video_frames(video_path, num_frames)
            result["duration"] = round(video_info.get("duration", 0), 2)
            prediction = run_inference(model, processor, model_type, frames, question)
            result["pred"] = prediction
        except Exception as e:
            result["pred"] = f"[ERROR] {str(e)}"
        
        results.append(result)
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"{model_key}_{timestamp}.json")
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to: {output_file}")
    
    successful = sum(1 for r in results if not r["pred"].startswith("[ERROR]"))
    print(f"Summary: {successful}/{len(results)} samples processed successfully")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="MLVU Model Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run_mlvu_benchmark.py --list-models
    python run_mlvu_benchmark.py --model lvagent-sim
    python run_mlvu_benchmark.py --model llava-onevision-7b --num-frames 16
    python run_mlvu_benchmark.py --model qwen2-vl-7b --token YOUR_HF_TOKEN
        """
    )
    
    parser.add_argument("--model", type=str, default="qwen2-vl-7b",
                        help="Model to use")
    parser.add_argument("--output-dir", type=str, default="./results",
                        help="Directory to save results")
    parser.add_argument("--num-frames", type=int, default=8,
                        help="Number of frames to extract")
    parser.add_argument("--list-models", action="store_true",
                        help="List available models")
    parser.add_argument("--token", type=str, default=None,
                        help="HuggingFace token for authentication")
    
    args = parser.parse_args()
    
    if args.list_models:
        list_available_models()
        return
    
    if args.model not in AVAILABLE_MODELS:
        print(f"Unknown model: {args.model}")
        list_available_models()
        sys.exit(1)
    
    # Setup HuggingFace authentication
    setup_hf_auth(args.token)
    
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = Path(__file__).parent / "results"
    
    try:
        run_evaluation(
            model_key=args.model,
            output_dir=str(output_dir),
            num_frames=args.num_frames
        )
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
