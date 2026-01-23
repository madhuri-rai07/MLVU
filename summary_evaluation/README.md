# MLVU Model Inference

Run video understanding models locally using HuggingFace transformers.

## Requirements

Install dependencies:
```bash
pip install -r requirements.txt
```

## Adding Videos

Place your video files (`.mp4`) in the `videos/` folder to generate summaries:

```
summary_evaluation/
├── videos/              # Add your videos here
│   ├── video1.mp4
│   └── video2.mp4
├── results/             # Output files
├── run_mlvu_benchmark.py
└── requirements.txt
```

## HuggingFace Authentication

Some models require authentication. You can provide your token in three ways:

1. **Command line argument:**
   ```bash
   python run_mlvu_benchmark.py --model qwen2-vl-7b --token YOUR_HF_TOKEN
   ```

2. **Environment variable:**
   ```bash
   export HF_TOKEN=YOUR_HF_TOKEN
   python run_mlvu_benchmark.py --model qwen2-vl-7b
   ```

3. **HuggingFace CLI login:**
   ```bash
   huggingface-cli login
   ```

## Supported Models

| Model | HuggingFace Path | Type |
|-------|------------------|------|
| `qwen2-vl-2b` | `Qwen/Qwen2-VL-2B-Instruct` | Single |
| `qwen2-vl-7b` | `Qwen/Qwen2-VL-7B-Instruct` | Single |
| `llava-onevision-7b` | `llava-hf/llava-onevision-qwen2-7b-ov-hf` | Single |
| `llava-next-video-7b` | `llava-hf/LLaVA-NeXT-Video-7B-hf` | Single |
| `video-llava-7b` | `LanguageBind/Video-LLaVA-7B-hf` | Single |
| `idefics2-8b` | `HuggingFaceM4/idefics2-8b` | Single |
| `longva-7b` | `lmms-lab/LongVA-7B` | Single |
| `lvagent-sim` | Qwen2VL + LLaVA-OneVision | Multi-agent |

## Quick Start

```bash
# Navigate to the folder
cd summary_evaluation

# List available models
python run_mlvu_benchmark.py --list-models

# Run inference
python run_mlvu_benchmark.py --model <model_name>
```

## Usage

```bash
# Run with specific model
python run_mlvu_benchmark.py --model qwen2-vl-7b

# Custom number of frames
python run_mlvu_benchmark.py --model llava-onevision-7b --num-frames 16

# Multi-agent inference
python run_mlvu_benchmark.py --model lvagent-sim

# With HuggingFace token (for gated models)
python run_mlvu_benchmark.py --model qwen2-vl-7b --token YOUR_HF_TOKEN
```

## Output

Results are saved to `results/` as JSON files:
```
{model}_{timestamp}.json
```
