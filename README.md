# PCBreast

Training and evaluation code for **Towards Perception-Centric Multimodal LLM for Multi-Sequence Breast MRI Diagnosis**. PCBreast uses Qwen3.5-2B to reason about imaging findings and predict BI-RADS categories from multi-sequence breast MRI. It trains a visual adapter on radiological findings, fine-tunes the model on clinically structured reasoning, and applies Perception-Sensitive Policy Optimization (PSPO).

## Installation

Use Bash on Linux, Python 3.10, and a CUDA GPU with BF16 support. The example below uses PyTorch builds for CUDA 12.8.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

The GRPO plugin depends on the trainer layout in `ms-swift==4.4.0.dev0`. If your package index does not provide this development build, install the matching source revision before running `pip install -r requirements.txt`. [MS-SWIFT source](https://github.com/modelscope/ms-swift)

Place the base model in `Models/Qwen3.5-2B` or set `MODEL_DIR` to its local directory. [Qwen3.5-2B weights](https://huggingface.co/Qwen/Qwen3.5-2B)

## Training

Run the commands from the repository root. Replace the example paths with your data and checkpoints. `TRAIN_JSONL` selects the training data, `OUT_PARENT` sets the output directory, and `MAX_STEPS` overrides the step count.

### 1. Visual adapter training

Train the adapter to generate English radiological findings with the vision encoder and language model frozen. The default adapter compresses features from multiple encoder layers into 1,024 visual tokens.

```bash
TRAIN_JSONL=../local-input/align.jsonl OUT_PARENT=output/align \
  bash code_model_training/scripts/sh/Qwen3.5-2B_align.sh
```

### 2. Supervised fine-tuning

Set `SFT_START` to the alignment checkpoint. Use `--variant cot` for reasoning followed by the final BI-RADS category, or `--variant nocot` for category-only targets.

```bash
SFT_START=/path/to/alignment/checkpoint
MODEL_DIR="$SFT_START" TRAIN_JSONL=../local-input/sft-cot.jsonl OUT_PARENT=output/sft \
  bash code_model_training/scripts/sh/Qwen3.5-2B_sft.sh --variant cot --mode train
```

Set `SFT_CKPT` to the resulting LoRA checkpoint and merge it into the model used for SFT.

```bash
SFT_CKPT=/path/to/sft/checkpoint
swift export --model "$SFT_START" --adapters "$SFT_CKPT" --merge_lora true \
  --model_type birads_qwen3_5 --template birads_qwen3_5 \
  --external_plugins code_model_training/birads_plugin/plugin.py \
  --output_dir output/sft-merged
```

### 3. Perception-Sensitive Policy Optimization

GRPO uses BI-RADS accuracy and a rubric reward for morphology, enhancement kinetics, and signal intensity, with weights of `1.0` and `3.0`, respectively. `VISION_REWEIGHT=1` enables visual-sensitive credit assignment, which compares token log-probabilities with and without the MRI inputs.

Set `JUDGE_BASE_URL`, `JUDGE_MODEL`, and `JUDGE_API_KEY` in your environment or in a local `.env` using the [example configuration](.env.example). Use the base URL of a Chat Completions-compatible service authorized to receive the generated reasoning and reference `gt_cot` text. The client appends `/chat/completions` to the base URL. Environment variables take precedence over `.env`.

```bash
MODEL_DIR=output/sft-merged TRAIN_JSONL=../local-input/grpo.jsonl \
  OUT_PARENT=output/grpo VISION_REWEIGHT=1 \
  bash code_model_training/scripts/sh/Qwen3.5-2B_grpo.sh --mode train
```

For the accuracy-only reward, set `REWARD_FUNCS=birads_accuracy REWARD_WEIGHTS=1.0`.

## Evaluation

Provide `VAL_JSONL` and the adapter checkpoint. GRPO evaluation uses the merged SFT model as its base. For SFT evaluation, use the SFT script with `MODEL_DIR="$SFT_START"`, `--ckpt "$SFT_CKPT"`, and the variant used during training.

```bash
GRPO_CKPT=/path/to/grpo/checkpoint
MODEL_DIR=output/sft-merged VAL_JSONL=../local-input/eval.jsonl \
  bash code_model_training/scripts/sh/Qwen3.5-2B_grpo.sh --mode eval --ckpt "$GRPO_CKPT"
```

Evaluation defaults to greedy BI-RADS accuracy. Add `--full` for greedy pass@1 and sampled pass@4 and pass@8. To train and evaluate in one run, use `--mode train_eval` with both `TRAIN_JSONL` and `VAL_JSONL`.
