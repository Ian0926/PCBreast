#!/usr/bin/env bash
# 视觉-语言对齐预训练（SFT 之前）：冻结 LLM 与 ViT，只训练压缩器（birads_compressor）。
# 任务：多序列 MRI -> 英文影像所见（报告 finding）生成，为后续 SFT 提供视觉侧初始化。
#
# 与 Qwen3.5-2B_sft.sh 的差异：--tuner_type full（非 LoRA）+ freeze_llm/freeze_vit。
# TRAIN_JSONL 指向使用者提供的对齐数据，assistant 目标为英文影像所见。
#
# 用法（先设置 TRAIN_JSONL）：
#   bash code_model_training/scripts/sh/Qwen3.5-2B_align.sh            # 默认 1000 步
#   SMOKE=1 bash code_model_training/scripts/sh/Qwen3.5-2B_align.sh    # 单卡 3 步冒烟
#
# 可覆盖环境变量：
#   LR MAX_STEPS SAVE_STEPS EVAL_STEPS PER_DEVICE_BS GRAD_ACCUM DATALOADER_WORKERS
#   TRAIN_JSONL OUT_PARENT MODEL_DIR CONDA_BASE CONDA_ENV CUDA_VISIBLE_DEVICES MASTER_PORT
set -e

# ---------- 路径与环境 ----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PLUGIN_FILE="${PROJECT_ROOT}/code_model_training/birads_plugin/plugin.py"
CONFIG_FILE="${PROJECT_ROOT}/code_model_training/configs/compressor.json"
MODEL_DIR="${MODEL_DIR:-${PROJECT_ROOT}/Models/Qwen3.5-2B}"
TRAIN_JSONL="${TRAIN_JSONL:-}"
if [[ ! -f "${TRAIN_JSONL}" || ! -r "${TRAIN_JSONL}" ]]; then
  echo "[ERROR] 请设置 TRAIN_JSONL，指向可读的本地对齐训练 JSONL 文件。" >&2
  exit 1
fi
if [[ -z "${OUT_PARENT:-}" ]]; then
  OUT_PARENT="${PROJECT_ROOT}/output/birads_qwen3_5_2b_align"
  if [[ "${SMOKE:-0}" == "1" ]]; then
    # 冒烟与正式 run 隔离：否则 3 步的 checkpoint-3 会被 SFT 的"最新 align ckpt"解析选中
    OUT_PARENT="${OUT_PARENT}_smoke"
  fi
fi

# ---------- conda 环境（可选激活） ----------
# 默认使用当前环境；设置 CONDA_ENV 后才尝试激活，可用 CONDA_BASE 指定安装目录。
if [[ -n "${CONDA_ENV:-}" && -z "${CONDA_BASE:-}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base 2>/dev/null || true)"
  fi
  for _cand in "${HOME}/miniconda3" "${HOME}/anaconda3" /opt/conda; do
    [[ -n "${CONDA_BASE:-}" ]] && break
    [[ -f "${_cand}/etc/profile.d/conda.sh" ]] && CONDA_BASE="${_cand}"
  done
  unset _cand
fi
if [[ -n "${CONDA_ENV:-}" && -n "${CONDA_BASE:-}" && -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  if conda activate "${CONDA_ENV}" 2>/dev/null; then
    echo "[ENV] conda activate ${CONDA_ENV}  (CONDA_BASE=${CONDA_BASE})"
  else
    echo "[WARN] conda 环境 '${CONDA_ENV}' 激活失败，使用当前 Python: $(command -v python || echo '未找到')"
  fi
elif [[ -n "${CONDA_ENV:-}" ]]; then
  echo "[WARN] 未找到 Conda 初始化脚本，使用当前环境。可设置 CONDA_BASE 指定安装目录。" >&2
fi
if ! command -v swift >/dev/null 2>&1; then
  echo "[ERROR] 未找到 swift 命令；请激活含 ms-swift 的环境，或 pip install -r requirements.txt"
  exit 1
fi

export TOKENIZERS_PARALLELISM=false
export BIRADS_FORCE_TORCH_GDN=1
export TORCH_COMPILE_DISABLE=1
export BI_RADS_CFG="${BI_RADS_CFG:-${CONFIG_FILE}}"

# ---------- 路径与配置校验 ----------
if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "[ERROR] 模型目录不存在: ${MODEL_DIR}"
  echo "        请下载 Qwen3.5-2B 到 Models/Qwen3.5-2B，或用 MODEL_DIR=<dir> 指定基座目录"
  exit 1
fi
# 压缩器结构守卫：对齐阶段结构必须与后续 SFT 一致（fusion_layers 非空），
# 否则压缩器会建成错误结构且 strict=False 静默丢权重
python - "${CONFIG_FILE}" <<'PYEOF'
import json, sys
cfg = json.load(open(sys.argv[1], encoding='utf-8'))
assert cfg['compressed_token_num'] == 1024, f"compressed_token_num 应为 1024: {cfg['compressed_token_num']}"
assert cfg['image_size'] == 224, f"image_size 应为 224: {cfg['image_size']}"
assert cfg.get('fusion_layers'), "fusion_layers 为空（对齐阶段需级联融合结构，请检查 configs/compressor.json）"
print(f"[CFG] {sys.argv[1]} 校验通过: num_tokens={cfg['compressed_token_num']} "
      f"image_size={cfg['image_size']} fusion_layers={cfg['fusion_layers']}")
PYEOF

# ---------- GPU 检测 ----------
detect_gpus() {
  local num_gpus
  num_gpus=$(nvidia-smi -L 2>/dev/null | wc -l)
  if [[ -z "${num_gpus}" || "${num_gpus}" -eq 0 ]]; then
    echo "[ERROR] 未检测到 GPU，请确认 nvidia-smi 可用。"; exit 1
  fi
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    num_gpus=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F, '{print NF}')
  else
    export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((num_gpus - 1)))
  fi
  export NPROC_PER_NODE="${num_gpus}"
  echo "==> 检测到 ${num_gpus} 张 GPU, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
}
detect_gpus

export NCCL_P2P_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
export MASTER_PORT="${MASTER_PORT:-12349}"

# ---------- 训练参数 ----------
LR="${LR:-5e-4}"                        # 只训随机初始化的压缩器（ViT/LLM 冻结），参考 LLaVA-stage1 连接器 lr 1e-3
MAX_STEPS="${MAX_STEPS:-1000}"
SAVE_STEPS="${SAVE_STEPS:-100}"
EVAL_STEPS="${EVAL_STEPS:-100}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-8}"
# 多卡必须 zero0：ZeRO-1/2 分片写回会把可训练 bf16 权重按 rank 槽位置换（仓库已实证）
DS_CONFIG="${DS_CONFIG:-zero0}"

mkdir -p "${OUT_PARENT}"
cp "${CONFIG_FILE}" "${OUT_PARENT}/compressor.json"   # 配置存档

SFT_ARGS=(
  --model "${MODEL_DIR}"
  --model_type birads_qwen3_5
  --template birads_qwen3_5
  --external_plugins "${PLUGIN_FILE}"
  --dataset "${TRAIN_JSONL}"
  --split_dataset_ratio 0.005
  --remove_unused_columns false
  --lazy_tokenize true
  --max_length 4096
  --tuner_type full
  --freeze_llm true
  --freeze_vit true
  --torch_dtype bfloat16
  --attn_impl flash_attn
  # 只有压缩器可训练：ViT 走插件内 no_grad、LLM 冻结，梯度检查点只会带来多余重算，故关闭
  --gradient_checkpointing false
  --per_device_train_batch_size "${PER_DEVICE_BS}"
  --per_device_eval_batch_size 1
  --gradient_accumulation_steps "${GRAD_ACCUM}"
  --learning_rate "${LR}"
  --warmup_ratio 0.03
  --lr_scheduler_type cosine
  --num_train_epochs -1
  --max_steps "${MAX_STEPS}"
  --eval_steps "${EVAL_STEPS}"
  --save_steps "${SAVE_STEPS}"
  --save_strategy steps
  --save_total_limit 5
  --logging_steps 10
  --deepspeed "${DS_CONFIG}"
  --dataloader_num_workers "${DATALOADER_WORKERS}"
  --output_dir "${OUT_PARENT}"
)

if [[ "${SMOKE:-0}" == "1" ]]; then
  SFT_ARGS+=(
    --max_steps 3
    --save_steps 1
    --eval_steps 1
    --logging_steps 1
    --dataloader_num_workers 2
    --gradient_accumulation_steps 1
    --per_device_train_batch_size 1
    --num_train_epochs 1
  )
  export CUDA_VISIBLE_DEVICES=0
  export NPROC_PER_NODE=1
fi

echo "========================================"
echo "[MODE] align-pretrain  SMOKE=${SMOKE:-0}"
echo "[EXP] birads_qwen3_5_2b_align  (freeze_llm=true, freeze_vit=true, train=birads_compressor only)"
echo "[DATA] ${TRAIN_JSONL}"
echo "[TRAIN] GPUs=${NPROC_PER_NODE} (${CUDA_VISIBLE_DEVICES})  bs=${PER_DEVICE_BS}  accum=${GRAD_ACCUM}  lr=${LR}  max_steps=${MAX_STEPS}  save_steps=${SAVE_STEPS}  eval_steps=${EVAL_STEPS}  ds=${DS_CONFIG}"
echo "Output: ${OUT_PARENT}"
echo "========================================"

swift sft "${SFT_ARGS[@]}"
echo "[DONE] 对齐预训练完成，输出目录: ${OUT_PARENT}"
