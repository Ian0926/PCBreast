#!/usr/bin/env bash
# =============================================================================
# BI-RADS 多序列 MRI → Qwen3.5-2B SFT 训练/推理一体化脚本（swift sft + swift infer + 自定义插件）
#
# 通过 --variant 选择是否使用 CoT。用 TRAIN_JSONL 和 VAL_JSONL 指定外部训练和评测数据。
#
# 模式:
#   train_eval  训练后自动对最新 checkpoint 推理并计算指标（默认）
#   train       仅训练（swift sft）
#   eval        仅推理 + 计算指标（swift infer），自动查找最新 checkpoint 或 --ckpt 指定
#
# 评测指标（eval / train_eval 默认）:
#   默认 greedy-only 快速评测（与 Qwen3.5-2B_grpo.sh 一致, 即 pass@1）:
#     - greedy 推理（do_sample=false, temperature=0, seed 固定）,
#       输出到 <ckpt>/eval/infer.jsonl + accuracy_report.md
#   --full  全量 pass@1 / pass@4 / pass@8（输出到 checkpoint 内 eval/，即 <ckpt>/eval/）:
#     - pass@1:  greedy 推理, 输出到 <ckpt>/eval/pass@1/infer.jsonl
#     - pass@8:  temperature=1.0 单进程批量采样 8 路（模型只加载一次, batch 手动 expand 到 B×8）,
#                输出到 <ckpt>/eval/pass@8/k1..k8.jsonl
#     - 合并计分: eval_passk.py 用前 4 份出 pass@4, 全 8 份出 pass@8（各样本任一份预测正确即通过）
#
# 用法（按模式设置 TRAIN_JSONL、VAL_JSONL）:
#   bash code_model_training/scripts/sh/Qwen3.5-2B_sft.sh                             # 默认 cot + train_eval
#   bash code_model_training/scripts/sh/Qwen3.5-2B_sft.sh --variant nocot             # 无 CoT 对照（thinking 关、短输出）
#   bash code_model_training/scripts/sh/Qwen3.5-2B_sft.sh --mode train                # 仅训练
#   bash code_model_training/scripts/sh/Qwen3.5-2B_sft.sh --mode train --smoke        # 冒烟训练
#   bash code_model_training/scripts/sh/Qwen3.5-2B_sft.sh --mode eval --ckpt <dir>    # 默认 greedy-only（pass@1）评测
#   bash code_model_training/scripts/sh/Qwen3.5-2B_sft.sh --mode eval --limit 200     # 推理前 200 条
#   bash code_model_training/scripts/sh/Qwen3.5-2B_sft.sh --mode eval --ckpt <dir> --full   # 全量 pass@1/@4/@8
#
# 起始模型与数据（当前标准配方 = 先对齐再 SFT）:
#   --model <dir>（或 MODEL_DIR 环境变量）指定起始模型（含训练好的压缩器参数），
#               默认 = 自动探测 output/birads_qwen3_5_2b_align/v*/checkpoint-* 中最新 run 的最大步数 ckpt；
#               Models/Qwen3.5-2B = 基座起点。
#   TRAIN_JSONL   训练 JSONL，内容与 --variant cot（默认）或 nocot 对应。
#   OUT_PARENT   可显式设定训练输出目录。仅评测自定义训练产物时，沿用该目录或传入 --ckpt。
#
# 多卡并行:
#   自动检测 GPU 数量（nvidia-smi -L），训练用 DeepSpeed ZeRO-0 多卡并行（zero1/2 有已知权重
#   污染问题，见下方 DS_CONFIG 说明）；推理用 torchrun + swift.cli.infer 多卡 DDP 并行加速。
#   可用 CUDA_VISIBLE_DEVICES 环境变量指定使用的 GPU 子集（如 "0,1,2"）。
#
# 可调环境变量（训练）:
#   NUM_TOKENS      压缩后视觉 token 数（默认 1024，需与 configs/compressor.json 一致）
#   IMAGE_SIZE      体积 H×W（默认 224）
#   LORA_RANK       LoRA rank（默认 16）
#   LR              学习率（默认 1.5e-4）
#   MAX_STEPS       训练最大步数（默认 500）
#   SAVE_STEPS      每多少步保存一次 checkpoint（默认 100）
#   EVAL_STEPS      每多少步做一次 eval（默认 200）
#   SAVE_TOTAL_LIMIT 最多保留的 checkpoint 数（默认 10）
#   PER_DEVICE_BS   单卡 batch size（默认 1）
#   GRAD_ACCUM      梯度累积步数（默认 16）
#   FREEZE_VIT      冻结视觉塔（默认 true；false 时需在 target_modules 加入
#                   linear_fc1/linear_fc2 才会挂 LoRA，否则冻结语义不变）
#   FUSION_LAYERS   级联多层融合的视觉塔层索引（默认 6,12,18；空=旧单级路径，
#                   评测旧单级 ckpt 时需显式清空）
#   DS_CONFIG       DeepSpeed 配置（默认 zero0；改 zero1/2 会静默损坏可训练权重）
#
# 可调环境变量（推理）:
#   VAL_JSONL       外部评测 JSONL
#   OUT_DIR         评测输出目录（默认 checkpoint 内 eval/；全量模式在其下建 pass@1/ pass@8/）
#   RESULT_PATH     greedy-only 模式结果文件（默认 ${OUT_DIR}/infer.jsonl）
#   MAX_NEW_TOKENS  生成最大新 token 数（cot 默认 4096，nocot 默认 64）
#   MAX_BATCH_SIZE  推理单卡 batch size（默认 16，随 GPU 数扩展总吞吐）
#   ATTN_IMPL       推理注意力实现（默认 sdpa，可选 flash_attn；sdpa 更稳）
#   DATALOADER_WORKERS  推理数据集加载进程数（默认 12，与训练一致）
#   TENSOR_PARALLEL 推理张量并行大小（默认空=纯数据并行 DDP；如 2 则 2 卡切分模型）
# =============================================================================
set -euo pipefail

# ---------- 参数解析 ----------
MODE="train_eval"
VARIANT="cot"
SMOKE=0
LIMIT=""
GREEDY_ONLY=1    # 默认 greedy-only 快速评测（=pass@1）；--full 切全量 pass@k
CKPT_DIR="${CKPT_DIR:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:?--mode 需要 train|eval|train_eval}"
      shift 2
      ;;
    --mode=*)
      MODE="${1#*=}"
      shift
      ;;
    --variant)
      VARIANT="${2:?--variant 需要 cot|nocot}"
      shift 2
      ;;
    --variant=*)
      VARIANT="${1#*=}"
      shift
      ;;
    --smoke)
      SMOKE=1
      shift
      ;;
    --limit)
      if [[ "${2:-}" =~ ^[0-9]+$ ]]; then
        LIMIT="$2"
        shift 2
      else
        LIMIT="200"
        shift
      fi
      ;;
    --limit=*)
      LIMIT="${1#*=}"
      if ! [[ "${LIMIT}" =~ ^[0-9]+$ ]]; then
        echo "[ERROR] --limit 需要正整数，收到: ${LIMIT}"
        exit 1
      fi
      shift
      ;;
    --ckpt)
      CKPT_DIR="${2:?--ckpt 需要 checkpoint 目录}"
      shift 2
      ;;
    --ckpt=*)
      CKPT_DIR="${1#*=}"
      shift
      ;;
    --model)
      MODEL_DIR="${2:?--model 需要起始模型/checkpoint 目录}"
      shift 2
      ;;
    --model=*)
      MODEL_DIR="${1#*=}"
      shift
      ;;
    --greedy-only)
      GREEDY_ONLY=1
      shift
      ;;
    --full)
      GREEDY_ONLY=0
      shift
      ;;
    *)
      echo "[ERROR] 未知参数: $1"
      echo "用法: Qwen3.5-2B_sft.sh [--variant cot|nocot] [--mode train|eval|train_eval] [--smoke] [--limit N] [--ckpt <dir>] [--model <dir>] [--greedy-only|--full]"
      exit 1
      ;;
  esac
done

case "${MODE}" in
  train | eval | train_eval) ;;
  *)
    echo "[ERROR] 无效 --mode: ${MODE}（可选 train|eval|train_eval）"
    exit 1
    ;;
esac

case "${VARIANT}" in
  cot | nocot) ;;
  *)
    echo "[ERROR] 无效 --variant: ${VARIANT}（可选 cot|nocot）"
    exit 1
    ;;
esac

# ---------- 路径与环境 ----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PLUGIN_FILE="${PROJECT_ROOT}/code_model_training/birads_plugin/plugin.py"
CONFIG_FILE="${PROJECT_ROOT}/code_model_training/configs/compressor.json"
MODEL_DIR="${MODEL_DIR:-}"
TRAIN_JSONL="${TRAIN_JSONL:-}"
VAL_JSONL="${VAL_JSONL:-}"

if [[ "${MODE}" != "eval" ]] && [[ ! -f "${TRAIN_JSONL}" || ! -r "${TRAIN_JSONL}" ]]; then
  echo "[ERROR] 请设置 TRAIN_JSONL，指向可读的本地 SFT 训练 JSONL 文件。" >&2
  exit 1
fi
if [[ "${MODE}" != "train" ]] && [[ ! -f "${VAL_JSONL}" || ! -r "${VAL_JSONL}" ]]; then
  echo "[ERROR] 请设置 VAL_JSONL，指向可读的本地评测 JSONL 文件。" >&2
  exit 1
fi

# 起始模型（含训练好的压缩器参数）：默认 = 对齐阶段最新 checkpoint（自动探测）；
# --model <dir> / MODEL_DIR 环境变量可覆盖（Models/Qwen3.5-2B = 基座起点）。
ALIGN_OUT_ROOT="${PROJECT_ROOT}/output/birads_qwen3_5_2b_align"   # OUT_PARENT 的 _align 标识依据 MODEL_DIR 是否在其下
if [[ -z "${MODEL_DIR}" ]]; then
  # 自动探测 <ALIGN_OUT_ROOT>/v<ts>/checkpoint-<step>：全路径 sort -V 先比 run 目录（v0<v1<v10），
  # 再比 checkpoint 步数，取"最新 run 的最大步数 ckpt"；排除 *_smoke 冒烟目录。
  MODEL_DIR="$(find "${ALIGN_OUT_ROOT}" -maxdepth 2 -type d -name 'checkpoint-*' \
      ! -path '*_smoke*' 2>/dev/null | sort -V | tail -1 || true)"
  if [[ -z "${MODEL_DIR}" ]]; then
    echo "[ERROR] 未找到对齐阶段 checkpoint（${ALIGN_OUT_ROOT}/v*/checkpoint-*），且未指定 --model/MODEL_DIR"
    echo "        请先运行: bash code_model_training/scripts/sh/Qwen3.5-2B_align.sh"
    echo "        或用 MODEL_DIR=<dir> 显式指定起始模型（Models/Qwen3.5-2B = 基座起点）"
    exit 1
  fi
  echo "[CFG] 自动探测到对齐 checkpoint: ${MODEL_DIR}"
fi
echo "[CFG] MODEL_DIR=${MODEL_DIR}"

# ---------- 输出目录 ----------
# 按变体和训练文件名推导目录。仅评测时，缺少训练文件名则查找该变体的传统默认目录。
if [[ -z "${OUT_PARENT:-}" ]]; then
  if [[ -n "${TRAIN_JSONL}" ]]; then
    _stem="${TRAIN_JSONL##*/}"
    _stem="${_stem%.jsonl}"
    _stem="${_stem#birads_train_}"
    case "${_stem}" in
      cot*_sft* | nocot*_sft*) ;;
      *) _stem="${VARIANT}_sft_${_stem}" ;;
    esac
  else
    _stem="${VARIANT}_sft_resampled"
  fi
  _prefix="${_stem%%_sft*}"
  _suffix="${_stem#*_sft}"
  _align_tag=""
  if [[ "${MODEL_DIR}" == "${ALIGN_OUT_ROOT}/"* ]]; then
    _align_tag="_align"
  fi
  if [[ "${_prefix}" == nocot* ]]; then
    OUT_PARENT="${PROJECT_ROOT}/output/birads_qwen3_5_2b_sft${_align_tag}_nocot${_prefix#nocot}${_suffix}"
  else
    OUT_PARENT="${PROJECT_ROOT}/output/birads_qwen3_5_2b_sft${_align_tag}${_prefix#cot}${_suffix}"
  fi
  if [[ "${SMOKE}" == "1" ]]; then
    OUT_PARENT="${OUT_PARENT}_smoke"   # 冒烟与正式 run 隔离，避免污染后续自动定位
  fi
fi
echo "[CFG] variant=${VARIANT}  train=${TRAIN_JSONL}"
echo "[CFG] out_parent=${OUT_PARENT}  val=${VAL_JSONL}"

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
USER_BI_RADS_CFG="${BI_RADS_CFG:-}"                   # 用户在命令行显式指定（未指定则空，供 eval 解析优先级判断）
export BI_RADS_CFG="${BI_RADS_CFG:-${CONFIG_FILE}}"   # 压缩参数与训练一致；可外部指向 ckpt 存档（评旧/fusion 模型）

# ---------- 路径校验 ----------
if [[ ! -d "${MODEL_DIR}" ]]; then echo "[ERROR] 模型目录不存在: ${MODEL_DIR}"; exit 1; fi

# ---------- 公共函数 ----------

# 自动检测可用 GPU 数量并设置 CUDA_VISIBLE_DEVICES / NPROC_PER_NODE
detect_gpus() {
  local num_gpus
  num_gpus=$(nvidia-smi -L 2>/dev/null | wc -l)
  if [[ -z "${num_gpus}" || "${num_gpus}" -eq 0 ]]; then
    echo "[ERROR] 未检测到 GPU，请确认 nvidia-smi 可用。"
    exit 1
  fi
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    num_gpus=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F, '{print NF}')
  else
    export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((num_gpus - 1)))
  fi
  export NPROC_PER_NODE="${num_gpus}"
  echo "==> 检测到 ${num_gpus} 张 GPU, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
}

# 查找最新 checkpoint（swift sft 输出结构为 <out>/v<ts>/checkpoint-*）
find_latest_checkpoint() {
  find "${OUT_PARENT}" -maxdepth 2 -type d -name 'checkpoint-*' 2>/dev/null | sort -V | tail -1 || true
}

# 同步压缩参数到 configs/compressor.json（训练与推理保持一致）
sync_compressor_cfg() {
  python - "$CONFIG_FILE" "$NUM_TOKENS" "$IMAGE_SIZE" "$FUSION_LAYERS" <<'PYEOF'
import json, sys
path, num_tokens, image_size, fusion = sys.argv[1:5]
with open(path, 'r', encoding='utf-8') as f:
    cfg = json.load(f)
cfg['compressed_token_num'] = int(num_tokens)
cfg['image_size'] = int(image_size)
# 级联多层融合：空 = 清空字段走旧单级路径（避免残留配置泄漏进旧 ckpt 评测）
cfg['fusion_layers'] = [int(x) for x in fusion.split(',') if x.strip()] if fusion.strip() else []
with open(path, 'w', encoding='utf-8') as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
    f.write('\n')
print(f'[CFG] {path} 已更新: num_tokens={num_tokens} image_size={image_size} fusion_layers={cfg["fusion_layers"]}')
PYEOF
}

# ---------- 训练阶段（train / train_eval） ----------
run_train() {
  detect_gpus

  export NCCL_P2P_DISABLE=1
  export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
  export MASTER_PORT="${MASTER_PORT:-12347}"

  # ---------- 训练参数 ----------
  NUM_TOKENS="${NUM_TOKENS:-1024}"
  IMAGE_SIZE="${IMAGE_SIZE:-224}"
  LORA_RANK="${LORA_RANK:-16}"
  LR="${LR:-1.5e-4}"
  MAX_STEPS="${MAX_STEPS:-500}"
  SAVE_STEPS="${SAVE_STEPS:-100}"
  EVAL_STEPS="${EVAL_STEPS:-200}"
  PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
  GRAD_ACCUM="${GRAD_ACCUM:-16}"
  DATALOADER_WORKERS="${DATALOADER_WORKERS:-12}"
  FREEZE_VIT="${FREEZE_VIT:-true}"
  # DeepSpeed 后端（swift 内置配置名或 JSON 路径）。
  # 默认 zero0：ZeRO-1/2 的「参数分片 all-gather」路径（all_gather_into_tensor_dp_groups，
  # 仅 stage 0 或 dp_world_size==1 时跳过）在多卡下会把可训练 bf16 权重按 rank 槽位置换，
  # 压缩器参数被写成邻居分片的窗口（实测 zero2/zero1 均复现，zero0 干净）。
  # 该路径随 stage 数增长而省显存，但会静默损坏权重，故默认关闭；确实需要时用 DS_CONFIG=zero2 显式开启。
  DS_CONFIG="${DS_CONFIG:-zero0}"
  SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-10}"   # 最多保留的 checkpoint 数（1000 步 / 100 步存档 = 10 个，不会触发清理）
  # 级联多层融合：视觉塔 hidden_states 索引（逗号分隔，浅→深），空 = 旧单级路径
  # 默认 6,12,18（当前标准架构）；评测旧单级 ckpt 时需显式 FUSION_LAYERS= 清空
  FUSION_LAYERS="${FUSION_LAYERS:-6,12,18}"

  sync_compressor_cfg
  check_model_dir_structure   # 起始模型含全量压缩器时必须结构一致，否则静默半加载

  mkdir -p "${OUT_PARENT}"
  cp "${CONFIG_FILE}" "${OUT_PARENT}/compressor.json"   # 配置存档

  # ---------- LoRA 目标模块 ----------
  # LLM: 6 层全注意力 + 24 层 MLP + 18 层 gated delta net 线性注意力
  TARGET_MODULES=(
    q_proj k_proj v_proj o_proj
    gate_proj up_proj down_proj
    in_proj_a in_proj_b in_proj_qkv in_proj_z out_proj
  )
  if [[ "${FREEZE_VIT}" != "true" ]]; then
    # 视觉塔仅 MLP 挂 LoRA（attn.qkv/proj 仍冻结）
    TARGET_MODULES+=(linear_fc1 linear_fc2)
  fi

  # ---------- 训练参数 ----------
  # 子集训练用 swift 数据集字符串后缀 "path#N"（无 --train_dataset_sample 这个参数）
  DATASET_ARG="${TRAIN_JSONL}"
  if [[ -n "${LIMIT}" ]]; then
    DATASET_ARG="${TRAIN_JSONL}#${LIMIT}"
  fi
  SFT_ARGS=(
    --model "${MODEL_DIR}"  # 基础模型路径（Qwen3.5-2B）
    --model_type birads_qwen3_5  # 模型注册类型，由插件提供
    --template birads_qwen3_5  # 对话模板类型，与推理保持一致
    --external_plugins "${PLUGIN_FILE}"  # 自定义插件路径（压缩器前向与模型注册）
    --dataset "${DATASET_ARG}"  # SFT 训练数据（含 CoT）；带 #N 后缀时仅取 N 条
    --split_dataset_ratio 0.005  # 从训练集划分 0.5% 作为 eval 集
    --remove_unused_columns false  # 保留数据列，供插件读取额外字段
    --lazy_tokenize true  # 训练时按需分词，降低内存占用
    --max_length 4096  # 最大序列长度（token 数）
    --tuner_type lora  # 使用 LoRA 参数高效微调
    --lora_rank "${LORA_RANK}"  # LoRA 秩
    --lora_alpha "${LORA_RANK}"  # LoRA 缩放系数（与 rank 相同）
    # 压缩器全量训练并随 adapter 保存（queries 为裸 Parameter，LoRA 覆盖不到）
    --modules_to_save birads_compressor  # 压缩器全量权重随 adapter 一起保存（queries 是裸 Parameter，LoRA 覆盖不到）
    --target_modules "${TARGET_MODULES[@]}"  # 挂载 LoRA 的线性层（注意力 QKV、MLP、线性注意力）
    --torch_dtype bfloat16  # 训练精度为 bf16
    --attn_impl flash_attn  # 使用 FlashAttention 注意力后端
    --gradient_checkpointing true  # 梯度检查点，节省显存
    --per_device_train_batch_size "${PER_DEVICE_BS}"  # 单卡训练 batch size
    --per_device_eval_batch_size 1  # 单卡 eval batch size
    --gradient_accumulation_steps "${GRAD_ACCUM}"  # 梯度累积步数
    --learning_rate "${LR}"  # 学习率
    --warmup_ratio 0.03  # 学习率预热比例
    --lr_scheduler_type cosine  # 学习率余弦调度
    --num_train_epochs -1  # 关闭按 epoch 训练，改由 max_steps 控制
    --max_steps "${MAX_STEPS}"  # 最大训练步数
    --eval_steps "${EVAL_STEPS}"  # 每 N 步执行一次 eval
    --save_steps "${SAVE_STEPS}"  # 每 N 步保存一次 checkpoint
    --save_strategy steps  # 按训练步数触发保存
    --save_total_limit "${SAVE_TOTAL_LIMIT}"  # 最多保留的 checkpoint 数，自动清理旧文件
    --logging_steps 10  # 每 10 步打印一次训练日志
    --deepspeed "${DS_CONFIG}"  # 并行优化后端（默认 zero2；zero1 可绕开分片写回缺陷）
    --dataloader_num_workers "${DATALOADER_WORKERS}"  # DataLoader 并行加载进程数
    --output_dir "${OUT_PARENT}"  # 输出目录（checkpoint 与日志）
  )

  if [[ "${SMOKE}" == "1" ]]; then
    SFT_ARGS+=(
      --max_steps 3  # 冒烟模式最多跑 3 步
      --save_steps 1  # 冒烟模式每步保存 checkpoint
      --eval_steps 1  # 冒烟模式每步 eval
      --logging_steps 1  # 冒烟模式每步打印日志
      --dataloader_num_workers 2  # 冒烟模式减少 DataLoader 进程数
      --gradient_accumulation_steps 1  # 冒烟模式不累积梯度
      --per_device_train_batch_size 1  # 冒烟模式单卡 batch size 为 1
      --num_train_epochs 1  # 冒烟模式按 1 个 epoch 训练
    )
    export CUDA_VISIBLE_DEVICES=0
    export NPROC_PER_NODE=1
  fi

  echo "========================================"
  echo "[MODE] train  SMOKE=${SMOKE}"
  echo "[EXP] birads_qwen3_5_2b_sft variant=${VARIANT}  NUM_TOKENS=${NUM_TOKENS}  IMAGE_SIZE=${IMAGE_SIZE}"
  echo "[TUN] lora rank=${LORA_RANK}  targets=${#TARGET_MODULES[@]}  freeze_vit=${FREEZE_VIT}  modules_to_save=birads_compressor"
  echo "[TRAIN] GPUs=${NPROC_PER_NODE} (${CUDA_VISIBLE_DEVICES})  bs=${PER_DEVICE_BS}  accum=${GRAD_ACCUM}  lr=${LR}  max_steps=${MAX_STEPS}  save_steps=${SAVE_STEPS}  eval_steps=${EVAL_STEPS}  ds=${DS_CONFIG}"
  echo "Output: ${OUT_PARENT}"
  echo "========================================"

  swift sft "${SFT_ARGS[@]}"
  echo "[DONE] 训练完成，输出目录: ${OUT_PARENT}"
}

# 训练前置结构校验：MODEL_DIR 若含全量压缩器权重（对齐 ckpt / 旧全量 ckpt），
# 其结构必须与生效配置一致；否则压缩器会部分张量留在随机初始化（strict=False 静默半加载）。
check_model_dir_structure() {
  python - "${MODEL_DIR}" "${BI_RADS_CFG:-${CONFIG_FILE}}" <<'PYEOF'
import json, os, sys
from safetensors import safe_open

model_dir, cfg_path = sys.argv[1], sys.argv[2]
single = os.path.join(model_dir, "model.safetensors")
index = os.path.join(model_dir, "model.safetensors.index.json")
shards = [single] if os.path.isfile(single) else []
if not shards and os.path.isfile(index):
    try:
        with open(index, encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        shards = sorted({os.path.join(model_dir, f) for k, f in weight_map.items()
                         if k.startswith("birads_compressor.")})
    except Exception:
        shards = []
if not shards:
    print("[CFG] MODEL_DIR 不含全量压缩器权重（基座或 LoRA 目录），跳过起始模型结构校验")
    raise SystemExit(0)
keys: list = []
for s in shards:
    with safe_open(s, framework="pt") as f:
        keys += [k for k in f.keys() if k.startswith("birads_compressor.")]
if not keys:
    print("[CFG] MODEL_DIR 不含全量压缩器权重，跳过起始模型结构校验")
    raise SystemExit(0)
with open(cfg_path, encoding="utf-8") as f:
    fusion = json.load(f).get("fusion_layers") or []
is_fusion = any("layer_projectors" in k for k in keys)
if is_fusion != bool(fusion):
    print(f"[ERROR] 起始模型 {model_dir} 的压缩器为 {'fusion' if is_fusion else 'single'} 结构（{len(keys)} 键），"
          f"与生效配置 {cfg_path} 的 fusion_layers={fusion} 不一致 → 缺失张量会停在随机初始化")
    print("        修复：BI_RADS_CFG 指向该 ckpt 对应 run 目录的 compressor.json，或用 FUSION_LAYERS 指定正确结构")
    raise SystemExit(1)
print(f"[CFG] 起始模型压缩器结构校验通过: {'fusion' if is_fusion else 'single'}（{len(keys)} 键）fusion_layers={fusion}")
PYEOF
}

# ---------- 推理阶段（eval / train_eval） ----------

# 解析 eval 用的压缩器配置（不写全局 configs/compressor.json，避免副作用）。
# 优先级：显式 BI_RADS_CFG > 显式 FUSION_LAYERS（含空串=单级）> run 存档 > 兜底默认配置。
# 说明：run 存档 = <run_root>/compressor.json（训练时由 run_train 复制），即该 ckpt 训练时的结构。
resolve_eval_compressor_cfg() {
  local run_root
  run_root="$(dirname "$(dirname "${CKPT_DIR}")")"

  if [[ -n "${USER_BI_RADS_CFG}" ]]; then
    export BI_RADS_CFG="${USER_BI_RADS_CFG}"
    echo "[CFG] eval 压缩器配置: 显式 BI_RADS_CFG=${BI_RADS_CFG}"
  elif [[ -n "${FUSION_LAYERS+set}" ]]; then
    local tmp_cfg="${OUT_PARENT}/.compressor.eval.json"
    mkdir -p "${OUT_PARENT}"
    python - "${CONFIG_FILE}" "${tmp_cfg}" "${FUSION_LAYERS:-}" <<'PYEOF'
import json, sys
src, dst, fusion = sys.argv[1:4]
with open(src, encoding="utf-8") as f:
    cfg = json.load(f)
cfg["fusion_layers"] = [int(x) for x in fusion.split(",") if x.strip()] if fusion.strip() else []
with open(dst, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
    f.write("\n")
print(f"[CFG] eval 压缩器配置: 由 FUSION_LAYERS 生成临时配置 {dst} fusion_layers={cfg['fusion_layers']}")
PYEOF
    export BI_RADS_CFG="${tmp_cfg}"
  elif [[ -f "${run_root}/compressor.json" ]]; then
    export BI_RADS_CFG="${run_root}/compressor.json"
    echo "[CFG] eval 压缩器配置: run 存档 ${BI_RADS_CFG}（训练时结构）"
  else
    echo "[WARN] eval 未找到 run 存档 ${run_root}/compressor.json，回退 ${CONFIG_FILE}（可能与 ckpt 结构不符）"
  fi
}

# 压缩器结构校验：ckpt 的压缩器键表（adapter 头部，只读不加载张量）↔ 生效配置的 fusion_layers。
# 不匹配时直接报错退出，避免"半加载/丢键"的静默错配。
check_compressor_structure() {
  python - "${CKPT_DIR}" "${BI_RADS_CFG:-${CONFIG_FILE}}" <<'PYEOF'
import json, os, sys
from safetensors import safe_open

ckpt_dir, cfg_path = sys.argv[1], sys.argv[2]
adapter = os.path.join(ckpt_dir, "adapter_model.safetensors")
if not os.path.isfile(adapter):
    print(f"[WARN] 未找到 {adapter}，跳过压缩器结构校验")
    raise SystemExit(0)
with safe_open(adapter, framework="pt") as f:
    keys = [k for k in f.keys() if "birads_compressor." in k]
if not keys:
    print("[WARN] adapter 不含 birads_compressor.* 权重，跳过压缩器结构校验")
    raise SystemExit(0)
is_fusion = any("layer_projectors" in k for k in keys)
with open(cfg_path, encoding="utf-8") as f:
    fusion = json.load(f).get("fusion_layers") or []
if is_fusion and not fusion:
    print(f"[ERROR] 压缩器结构错配：ckpt 为融合结构（{len(keys)} 键，含 layer_projectors），"
          f"但生效配置 {cfg_path} 的 fusion_layers=[]（单级）。")
    print("        修复：FUSION_LAYERS=6,12,18（或用该 ckpt run 目录的 compressor.json：BI_RADS_CFG=...）")
    raise SystemExit(1)
if (not is_fusion) and fusion:
    print(f"[ERROR] 压缩器结构错配：ckpt 为单级结构（{len(keys)} 键，无 layer_projectors），"
          f"但生效配置 {cfg_path} 的 fusion_layers={fusion}。")
    print("        修复：加 FUSION_LAYERS=（显式清空走单级路径），"
          "或把 BI_RADS_CFG 指向该 ckpt 对应 run 目录的 compressor.json")
    raise SystemExit(1)
print(f"[CFG] 压缩器结构校验通过: ckpt={'fusion' if is_fusion else 'single'}（{len(keys)} 键）fusion_layers={fusion}")
PYEOF
}

run_eval() {
  # ---------- checkpoint 定位 ----------
  if [[ -z "${CKPT_DIR}" ]]; then
    CKPT_DIR="$(find_latest_checkpoint)"
  fi
  if [[ -z "${CKPT_DIR}" || ! -d "${CKPT_DIR}" ]]; then
    echo "[ERROR] checkpoint 不存在: ${CKPT_DIR}"
    echo "        可执行目录: ${OUT_PARENT}/checkpoint-*"
    exit 1
  fi

  # 压缩器配置解析 + 结构校验（在加载模型前完成，越早报错越好）
  resolve_eval_compressor_cfg
  check_compressor_structure

  detect_gpus

  # 推理强制 GatedDeltaNet 解码走 torch fallback，绕开 FLA/causal-conv1d kernel 越界写崩溃
  export BIRADS_FORCE_TORCH_GDN=1
  # 禁用 transformers 5.x 推理时自动 torch.compile（dynamo/inductor fork 子进程崩溃）
  export TORCH_COMPILE_DISABLE=1

  # 推理参数按 variant：cot 长思考 + 长输出；nocot 关思考 + 短输出
  if [[ "${VARIANT}" == "nocot" ]]; then
    MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
    ENABLE_THINKING=false
  else
    MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
    ENABLE_THINKING=true
  fi
  MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-16}"
  DATALOADER_WORKERS="${DATALOADER_WORKERS:-12}"
  ATTN_IMPL="${ATTN_IMPL:-sdpa}"
  TENSOR_PARALLEL="${TENSOR_PARALLEL:-}"

  local sample_arg=()
  if [[ -n "${LIMIT}" ]]; then
    sample_arg=(--val_dataset_sample "${LIMIT}")  # 子集评测/冒烟：仅取前 N 条
  fi
  local tp_arg=()
  if [[ -n "${TENSOR_PARALLEL}" ]]; then
    tp_arg=(--tensor_parallel_size "${TENSOR_PARALLEL}")  # 模型并行切分（可选）
  fi

  # ---------- 单次推理（torchrun DDP） ----------
  # 入参: $1=输出目录  $2=result 文件  $3=temperature  $4=seed（不同 seed → 不同采样）
  run_infer() {
    local out_dir="$1"
    local result_path="$2"
    local temperature="$3"
    local seed="$4"
    mkdir -p "${out_dir}"
    rm -f "${result_path}"  # 清除旧结果，避免 swift infer 追加

    echo "========================================"
    echo "[MODE] eval"
    echo "[INFER] ckpt: ${CKPT_DIR}"
    echo "        val : ${VAL_JSONL}"
    echo "        out : ${result_path}"
    echo "        GPUs: ${NPROC_PER_NODE} (${CUDA_VISIBLE_DEVICES})  DDP 并行"
    echo "        bs/GPU=${MAX_BATCH_SIZE}  max_new_tokens=${MAX_NEW_TOKENS}  thinking=${ENABLE_THINKING}"
    echo "        temperature=${temperature}  seed=${seed}  tp=${TENSOR_PARALLEL:-off}"
    echo "========================================"

    # torchrun 多卡 DDP 推理：多进程各自加载模型并对数据集分片，加速推理
    # 显式 --master-port（默认 29500），支持并行跑多个评测任务避免端口冲突
    torchrun --nproc_per_node="${NPROC_PER_NODE}" \
      --master-port "${MASTER_PORT:-29500}" \
      -m swift.cli.infer \
      --model "${MODEL_DIR}" \
      --adapters "${CKPT_DIR}" \
      --model_type birads_qwen3_5 \
      --template birads_qwen3_5 \
      --external_plugins "${PLUGIN_FILE}" \
      --val_dataset "${VAL_JSONL}" \
      --remove_unused_columns false \
      --infer_backend transformers \
      --attn_impl "${ATTN_IMPL}" \
      --torch_dtype bfloat16 \
      --dataset_num_proc "${DATALOADER_WORKERS}" \
      --result_path "${result_path}" \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --max_batch_size "${MAX_BATCH_SIZE}" \
      --temperature "${temperature}" \
      --seed "${seed}" \
      --enable_thinking "${ENABLE_THINKING}" \
      --write_batch_size -1 \
      ${tp_arg[@]+"${tp_arg[@]}"} \
      ${sample_arg[@]+"${sample_arg[@]}"}

    echo "[DONE] 推理完成: ${result_path}"
  }

  # ---------- 评测（默认 greedy-only 单次贪婪 = pass@1；--full 全量 pass@1/@4/@8） ----------
  # base_dir 默认取 checkpoint 内 eval/（随 checkpoint 归档；注意该目录会随
  # save_total_limit 清理旧 checkpoint 时一并删除，如需保留可用 OUT_DIR 指定）
  local base_dir="${OUT_DIR:-${CKPT_DIR}/eval}"
  if [[ "${GREEDY_ONLY}" == "1" ]]; then
    # 默认: 仅 greedy 单次（快速看指标）
    local result_path="${RESULT_PATH:-${base_dir}/infer.jsonl}"
    run_infer "${base_dir}" "${result_path}" 0 42
    python "${PROJECT_ROOT}/code_model_training/scripts/py/eval_accuracy.py" \
      --infer "${result_path}" \
      --gt "${VAL_JSONL}" \
      --report "${base_dir}/accuracy_report.md"
    echo "[DONE] greedy-only 评测完成，报告: ${base_dir}/accuracy_report.md"
    return
  fi

  # 全量模式（--full）: 单进程一次加载模型，批量 8 路采样
  #   - greedy（temperature 0）→ pass@1/infer.jsonl
  #   - temperature 1.0 采样 8 路（batch expand 到 B×8）→ pass@8/k1..k8.jsonl
  #   torchrun DDP 对记录分片，脚本内部按 rank 合并分片输出
  local seed_base=$((1000 + RANDOM))  # 采样基准种子（每次运行不同）
  torchrun --nproc_per_node="${NPROC_PER_NODE}" \
    --master-port "${MASTER_PORT:-29500}" \
    "${PROJECT_ROOT}/code_model_training/scripts/py/eval_passk_multisample.py" \
    --val "${VAL_JSONL}" \
    --ckpt "${CKPT_DIR}" \
    --out "${base_dir}" \
    --k 8 \
    --seed-base "${seed_base}" \
    --model-dir "${MODEL_DIR}" \
    --plugin "${PLUGIN_FILE}" \
    --cfg "${CONFIG_FILE}" \
    --variant "${VARIANT}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --enable-thinking "${ENABLE_THINKING}" \
    --bs "${MAX_BATCH_SIZE}" \
    ${LIMIT:+--limit "${LIMIT}"}

  # pass@1 计分（greedy）
  python "${PROJECT_ROOT}/code_model_training/scripts/py/eval_accuracy.py" \
    --infer "${base_dir}/pass@1/infer.jsonl" \
    --gt "${VAL_JSONL}" \
    --report "${base_dir}/pass@1/accuracy_report.md"
  echo "[DONE] pass@1 完成: ${base_dir}/pass@1/accuracy_report.md"

  # pass@8 合并计分（前 4 份出 pass@4，全 8 份出 pass@8）
  local files=()
  for ((i = 1; i <= 8; i++)); do
    files+=("${base_dir}/pass@8/k${i}.jsonl")
  done
  python "${PROJECT_ROOT}/code_model_training/scripts/py/eval_passk.py" \
    --infer "${files[@]}" \
    --gt "${VAL_JSONL}" \
    --out "${base_dir}/pass@8"
  echo "[DONE] pass@8 完成: ${base_dir}/pass@8/accuracy_report.md"
}

# ---------- 模式分发 ----------
case "${MODE}" in
  train_eval)
    run_train
    CKPT_DIR="$(find_latest_checkpoint)"
    run_eval
    ;;
  train)
    run_train
    ;;
  eval)
    run_eval
    ;;
esac
