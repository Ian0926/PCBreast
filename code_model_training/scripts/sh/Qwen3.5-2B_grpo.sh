#!/usr/bin/env bash
# =============================================================================
# BI-RADS 多序列 MRI → Qwen3.5-2B GRPO 强化学习训练/评测一体化脚本
#
# 在 SFT（LoRA）合并导出的完整模型（swift export --merge_lora true，含压缩器权重）之上做 GRPO。
# 奖励由 `--reward_funcs`（环境变量 REWARD_FUNCS）指定：
#   - birads_accuracy      ：仅"最终 BI-RADS 类别是否与 GT 一致"的 0/1 奖励（默认启用，权重 1.0）
#   - birads_rubric        ：仅三维度（形态学/动力学/信号）rubric 对齐奖励，归一化到 [0,1]，
#                            需 API judge，默认启用，权重 3.0；可用
#                            REWARD_FUNCS=birads_accuracy REWARD_WEIGHTS=1.0 使用纯类别奖励
#   - birads_accuracy_rubric：旧的合并版（acc + rubric 焊死成一个值），仅作对照
# 权重经 `--reward_weights`（环境变量 REWARD_WEIGHTS，与 REWARD_FUNCS 一一对应，默认 "1.0 3.0"）组合，
# GRPO 总奖励 = Σ(每个 reward 函数 × 对应权重)。参见 birads_plugin/reward.py 与 judge_client.py
# TRAIN_JSONL 指向外部训练数据。使用 rubric 奖励时，每条记录需要 gt_cot 参照列。
#
# 模式:
#   train_eval  训练后自动对最后一个 checkpoint 推理并计算指标（默认）
#   train       仅训练（swift rlhf --rlhf_type grpo）
#   eval        仅推理 + 计算指标，自动查找最新 checkpoint 或 --ckpt 指定
#
# 评测指标（eval / train_eval 默认）:
#   默认 greedy-only 快速评测（与 Qwen3.5-2B_sft.sh --greedy-only 一致）:
#     - greedy 推理 → <ckpt>/eval/infer.jsonl + accuracy_report.md
#   --full  全量 pass@1 / pass@4 / pass@8（输出到 checkpoint 内 eval/）:
#     - pass@1:  greedy 推理 → <ckpt>/eval/pass@1/infer.jsonl + accuracy_report.md
#     - pass@8:  temperature=1.0 单进程批量采样 8 路 → <ckpt>/eval/pass@8/k1..k8.jsonl
#     - 合并计分: eval_passk.py 出 pass@4（前 4 份）与 pass@8（全 8 份）
#   --greedy-only  显式指定 greedy-only（默认已是）
#
# 注意: GRPO 的 LoRA 增量是相对 SFT-merged 权重训练的，因此训练与评测的基座
# 都必须是 SFT LoRA 合并导出的完整模型（而非原始 Models/Qwen3.5-2B），
# 评测通过 `--adapters <grpo_ckpt>` 加载 GRPO 训练出的 adapter。
#
# 用法（按模式设置 TRAIN_JSONL、VAL_JSONL，并设置 MODEL_DIR）:
#   bash code_model_training/scripts/sh/Qwen3.5-2B_grpo.sh                        # 默认 train_eval（eval 为 greedy-only）
#   bash code_model_training/scripts/sh/Qwen3.5-2B_grpo.sh --mode train            # 仅训练
#   bash code_model_training/scripts/sh/Qwen3.5-2B_grpo.sh --mode train --smoke    # 冒烟训练
#   bash code_model_training/scripts/sh/Qwen3.5-2B_grpo.sh --mode eval --ckpt <dir> # 指定 ckpt 评测（greedy-only）
#   bash code_model_training/scripts/sh/Qwen3.5-2B_grpo.sh --mode eval --full       # 全量 pass@1/4/8
#   bash code_model_training/scripts/sh/Qwen3.5-2B_grpo.sh --mode eval --limit 200  # 评测前 200 条
#
# 可调环境变量（训练）:
#   MODEL_DIR            GRPO 基座 = SFT LoRA 合并导出的完整模型目录（必填；见脚本头部"注意"说明）
#   MAX_STEPS            最大训练步数（默认 400）
#   SAVE_STEPS           每多少步保存一次 checkpoint（默认 50）
#   EVAL_STEPS           每多少步做一次训练内 eval（默认 100）
#   LORA_RANK            LoRA rank（默认 16）
#   LR                   学习率（默认 5e-6；GRPO 为 on-policy，通常比 SFT 低一个数量级）
#   WARMUP_RATIO         warmup 步数比例（默认 0.1；RL 对 warmup 比 SFT 更敏感）
#   NUM_GENERATIONS      GRPO 每 prompt 采样数 G（默认 16）
#   STEPS_PER_GENERATION 每轮 rollout 采集的 mini-batch 数（默认 8，需满足
#                        per_device_bs × num_gpus × steps ≥ num_generations 且整除）
#   TEMPERATURE          rollout 采样温度（默认 1.0）
#   KL_COEF              KL 惩罚系数（默认 0.04；约束策略不过度偏离参考模型）
#   PER_DEVICE_BS        单卡 batch size（默认 4）
#   GRAD_ACCUM           梯度累积步数（默认 2）
#   MAX_LENGTH           输入+输出总长度（默认 8192）
#   MAX_COMPLETION_LENGTH 生成最大 token 数（默认 4096）
#   NUM_TOKENS IMAGE_SIZE  压缩参数（默认 1024/224，勿与存档不一致）
#   FREEZE_VIT           冻结视觉塔（默认 true）
#   DS_CONFIG            DeepSpeed 并行策略（默认 zero0；zero1/zero2 会静默损坏可训练权重）
#   FUSION_LAYERS        级联多层融合：视觉塔 hidden_states 索引（逗号分隔，默认 6,12,18；空=旧单级）
#   TRAIN_COMPRESSOR     压缩器是否参与训练（默认 false：只训 LLM LoRA，压缩器与视觉塔冻结；
#                        true：压缩器全量训练并随 adapter 保存，adapter 体积大 ~229M 参数）
#   VISION_REWEIGHT      视觉敏感 token 重加权（默认 0=关，即标准 GRPO 基线；1=启用方案 v2）
#                        启用后按 Δlogp(A−B) 逐 token 重分配轨迹内梯度（有效位均值=1 归一，
#                        轨迹级不动）；S 集 = 正 Δ 内 top-K 的证据型 token，细参
#                        VISION_VW_K/GAMMA/MAX/WARMUP 环境变量（脚本映射为 BIRADS_VW_*），
#                        详见 birads_plugin/vision_reweight.py
#   SPLIT_RATIO          从训练集划分的 eval 比例（默认 0.01，需保证 eval ≥ 卡数×bs）
#   REPORT_TO            实验跟踪（默认 tensorboard）
#   OUT_PARENT           输出目录（默认 output/birads_qwen3_5_2b_grpo_rubric）
#
# 可调环境变量（推理）:
#   VAL_JSONL            外部评测 JSONL
#   OUT_DIR              评测输出目录（默认 checkpoint 内 eval/）
#   RESULT_PATH          greedy-only 模式结果文件（默认 ${OUT_DIR}/infer.jsonl）
#   MAX_BATCH_SIZE       推理单卡 batch size（默认 16）
#   ATTN_IMPL            推理注意力实现（默认 sdpa）
#   DATALOADER_WORKERS   推理数据集加载进程数（默认 4；过大导致 CPU 争抢，GPU 空转等数据）
#   TENSOR_PARALLEL      推理张量并行大小（默认空=纯数据并行）
#
# 可调环境变量（奖励）:
#   REWARD_FUNCS        奖励函数列表（空格分隔多个，默认 "birads_accuracy birads_rubric"）:
#                       birads_accuracy(0/1类别) | birads_rubric(三维度对齐度，归一化0-1，需 judge) |
#                       birads_accuracy_rubric(旧合并版，对照)
#   REWARD_WEIGHTS      与 REWARD_FUNCS 一一对应的权重列表（空格分隔，默认 "1.0 3.0"）
#   JUDGE_API_KEY / JUDGE_BASE_URL / JUDGE_MODEL  rubric 所需的 Judge 配置，可放在项目根目录 .env
#   JUDGE_MAX_WORKERS   judge 每 rank 并发（默认 8；8 卡总并发 = 8×8=64，限流时调 4）
#   JUDGE_CACHE_DIR     judge 结果缓存目录（默认 tmp/judge_cache，重启续训复用）
# =============================================================================
set -euo pipefail

# ---------- 参数解析 ----------
MODE="train_eval"
SMOKE=0
LIMIT=""
GREEDY_ONLY=1    # 默认 greedy-only 快速评测；--full 切全量 pass@k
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
      echo "用法: Qwen3.5-2B_grpo.sh [--mode train|eval|train_eval] [--smoke] [--limit N] [--ckpt <dir>] [--greedy-only|--full]"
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

# ---------- 路径与环境 ----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PLUGIN_FILE="${PROJECT_ROOT}/code_model_training/birads_plugin/plugin.py"
CONFIG_FILE="${PROJECT_ROOT}/code_model_training/configs/compressor.json"
TRAIN_JSONL="${TRAIN_JSONL:-}"
VAL_JSONL="${VAL_JSONL:-}"

if [[ "${MODE}" != "eval" ]] && [[ ! -f "${TRAIN_JSONL}" || ! -r "${TRAIN_JSONL}" ]]; then
  echo "[ERROR] 请设置 TRAIN_JSONL，指向可读的本地 GRPO 训练 JSONL 文件。" >&2
  exit 1
fi
if [[ "${MODE}" != "train" ]] && [[ ! -f "${VAL_JSONL}" || ! -r "${VAL_JSONL}" ]]; then
  echo "[ERROR] 请设置 VAL_JSONL，指向可读的本地评测 JSONL 文件。" >&2
  exit 1
fi

# GRPO 基座 = SFT LoRA 合并导出的完整模型（含 birads_compressor 权重），必须显式指定。
# 先用 swift export 合并 SFT LoRA ckpt，例如：
#   swift export --model <SFT 起始模型（对齐 ckpt 或基座）> --adapters <sft_ckpt> \
#     --merge_lora true --model_type birads_qwen3_5 --template birads_qwen3_5 \
#     --external_plugins code_model_training/birads_plugin/plugin.py --output_dir <merged_dir>
# 然后：MODEL_DIR=<merged_dir> bash code_model_training/scripts/sh/Qwen3.5-2B_grpo.sh
MODEL_DIR="${MODEL_DIR:-}"
if [[ -z "${MODEL_DIR}" ]]; then
  echo "[ERROR] GRPO 需要显式指定基座模型：MODEL_DIR=<SFT LoRA 合并导出的完整模型目录>"
  echo "        先按脚本头部说明用 swift export --merge_lora true 合并 SFT LoRA ckpt"
  exit 1
fi
OUT_PARENT="${OUT_PARENT:-${PROJECT_ROOT}/output/birads_qwen3_5_2b_grpo_rubric}"

echo "[CFG] mode=${MODE}  model=${MODEL_DIR}"
echo "[CFG] train=${TRAIN_JSONL}  val=${VAL_JSONL}"
echo "[CFG] out_parent=${OUT_PARENT}"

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
export BI_RADS_CFG="${BI_RADS_CFG:-${CONFIG_FILE}}"   # 压缩参数与训练一致（随 configs 存档）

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

# 查找最新 checkpoint（swift 输出结构为 <out>/v<ts>/checkpoint-*）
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
  export MASTER_PORT="${MASTER_PORT:-12348}"
  # 禁用自动 torch.compile（transformer 5.x 训练内嵌 eval 会触发 inductor 编译，fork 子进程卡死）。
  # 注意：不要在这里设 BIRADS_FORCE_TORCH_GDN=1——那会强制训练 rollout 走 torch GDN fallback，
  # 生成极慢（评测 run_infer 才需要）。
  export TORCH_COMPILE_DISABLE=1

  # ---------- 训练参数 ----------
  NUM_TOKENS="${NUM_TOKENS:-1024}"
  IMAGE_SIZE="${IMAGE_SIZE:-224}"
  LORA_RANK="${LORA_RANK:-16}"
  LR="${LR:-5e-6}"
  WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
  MAX_STEPS="${MAX_STEPS:-400}"
  SAVE_STEPS="${SAVE_STEPS:-50}"
  EVAL_STEPS="${EVAL_STEPS:-100}"
  PER_DEVICE_BS="${PER_DEVICE_BS:-4}"
  GRAD_ACCUM="${GRAD_ACCUM:-2}"
  NUM_GENERATIONS="${NUM_GENERATIONS:-16}"
  # generation_batch_size = per_device_bs × GPUs × steps_per_generation，
  # 必须能被 num_generations 整除（trl GRPOConfig 校验）。默认 4×8×8=256，256÷16=16；
  # 8 卡 bs=1：1×8×8=64，64÷16=4 也整除；单卡 bs=1：8<16 不满足，需调大 STEPS_PER_GENERATION。
  STEPS_PER_GENERATION="${STEPS_PER_GENERATION:-8}"
  TEMPERATURE="${TEMPERATURE:-1.0}"
  # 默认用类别 0/1 奖励和 rubric 三维度对齐奖励，权重为 1.0 和 3.0。
  # rubric 所需的 JUDGE_* 配置见 .env.example，纯类别奖励可用 REWARD_FUNCS=birads_accuracy REWARD_WEIGHTS=1.0。
  REWARD_FUNCS="${REWARD_FUNCS:-birads_accuracy birads_rubric}"
  REWARD_WEIGHTS="${REWARD_WEIGHTS:-1.0 3.0}"   # 与 REWARD_FUNCS 一一对应
  read -r -a REWARD_FUNCS_ARR <<< "${REWARD_FUNCS}"
  read -r -a REWARD_WEIGHTS_ARR <<< "${REWARD_WEIGHTS}"
  KL_COEF="${KL_COEF:-0.04}"
  MAX_LENGTH="${MAX_LENGTH:-8192}"
  MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-4096}"
  # 划出的评测条数需达到 per_device_eval_bs × num_gpus，满足 GRPO trainer 的初始化要求。
  SPLIT_RATIO="${SPLIT_RATIO:-0.01}"
  REPORT_TO="${REPORT_TO:-tensorboard}"
  DATALOADER_WORKERS="${DATALOADER_WORKERS:-4}"
  FREEZE_VIT="${FREEZE_VIT:-true}"
  # DeepSpeed 后端（swift 内置配置名或 JSON 路径）。
  # 默认 zero0：ZeRO-1/2 的「参数分片 all-gather」路径（all_gather_into_tensor_dp_groups，
  # 仅 stage 0 或 dp_world_size==1 时跳过）在多卡下会把可训练 bf16 权重按 rank 槽位置换，
  # 压缩器参数被写成邻居分片的窗口（实测 zero2/zero1 均复现，zero0 干净）。
  # 该路径随 stage 数增长而省显存，但会静默损坏权重，故默认关闭；确实需要时用 DS_CONFIG=zero2 显式开启。
  DS_CONFIG="${DS_CONFIG:-zero0}"
  # 级联多层融合：视觉塔 hidden_states 索引（逗号分隔，浅→深），空 = 旧单级路径
  FUSION_LAYERS="${FUSION_LAYERS:-6,12,18}"
  # 压缩器是否参与训练：默认 false（只训 LLM LoRA —— 压缩器与视觉塔均冻结）。
  # 基座已含 SFT 训练好的压缩器权重，冻结时 GRPO adapter 仅含 LoRA，评测仍用
  # 基座（含压缩器）+ `--adapters <grpo_ckpt>`；设 true 则恢复
  # 「压缩器全量训练并随 adapter 保存」（queries 是裸 Parameter，LoRA 覆盖不到）。
  TRAIN_COMPRESSOR="${TRAIN_COMPRESSOR:-false}"
  # 视觉敏感 token 重加权（方案 v2 温和版）：默认关闭；S = 正 Δ 内 top-K；γ=1.0
  export BIRADS_VW_ENABLE="${VISION_REWEIGHT:-0}"
  export BIRADS_VW_K="${VISION_VW_K:-0.2}"
  export BIRADS_VW_GAMMA="${VISION_VW_GAMMA:-1.0}"
  export BIRADS_VW_MAX="${VISION_VW_MAX:-2.5}"
  export BIRADS_VW_WARMUP="${VISION_VW_WARMUP:-0}"

  sync_compressor_cfg

  mkdir -p "${OUT_PARENT}"
  cp "${CONFIG_FILE}" "${OUT_PARENT}/compressor.json"   # 配置存档

  # ---------- LoRA 目标模块（与 SFT 一致） ----------
  TARGET_MODULES=(
    q_proj k_proj v_proj o_proj
    gate_proj up_proj down_proj
    in_proj_a in_proj_b in_proj_qkv in_proj_z out_proj
  )
  if [[ "${FREEZE_VIT}" != "true" ]]; then
    TARGET_MODULES+=(linear_fc1 linear_fc2)
  fi

  # 压缩器默认冻结（TRAIN_COMPRESSOR=false）：不传 --modules_to_save，peft 只训
  # TARGET_MODULES 上的 LoRA；设 true 时才把压缩器加入 modules_to_save 全量训练
  MODULES_TO_SAVE_ARGS=()
  if [[ "${TRAIN_COMPRESSOR}" == "true" ]]; then
    MODULES_TO_SAVE_ARGS+=(--modules_to_save birads_compressor)
  fi

  # ---------- GRPO 训练参数 ----------
  RLHF_ARGS=(
    --rlhf_type grpo
    --model "${MODEL_DIR}"           # 基座 = SFT LoRA 合并导出的完整模型（MODEL_DIR 必填）
    --model_type birads_qwen3_5      # 模型注册类型，由插件提供
    --template birads_qwen3_5        # 对话模板类型，与推理保持一致
    --external_plugins "${PLUGIN_FILE}"
    --dataset "${TRAIN_JSONL}"
    --reward_funcs "${REWARD_FUNCS_ARR[@]}"
    --reward_weights "${REWARD_WEIGHTS_ARR[@]}"
    --kl_coef "${KL_COEF}"           # KL 惩罚系数（on-policy 稳定性）
    --remove_unused_columns false    # 保留 nifti/birads 等字段供模板与 reward 使用
    --max_length "${MAX_LENGTH}"     # 输入+输出总长度上限
    --max_completion_length "${MAX_COMPLETION_LENGTH}"  # 生成最大 token 数（CoT）
    --tuner_type lora
    --lora_rank "${LORA_RANK}"
    --lora_alpha "${LORA_RANK}"
    ${MODULES_TO_SAVE_ARGS[@]+"${MODULES_TO_SAVE_ARGS[@]}"}     # 仅 TRAIN_COMPRESSOR=true 时含 --modules_to_save
    --target_modules "${TARGET_MODULES[@]}"
    --torch_dtype bfloat16
    --attn_impl flash_attn
    --gradient_checkpointing true
    --per_device_train_batch_size "${PER_DEVICE_BS}"
    --per_device_eval_batch_size 1
    --gradient_accumulation_steps "${GRAD_ACCUM}"
    --learning_rate "${LR}"
    --warmup_ratio "${WARMUP_RATIO}"
    --lr_scheduler_type cosine
    --num_train_epochs -1            # 由 max_steps 控制
    --max_steps "${MAX_STEPS}"
    --split_dataset_ratio "${SPLIT_RATIO}"
    --eval_steps "${EVAL_STEPS}"
    --save_steps "${SAVE_STEPS}"
    --save_strategy steps
    --save_total_limit 10
    --logging_steps 10
    --num_generations "${NUM_GENERATIONS}"   # GRPO G
    --steps_per_generation "${STEPS_PER_GENERATION}"  # 每轮 rollout 采集数（bs=1 时需 ≥ G 且整除）
    --num_generations_eval 1                 # 训练内 eval 每 prompt 只采 1 路（bs=1 时唯一合法值）
    --temperature "${TEMPERATURE}"
    --enable_thinking true           # CoT 思考模式
    --truncation_strategy delete     # 多模态安全（超长样本重采样）
    --log_completions true           # 保存生成样本便于调试
    --report_to "${REPORT_TO}"
    --deepspeed "${DS_CONFIG}"
    --dataloader_num_workers "${DATALOADER_WORKERS}"
    --output_dir "${OUT_PARENT}"
  )
  # 注：训练端不支持数据集采样参数（rlhf args 无 train_dataset_sample）；
  # 需要小规模训练/冒烟时直接用子集文件做 TRAIN_JSONL（如 head -N 原文件）。
  if [[ -n "${LIMIT}" ]]; then
    echo "[WARN] --limit 仅用于评测阶段，训练按完整 TRAIN_JSONL 执行"
  fi

  if [[ "${SMOKE}" == "1" ]]; then
    RLHF_ARGS+=(
      --max_steps 2
      --save_steps 1
      --eval_steps 1
      --logging_steps 1
      --num_generations 2
      --gradient_accumulation_steps 1
      --per_device_train_batch_size 1
      --dataloader_num_workers 2
      --num_train_epochs 1
    )
    export CUDA_VISIBLE_DEVICES=0
    export NPROC_PER_NODE=1
  fi

  echo "========================================"
  echo "[MODE] train  SMOKE=${SMOKE}"
  echo "[EXP] birads_qwen3_5_2b_grpo  base=${MODEL_DIR}"
  echo "[RL]  reward=${REWARD_FUNCS}  weights=${REWARD_WEIGHTS}  G=${NUM_GENERATIONS}  temp=${TEMPERATURE}"
  echo "[TUN] lora rank=${LORA_RANK}  targets=${#TARGET_MODULES[@]}  freeze_vit=${FREEZE_VIT}  train_compressor=${TRAIN_COMPRESSOR}  modules_to_save=${MODULES_TO_SAVE_ARGS[*]:-无}"
  echo "[TRAIN] GPUs=${NPROC_PER_NODE} (${CUDA_VISIBLE_DEVICES})  bs=${PER_DEVICE_BS}  accum=${GRAD_ACCUM}  lr=${LR}  max_steps=${MAX_STEPS}  save_steps=${SAVE_STEPS}  max_len=${MAX_LENGTH}  max_completion=${MAX_COMPLETION_LENGTH}"
  echo "Output: ${OUT_PARENT}"
  echo "========================================"

  swift rlhf "${RLHF_ARGS[@]}"
  echo "[DONE] 训练完成，输出目录: ${OUT_PARENT}"
}

# ---------- 推理阶段（eval / train_eval） ----------
run_eval() {
  # ---------- checkpoint 定位（默认取最后一个保存的 checkpoint） ----------
  if [[ -z "${CKPT_DIR}" ]]; then
    CKPT_DIR="$(find_latest_checkpoint)"
  fi
  if [[ -z "${CKPT_DIR}" || ! -d "${CKPT_DIR}" ]]; then
    echo "[ERROR] checkpoint 不存在: ${CKPT_DIR}"
    echo "        可执行目录: ${OUT_PARENT}/checkpoint-*"
    exit 1
  fi

  detect_gpus

  # 推理强制 GatedDeltaNet 解码走 torch fallback，绕开 FLA/causal-conv1d kernel 越界写崩溃
  export BIRADS_FORCE_TORCH_GDN=1
  # 禁用 transformers 5.x 推理时自动 torch.compile（dynamo/inductor fork 子进程崩溃）
  export TORCH_COMPILE_DISABLE=1

  # 评测参数（CoT 变体，与 Qwen3.5-2B_sft.sh --variant cot 一致）
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
  ENABLE_THINKING=true
  MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-16}"
  DATALOADER_WORKERS="${DATALOADER_WORKERS:-4}"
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

    # 基座必须用 SFT-merged 模型（GRPO LoRA 相对它训练）+ GRPO adapter
    torchrun --nproc_per_node="${NPROC_PER_NODE}" \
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

  # ---------- 评测（默认 greedy-only 快速单次；--full 全量 pass@1/@4/@8） ----------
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
  local seed_base=$((1000 + RANDOM))  # 采样基准种子（每次运行不同）
  torchrun --nproc_per_node="${NPROC_PER_NODE}" \
    "${PROJECT_ROOT}/code_model_training/scripts/py/eval_passk_multisample.py" \
    --val "${VAL_JSONL}" \
    --ckpt "${CKPT_DIR}" \
    --out "${base_dir}" \
    --k 8 \
    --seed-base "${seed_base}" \
    --model-dir "${MODEL_DIR}" \
    --plugin "${PLUGIN_FILE}" \
    --cfg "${CONFIG_FILE}" \
    --variant cot \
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
