#!/usr/bin/env bash
# 阶段三：在单卡 (32GB+) 上运行 pi0_libero_low_mem_finetune (LoRA 微调)
# 建议在 AutoDL 的 tmux 会话中运行：
#   tmux new -s phase3_pi0
#   bash phase3_openpi_vla/train_pi0_lora_libero.sh

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export OPENPI_DATA_HOME="/root/autodl-tmp/openpi_cache"
export HF_HOME="/root/autodl-tmp/hf_cache"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"

OPENPI_DIR="/root/autodl-tmp/openpi"
CONFIG_NAME="${CONFIG_NAME:-pi0_libero_low_mem_finetune}"
EXP_NAME="${EXP_NAME:-pi0_lora_libero}"
STEPS="${STEPS:-10000}"

cd "${OPENPI_DIR}"

echo "=== [1/2] 计算 LIBERO 数据集归一化统计量 (${CONFIG_NAME}) ==="
uv run scripts/compute_norm_stats.py --config-name "${CONFIG_NAME}"

echo "=== [2/2] 启动 pi0 LoRA 微调 ==="
echo "  Config : ${CONFIG_NAME}"
echo "  Exp    : ${EXP_NAME}"
echo "  Steps  : ${STEPS}"

uv run scripts/train.py "${CONFIG_NAME}" \
    --exp-name="${EXP_NAME}" \
    --num_train_steps="${STEPS}" \
    --save_interval=2500 \
    --wandb_enabled=False \
    --overwrite
