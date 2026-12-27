#!/usr/bin/env bash
# 阶段二 · 实验 1：ACT 在 ALOHA Transfer Cube (50 条人类演示) 上的训练脚本
# 建议在 AutoDL 的 tmux 会话中运行：
#   tmux new -s phase2_act
#   conda activate /root/autodl-tmp/conda_envs/lerobot
#   bash phase2_lerobot_il/train_act.sh

set -euo pipefail

export MUJOCO_GL=egl
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

STEPS="${STEPS:-100000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
EVAL_FREQ="${EVAL_FREQ:-20000}"
SAVE_FREQ="${SAVE_FREQ:-20000}"
SEED="${SEED:-42}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/lerobot_outputs/act_aloha_transfer_cube}"

echo "=== 启动 ACT 训练 ==="
echo "  Dataset   : lerobot/aloha_sim_transfer_cube_human"
echo "  Env       : aloha (AlohaTransferCube-v0)"
echo "  Steps     : ${STEPS}, Batch: ${BATCH_SIZE}, Seed: ${SEED}"
echo "  Output Dir: ${OUT_DIR}"

lerobot-train \
    --dataset.repo_id=lerobot/aloha_sim_transfer_cube_human \
    --policy.type=act \
    --policy.push_to_hub=false \
    --env.type=aloha \
    --env.task=AlohaTransferCube-v0 \
    --steps="${STEPS}" \
    --batch_size="${BATCH_SIZE}" \
    --env_eval_freq="${EVAL_FREQ}" \
    --save_freq="${SAVE_FREQ}" \
    --eval.n_episodes=50 \
    --eval.batch_size=10 \
    --seed="${SEED}" \
    --trackio.enable=false \
    --output_dir="${OUT_DIR}" \
    --job_name=act_aloha_transfer_cube
