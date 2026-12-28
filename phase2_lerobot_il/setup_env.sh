#!/usr/bin/env bash
# AutoDL 阶段二环境部署脚本：独立 Conda 环境 (Python 3.12) + LeRobot (ALOHA + Diffusion)
# 用法：bash phase2_lerobot_il/setup_env.sh

set -euo pipefail

ENV_PREFIX="/root/autodl-tmp/conda_envs/lerobot"

echo "=== [1/4] 创建独立 Conda 环境 (Python 3.12): ${ENV_PREFIX} ==="
if [ ! -d "${ENV_PREFIX}" ]; then
    conda create -y -p "${ENV_PREFIX}" python=3.12
else
    echo "环境已存在，跳过创建。"
fi

# 激活环境
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_PREFIX}"

echo "=== [2/4] 安装系统/渲染依赖（若无 root 权限可忽略） ==="
if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq libegl1-mesa-dev libgles2-mesa-dev ffmpeg >/dev/null 2>&1 || true
fi

echo "=== [3/4] 安装 LeRobot (含 aloha 仿真、diffusion 与 training 依赖) ==="
pip install --upgrade pip
pip install "lerobot[aloha,diffusion,training]"

echo "=== [4/4] 冒烟验证（CUDA / MuJoCo EGL / gym-aloha / diffusers） ==="
export MUJOCO_GL=egl
python - <<'PY'
import torch
import diffusers
import gymnasium as gym
import gym_aloha  # noqa: F401

print(f"PyTorch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"diffusers: {diffusers.__version__}")

env = gym.make("gym_aloha/AlohaTransferCube-v0")
obs, info = env.reset(seed=42)
print("AlohaTransferCube-v0 reset OK! obs keys:", list(obs.keys()))
env.close()
PY

echo "=== 环境部署与冒烟验证完成！ ==="
echo "后续使用前请执行："
echo "  conda activate ${ENV_PREFIX}"
echo "  export MUJOCO_GL=egl"
echo "  export HF_ENDPOINT=https://hf-mirror.com   # 如直连 HuggingFace 慢可开启"
