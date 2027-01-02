#!/usr/bin/env bash
# AutoDL 阶段三环境部署脚本：安装 uv + 克隆 openpi（含 LIBERO 子模块）+ 构建训练与仿真双环境
# 用法：bash phase3_openpi_vla/setup_openpi.sh

set -euo pipefail

OPENPI_DIR="/root/autodl-tmp/openpi"
export OPENPI_DATA_HOME="/root/autodl-tmp/openpi_cache"
export HF_HOME="/root/autodl-tmp/hf_cache"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
mkdir -p "${OPENPI_DATA_HOME}" "${HF_HOME}"

echo "=== [1/4] 检查并安装 uv ==="
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

echo "=== [2/4] 克隆 openpi 仓库（含 LIBERO 子模块）到 ${OPENPI_DIR} ==="
if [ ! -d "${OPENPI_DIR}" ]; then
    git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git "${OPENPI_DIR}"
else
    echo "openpi 目录已存在，更新子模块..."
    cd "${OPENPI_DIR}" && git submodule update --init --recursive
fi

cd "${OPENPI_DIR}"

echo "=== [3/4] 构建 openpi 主环境（策略训练与推理服务） ==="
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

echo "=== [4/4] 构建 LIBERO 仿真客户端独立环境 (Python 3.8) ==="
if [ ! -d "examples/libero/.venv" ]; then
    uv venv --python 3.8 examples/libero/.venv
fi
source examples/libero/.venv/bin/activate
uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu113 \
    --index-strategy=unsafe-best-match
uv pip install -e packages/openpi-client
uv pip install -e third_party/libero
deactivate

echo "=== 阶段三 openpi + LIBERO 环境部署完成！ ==="
echo "请确保在运行训练/评测前设置："
echo "  export OPENPI_DATA_HOME=/root/autodl-tmp/openpi_cache"
echo "  export HF_HOME=/root/autodl-tmp/hf_cache"
echo "  export MUJOCO_GL=egl"
