#!/usr/bin/env bash
# 阶段三：一键启动 openpi 策略服务 + 运行 LIBERO 多任务仿真评测
#
# 用法 1（评测官方预训练 pi0.5-LIBERO 基线）：
#   MODE=pretrained TASK_SUITE=libero_spatial NUM_TRIALS=10 bash phase3_openpi_vla/eval_libero.sh
#
# 用法 2（评测自己 LoRA 微调的 pi0 checkpoint）：
#   MODE=checkpoint CKPT_DIR=/root/autodl-tmp/openpi/checkpoints/pi0_libero_low_mem_finetune/pi0_lora_libero/10000 \
#   TASK_SUITE=libero_spatial NUM_TRIALS=10 bash phase3_openpi_vla/eval_libero.sh

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export OPENPI_DATA_HOME="/root/autodl-tmp/openpi_cache"
export HF_HOME="/root/autodl-tmp/hf_cache"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

OPENPI_DIR="/root/autodl-tmp/openpi"
MODE="${MODE:-pretrained}"
CONFIG_NAME="${CONFIG_NAME:-pi0_libero_low_mem_finetune}"
CKPT_DIR="${CKPT_DIR:-}"
TASK_SUITE="${TASK_SUITE:-libero_spatial}"
NUM_TRIALS="${NUM_TRIALS:-10}"
VIDEO_DIR="${VIDEO_DIR:-/root/autodl-tmp/openpi_eval_videos/${MODE}_${TASK_SUITE}}"

mkdir -p "${VIDEO_DIR}"
cd "${OPENPI_DIR}"

# 启动策略服务端（后台）
if [ "${MODE}" = "pretrained" ]; then
    echo "=== 启动官方预训练策略服务 (--env LIBERO) ==="
    uv run scripts/serve_policy.py --env LIBERO > "${VIDEO_DIR}/server.log" 2>&1 &
else
    if [ -z "${CKPT_DIR}" ]; then
        echo "错误：MODE=checkpoint 时必须指定 CKPT_DIR！" >&2
        exit 1
    fi
    echo "=== 启动自定义 LoRA Checkpoint 策略服务 (${CKPT_DIR}) ==="
    uv run scripts/serve_policy.py policy:checkpoint \
        --policy.config="${CONFIG_NAME}" \
        --policy.dir="${CKPT_DIR}" > "${VIDEO_DIR}/server.log" 2>&1 &
fi

SERVER_PID=$!
trap 'echo "=== 关闭策略服务 (PID=${SERVER_PID}) ==="; kill ${SERVER_PID} 2>/dev/null || true' EXIT

echo "等待策略服务在 localhost:8000 就绪（首次加载权重约需 30~90 秒）..."
for i in $(seq 1 180); do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "策略服务异常退出！日志如下：" >&2
        tail -n 40 "${VIDEO_DIR}/server.log" >&2
        exit 1
    fi
    if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', 8000), 1); s.close()" 2>/dev/null; then
        echo "策略服务已就绪！(耗时 ${i}s)"
        break
    fi
    sleep 1
done

echo "=== 启动 LIBERO 仿真客户端评测 (${TASK_SUITE}, 每个任务 ${NUM_TRIALS} 局) ==="
source examples/libero/.venv/bin/activate
export PYTHONPATH="${PYTHONPATH:-}:${OPENPI_DIR}/third_party/libero"

python examples/libero/main.py \
    --args.task-suite-name="${TASK_SUITE}" \
    --args.num-trials-per-task="${NUM_TRIALS}" \
    --args.video-out-path="${VIDEO_DIR}"

echo "=== 评测完成！视频与日志已保存至: ${VIDEO_DIR} ==="
