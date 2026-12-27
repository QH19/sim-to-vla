#!/usr/bin/env python3
"""
阶段二统一对照评测脚本：在相同的 AlohaTransferCube-v0 仿真环境与固定 seed 下，
调用 lerobot-eval 评测 ACT 与 Diffusion Policy 的 checkpoint，并将关键指标汇总写入 JSONL。

用法示例（在 AutoDL 的 lerobot 环境中运行）：
  export MUJOCO_GL=egl
  python phase2_lerobot_il/eval_compare.py \
      --label ACT \
      --policy_path /root/autodl-tmp/lerobot_outputs/act_aloha_transfer_cube/checkpoints/last/pretrained_model \
      --n_episodes 50 --seed 42

  python phase2_lerobot_il/eval_compare.py \
      --label DiffusionPolicy \
      --policy_path /root/autodl-tmp/lerobot_outputs/diffusion_aloha_transfer_cube/checkpoints/last/pretrained_model \
      --n_episodes 50 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified ALOHA evaluation runner for ACT vs. Diffusion Policy")
    parser.add_argument("--label", type=str, required=True, help="Policy label (e.g. ACT, DiffusionPolicy)")
    parser.add_argument("--policy_path", type=str, required=True, help="Path to pretrained_model directory")
    parser.add_argument("--env_type", type=str, default="aloha")
    parser.add_argument("--env_task", type=str, default="AlohaTransferCube-v0")
    parser.add_argument("--n_episodes", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--eval_dir",
        type=str,
        default="/root/autodl-tmp/lerobot_outputs/eval_compare",
        help="Directory where lerobot-eval writes eval_info.json and rollout videos",
    )
    parser.add_argument(
        "--results_jsonl",
        type=str,
        default="phase2_lerobot_il/results/compare_results.jsonl",
        help="Path to append structured comparison metrics",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.eval_dir) / f"{args.label}_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")

    cmd = [
        "lerobot-eval",
        f"--policy.path={args.policy_path}",
        f"--env.type={args.env_type}",
        f"--env.task={args.env_task}",
        f"--eval.n_episodes={args.n_episodes}",
        f"--eval.batch_size={args.batch_size}",
        f"--seed={args.seed}",
        f"--output_dir={out_dir}",
    ]

    print(f"=== Running evaluation for [{args.label}] ===")
    print("Command:", " ".join(cmd))

    t0 = time.perf_counter()
    subprocess.run(cmd, env=env, check=True)
    wall_s = time.perf_counter() - t0

    eval_info_path = out_dir / "eval_info.json"
    if not eval_info_path.exists():
        raise FileNotFoundError(f"Expected {eval_info_path} not found after lerobot-eval")

    with eval_info_path.open("r", encoding="utf-8") as f:
        eval_info = json.load(f)

    overall = eval_info.get("overall", eval_info)
    record = {
        "label": args.label,
        "env_task": args.env_task,
        "seed": args.seed,
        "n_episodes": args.n_episodes,
        "pc_success": round(float(overall.get("pc_success", 0.0)), 2),
        "avg_sum_reward": round(float(overall.get("avg_sum_reward", 0.0)), 3),
        "avg_max_reward": round(float(overall.get("avg_max_reward", 0.0)), 3),
        "eval_s": round(float(overall.get("eval_s", wall_s)), 2),
        "wall_s": round(wall_s, 2),
        "policy_path": args.policy_path,
        "eval_dir": str(out_dir),
    }

    results_path = Path(args.results_jsonl)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("=== Evaluation Summary ===")
    print(json.dumps(record, ensure_ascii=False, indent=2))
    print(f"Appended to: {results_path}")


if __name__ == "__main__":
    main()
