#!/usr/bin/env python3
"""
读取 phase2_lerobot_il/results/compare_results.jsonl，
生成阶段二 ACT vs. Diffusion Policy 对比图：assets/phase2/phase2_aloha_act_vs_diffusion.png

本地运行（Windows）：
  D:\\miniconda3\\envs\\tf211\\python.exe phase2_lerobot_il/plot_compare.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS_PATH = Path("phase2_lerobot_il/results/compare_results.jsonl")
OUT_PNG = Path("assets/phase2/phase2_aloha_act_vs_diffusion.png")


def load_latest_by_label(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")
    latest: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            latest[row["label"]] = row
    return list(latest.values())


def main() -> None:
    rows = load_latest_by_label(RESULTS_PATH)
    if not rows:
        raise ValueError("No records found in compare_results.jsonl")

    labels = [r["label"] for r in rows]
    success = [r["pc_success"] for r in rows]
    max_rew = [r["avg_max_reward"] for r in rows]
    eval_s = [r["eval_s"] for r in rows]

    colors = ["#2563EB", "#EA580C", "#16A34A", "#7C3AED"][: len(rows)]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=160)
    fig.suptitle("Phase 2: ALOHA Transfer Cube — ACT vs. Diffusion Policy (50 Episodes)", fontsize=13, fontweight="bold")

    # 1. Success Rate (%)
    bars0 = axes[0].bar(x, success, color=colors, width=0.52)
    axes[0].set_title("Success Rate (%) ↑")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 108)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars0, success):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold")

    # 2. Average Max Reward (0~4 for AlohaTransferCube)
    bars1 = axes[1].bar(x, max_rew, color=colors, width=0.52)
    axes[1].set_title("Avg Max Reward (0–4) ↑")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0, 4.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars1, max_rew):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", va="bottom", fontweight="bold")

    # 3. Total Eval Time (s, lower is faster)
    bars2 = axes[2].bar(x, eval_s, color=colors, width=0.52)
    axes[2].set_title("50-Ep Eval Time (s) ↓")
    axes[2].set_xticks(x, labels)
    axes[2].set_ylim(0, max(eval_s) * 1.22 if max(eval_s) > 0 else 10)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars2, eval_s):
        axes[2].text(b.get_x() + b.get_width() / 2, v + max(eval_s) * 0.03, f"{v:.1f}s", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, bbox_inches="tight")
    print(f"Saved comparison chart to: {OUT_PNG}")


if __name__ == "__main__":
    main()
