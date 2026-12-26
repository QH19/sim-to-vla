"""Plot Phase 1 Unitree Go2 OOD stress-test comparison chart from ood_results.jsonl."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    jsonl_path = repo_root / "phase1_isaac_rl" / "results" / "ood_results.jsonl"
    out_path = repo_root / "assets" / "phase1" / "phase1_go2_ood_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    scenarios = ["nominal", "slippery", "heavy_push", "extreme"]
    scenario_labels = ["Nominal\n(Standard)", "Slippery\n(Ice 0.15-0.25)", "Heavy Push\n(+-0.8 m/s)", "Extreme\n(Combined OOD)"]
    policies = ["Baseline", "RewardShaping", "StrongDR"]
    policy_names = ["Baseline (Official)", "Exp A: Reward Shaping", "Exp B: Strong DR"]
    colors = ["#5B8FF9", "#F6BD16", "#5AD8A6"]

    lookup = {(r["label"], r["scenario"]): r for r in records}

    plt.rcParams["axes.edgecolor"] = "#CCCCCC"
    plt.rcParams["axes.linewidth"] = 0.8
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    x = np.arange(len(scenarios))
    width = 0.25

    # Panel 1: Survival Rate (%)
    ax = axes[0]
    for i, (pol, name, col) in enumerate(zip(policies, policy_names, colors)):
        vals = [lookup[(pol, sc)]["survival_rate_pct"] for sc in scenarios]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=col, edgecolor="white", linewidth=0.7)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.5,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if (pol == "StrongDR" and v > 70) else "normal",
                color="#222222",
            )
    ax.set_title("20s Survival Rate Across OOD Scenarios (Higher is Better)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_ylabel("Survival Rate (%)", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(scenario_labels, fontsize=9.5)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 2: Mean Action Rate L2
    ax = axes[1]
    for i, (pol, name, col) in enumerate(zip(policies, policy_names, colors)):
        vals = [lookup[(pol, sc)]["mean_action_rate_l2"] for sc in scenarios]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=col, edgecolor="white", linewidth=0.7)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.05,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if pol == "RewardShaping" else "normal",
                color="#222222",
            )
    ax.set_title("Mean Action Rate L2 / Gait Smoothness (Lower is Smoother)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_ylabel("Mean Action Rate L2", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(scenario_labels, fontsize=9.5)
    ax.set_ylim(0, 3.3)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(
        "Unitree Go2 Rough-Terrain RL: Baseline vs. Reward Shaping vs. Strong DR (512 envs, seed=42)",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, bbox_inches="tight", dpi=180)
    print(f"Saved chart to: {out_path}")


if __name__ == "__main__":
    main()
