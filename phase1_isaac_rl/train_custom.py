"""Thin launcher that registers custom Phase 1 Go2 tasks and delegates to IsaacLab's train.py.

Usage on AutoDL (inside /root/autodl-tmp/IsaacLab):
    ./isaaclab.sh -p /root/autodl-tmp/sim-to-vla/phase1_isaac_rl/train_custom.py \
        --task Isaac-Velocity-Rough-Unitree-Go2-StrongDR-v0 \
        --num_envs 4096 --max_iterations 1500 --headless

    ./isaaclab.sh -p /root/autodl-tmp/sim-to-vla/phase1_isaac_rl/train_custom.py \
        --task Isaac-Velocity-Rough-Unitree-Go2-RewardShaping-v0 \
        --num_envs 4096 --max_iterations 1500 --headless
"""

import os
import runpy
import sys
from pathlib import Path

import gymnasium as gym

# Make custom_go2_env_cfg importable via string entry points (lazy-loaded after SimulationApp starts)
SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def register_custom_tasks() -> None:
    """Register Exp A and Exp B tasks with lazy string entry points."""
    tasks = [
        (
            "Isaac-Velocity-Rough-Unitree-Go2-RewardShaping-v0",
            "custom_go2_env_cfg:UnitreeGo2RewardShapingEnvCfg",
            "custom_go2_env_cfg:UnitreeGo2RewardShapingPPORunnerCfg",
        ),
        (
            "Isaac-Velocity-Rough-Unitree-Go2-StrongDR-v0",
            "custom_go2_env_cfg:UnitreeGo2StrongDREnvCfg",
            "custom_go2_env_cfg:UnitreeGo2StrongDRPPORunnerCfg",
        ),
    ]
    for task_id, env_cfg_ep, ppo_cfg_ep in tasks:
        if task_id not in gym.envs.registry:
            gym.register(
                id=task_id,
                entry_point="isaaclab.envs:ManagerBasedRLEnv",
                disable_env_checker=True,
                kwargs={
                    "env_cfg_entry_point": env_cfg_ep,
                    "rsl_rl_cfg_entry_point": ppo_cfg_ep,
                },
            )


if __name__ == "__main__":
    register_custom_tasks()
    isaaclab_root = Path(os.environ.get("ISAACLAB_PATH", "/root/autodl-tmp/IsaacLab"))
    train_script = isaaclab_root / "scripts/reinforcement_learning/rsl_rl/train.py"
    if not train_script.exists():
        raise FileNotFoundError(
            f"Cannot find IsaacLab train.py at {train_script}. "
            "Set ISAACLAB_PATH env var if your IsaacLab is in a different directory."
        )
    train_dir = str(train_script.parent)
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)
    runpy.run_path(str(train_script), run_name="__main__")
