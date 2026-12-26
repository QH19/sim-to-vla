"""Unified OOD Stress-Test Evaluation Script for Phase 1 Unitree Go2 Policies.

Evaluates any rsl_rl checkpoint (Baseline, Exp A Reward Shaping, Exp B Strong DR)
under identical seeds and controlled stress-test scenarios:
  - nominal    : standard friction (0.8 / 0.6), no pushes
  - slippery   : low-friction ice surface (0.20 ~ 0.25 / 0.15 ~ 0.20)
  - heavy_push : strong interval pushes (+-0.8 m/s every 4~6 s)
  - extreme    : slippery + heavy pushes + CoM shift combined

Usage on AutoDL (inside /root/autodl-tmp/IsaacLab):
    ./isaaclab.sh -p /root/autodl-tmp/sim-to-vla/phase1_isaac_rl/eval_ood.py \
        --checkpoint /root/autodl-tmp/IsaacLab/logs/rsl_rl/unitree_go2_rough/2026-12-20_17-51-39/model_1499.pt \
        --scenario heavy_push --num_envs 512 --num_steps 1000 --seed 42 --headless
"""

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

# Parse CLI args before launching Isaac Sim
parser = argparse.ArgumentParser(description="OOD Stress-Test Evaluator for Unitree Go2.")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to rsl_rl model_*.pt checkpoint.")
parser.add_argument(
    "--scenario",
    type=str,
    default="nominal",
    choices=["nominal", "slippery", "heavy_push", "extreme"],
    help="Stress-test scenario.",
)
parser.add_argument("--num_envs", type=int, default=512, help="Number of parallel evaluation environments.")
parser.add_argument("--num_steps", type=int, default=1000, help="Evaluation horizon in control steps (1000 = 20s).")
parser.add_argument("--seed", type=int, default=42, help="Fixed random seed for fair A/B comparison.")
parser.add_argument("--label", type=str, default="", help="Optional policy label for display (e.g. Baseline, StrongDR).")
parser.add_argument("--output_json", type=str, default="", help="Optional path to append JSON metrics.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Launch Isaac Sim
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows after SimulationApp is initialized."""

import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2RoughPPORunnerCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import (
    UnitreeGo2RoughEnvCfg,
)


def build_eval_env_cfg(scenario: str, num_envs: int, seed: int, device: str) -> UnitreeGo2RoughEnvCfg:
    """Build a controlled stress-test environment configuration."""
    cfg = UnitreeGo2RoughEnvCfg()
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.sim.device = device

    # Fixed uniform terrain grid (disable curriculum drift during evaluation)
    cfg.scene.terrain.max_init_terrain_level = None
    if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
    cfg.curriculum.terrain_levels = None

    # Clean observations during evaluation
    cfg.observations.policy.enable_corruption = False

    # Base reset: no initial external force/torque, standard joint init
    cfg.events.base_external_force_torque = None
    cfg.events.push_robot = None
    cfg.events.base_com = None

    if scenario == "nominal":
        cfg.events.physics_material.params["static_friction_range"] = (0.8, 0.8)
        cfg.events.physics_material.params["dynamic_friction_range"] = (0.6, 0.6)
        cfg.events.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)

    elif scenario == "slippery":
        cfg.events.physics_material.params["static_friction_range"] = (0.20, 0.25)
        cfg.events.physics_material.params["dynamic_friction_range"] = (0.15, 0.20)
        cfg.events.physics_material.params["make_consistent"] = True
        cfg.events.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)

    elif scenario == "heavy_push":
        cfg.events.physics_material.params["static_friction_range"] = (0.8, 0.8)
        cfg.events.physics_material.params["dynamic_friction_range"] = (0.6, 0.6)
        cfg.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(4.0, 6.0),
            params={"velocity_range": {"x": (-0.8, 0.8), "y": (-0.8, 0.8)}},
        )

    elif scenario == "extreme":
        cfg.events.physics_material.params["static_friction_range"] = (0.20, 0.30)
        cfg.events.physics_material.params["dynamic_friction_range"] = (0.15, 0.25)
        cfg.events.physics_material.params["make_consistent"] = True
        cfg.events.add_base_mass.params["mass_distribution_params"] = (-1.0, 3.0)
        cfg.events.base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01)},
            },
        )
        cfg.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(5.0, 7.0),
            params={"velocity_range": {"x": (-0.7, 0.7), "y": (-0.7, 0.7)}},
        )

    return cfg


def main() -> None:
    ckpt_path = Path(args_cli.checkpoint).expanduser().resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg = build_eval_env_cfg(args_cli.scenario, args_cli.num_envs, args_cli.seed, device)
    agent_cfg = UnitreeGo2RoughPPORunnerCfg()
    agent_cfg.seed = args_cli.seed

    raw_env = ManagerBasedRLEnv(cfg=env_cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)

    # Load trained policy
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    ppo_runner.load(str(ckpt_path))
    policy = ppo_runner.get_inference_policy(device=device)

    obs, _ = env.get_observations()
    num_envs = raw_env.num_envs
    robot = raw_env.scene["robot"]

    # Track per-env survival (whether it has ever fallen via non-timeout termination)
    has_fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)
    survival_steps = torch.full((num_envs,), float(args_cli.num_steps), device=device)

    vel_xy_sq_err_sum = 0.0
    vel_yaw_sq_err_sum = 0.0
    action_rate_sum = 0.0
    alive_count_sum = 0.0
    prev_actions = None

    with torch.inference_mode():
        for step in range(args_cli.num_steps):
            actions = policy(obs)
            obs, _, dones, extras = env.step(actions)

            alive_mask = ~has_fallen
            alive_count = alive_mask.sum().item()
            if alive_count > 0:
                cmd = raw_env.command_manager.get_command("base_velocity")
                vel_xy_err = torch.sum(
                    torch.square(cmd[alive_mask, :2] - robot.data.root_lin_vel_b[alive_mask, :2]), dim=1
                )
                vel_yaw_err = torch.square(cmd[alive_mask, 2] - robot.data.root_ang_vel_b[alive_mask, 2])
                vel_xy_sq_err_sum += vel_xy_err.sum().item()
                vel_yaw_sq_err_sum += vel_yaw_err.sum().item()
                if prev_actions is not None:
                    act_diff = torch.sum(torch.square(actions[alive_mask] - prev_actions[alive_mask]), dim=1)
                    action_rate_sum += act_diff.sum().item()
                alive_count_sum += alive_count

            prev_actions = actions.clone()

            # Check non-timeout terminations (base_contact fall)
            time_outs = extras.get("time_outs", torch.zeros_like(dones))
            fallen_now = (dones.bool()) & (~time_outs.bool())
            newly_fallen = fallen_now & (~has_fallen)
            if newly_fallen.any():
                survival_steps[newly_fallen] = float(step + 1)
                has_fallen |= newly_fallen

    survival_rate = (~has_fallen).float().mean().item() * 100.0
    mean_survival_steps = survival_steps.mean().item()
    vel_xy_rmse = (vel_xy_sq_err_sum / max(alive_count_sum, 1.0)) ** 0.5
    vel_yaw_rmse = (vel_yaw_sq_err_sum / max(alive_count_sum, 1.0)) ** 0.5
    mean_action_rate = action_rate_sum / max(alive_count_sum, 1.0)

    label = args_cli.label or ckpt_path.parent.parent.name
    metrics = {
        "label": label,
        "scenario": args_cli.scenario,
        "seed": args_cli.seed,
        "num_envs": num_envs,
        "num_steps": args_cli.num_steps,
        "survival_rate_pct": round(survival_rate, 2),
        "mean_survival_steps": round(mean_survival_steps, 1),
        "vel_xy_rmse": round(vel_xy_rmse, 4),
        "vel_yaw_rmse": round(vel_yaw_rmse, 4),
        "mean_action_rate_l2": round(mean_action_rate, 4),
        "checkpoint": str(ckpt_path),
    }

    print("\n" + "=" * 78)
    print(f"[OOD EVAL] Policy: {label} | Scenario: {args_cli.scenario} | Seed: {args_cli.seed}")
    print("=" * 78)
    print(f"  Survival Rate (no fall in {args_cli.num_steps} steps) : {metrics['survival_rate_pct']:6.2f} %")
    print(f"  Mean Survival Steps                      : {metrics['mean_survival_steps']:6.1f} / {args_cli.num_steps}")
    print(f"  Linear Velocity XY RMSE                  : {metrics['vel_xy_rmse']:6.4f} m/s")
    print(f"  Angular Velocity Yaw RMSE                : {metrics['vel_yaw_rmse']:6.4f} rad/s")
    print(f"  Mean Action Rate L2                      : {metrics['mean_action_rate_l2']:6.4f}")
    print("-" * 78)
    print(
        f"| {label} | {args_cli.scenario} | {metrics['survival_rate_pct']:.2f}% "
        f"| {metrics['mean_survival_steps']:.1f} | {metrics['vel_xy_rmse']:.4f} "
        f"| {metrics['vel_yaw_rmse']:.4f} | {metrics['mean_action_rate_l2']:.4f} |"
    )
    print("=" * 78 + "\n")

    if args_cli.output_json:
        out_path = Path(args_cli.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(metrics, ensure_ascii=False) + "\n")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
