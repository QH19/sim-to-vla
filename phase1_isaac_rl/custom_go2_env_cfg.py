"""Custom Unitree Go2 Rough-Terrain Env & PPO Configs for Phase 1 Experiments.

Experiments:
- Exp A (Reward Shaping): Isaac-Velocity-Rough-Unitree-Go2-RewardShaping-v0
- Exp B (Strong DR):      Isaac-Velocity-Rough-Unitree-Go2-StrongDR-v0
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2RoughPPORunnerCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import (
    UnitreeGo2RoughEnvCfg,
)


# ---------------------------------------------------------------------------
# Experiment A: Reward Shaping (Gait & Stability Tuning)
# ---------------------------------------------------------------------------
@configclass
class UnitreeGo2RewardShapingEnvCfg(UnitreeGo2RoughEnvCfg):
    """Exp A: Encourage clearer foot clearance, flatter base, and smoother actions."""

    def __post_init__(self):
        super().__post_init__()

        # 1. Encourage clearer foot lifting (Baseline: 0.01 -> 0.25)
        self.rewards.feet_air_time.weight = 0.25
        # 2. Penalize body tilt / roll-pitch deviation (Baseline: 0.0 -> -1.0)
        self.rewards.flat_orientation_l2.weight = -1.0
        # 3. Slightly stronger action smoothness penalty (Baseline: -0.01 -> -0.02)
        self.rewards.action_rate_l2.weight = -0.02


@configclass
class UnitreeGo2RewardShapingPPORunnerCfg(UnitreeGo2RoughPPORunnerCfg):
    """PPO runner config for Exp A (separate TensorBoard log folder)."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rough_reward_shaping"


# ---------------------------------------------------------------------------
# Experiment B: Strong Domain Randomization (Sim-to-Real Robustness)
# ---------------------------------------------------------------------------
@configclass
class UnitreeGo2StrongDREnvCfg(UnitreeGo2RoughEnvCfg):
    """Exp B: Enable friction DR, base CoM shift, joint init DR, and interval pushes."""

    def __post_init__(self):
        super().__post_init__()

        # 1. Truly randomize foot/body friction (Baseline was locked at 0.8 / 0.6)
        self.events.physics_material.params["static_friction_range"] = (0.3, 1.2)
        self.events.physics_material.params["dynamic_friction_range"] = (0.3, 1.2)
        self.events.physics_material.params["make_consistent"] = True

        # 2. Re-enable base Center-of-Mass (CoM) randomization (Baseline: None)
        self.events.base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01)},
            },
        )

        # 3. Re-enable random velocity pushes during locomotion (Baseline: None)
        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(8.0, 12.0),
            params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
        )

        # 4. Mild initial joint position randomization on reset (Baseline: (1.0, 1.0))
        self.events.reset_robot_joints.params["position_range"] = (0.8, 1.2)


@configclass
class UnitreeGo2StrongDRPPORunnerCfg(UnitreeGo2RoughPPORunnerCfg):
    """PPO runner config for Exp B (separate TensorBoard log folder)."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "unitree_go2_rough_strong_dr"
