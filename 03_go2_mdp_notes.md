# 03. Unitree Go2 崎岖地形 MDP 源码笔记（IsaacLab v2.1.1）

> 对应任务：`Isaac-Velocity-Rough-Unitree-Go2-v0`  
> 核心源码：
> * 基类：`source/isaaclab_tasks/.../locomotion/velocity/velocity_env_cfg.py`
> * Go2 覆写：`source/isaaclab_tasks/.../locomotion/velocity/config/go2/rough_env_cfg.py`
> * PPO 配置：`source/isaaclab_tasks/.../locomotion/velocity/config/go2/agents/rsl_rl_ppo_cfg.py`

---

## 1. 仿真与控制节拍（类比规控系统）

* **物理步长**：`sim.dt = 0.005s`（**200 Hz**）
* **控制降采样**：`decimation = 4` → 策略推理频率 **50 Hz**（`0.02s/step`）
* **单局时长**：`episode_length_s = 20.0s` → 满局 **1000 步**（训练日志里 `Mean episode length` 趋近 `1000` 即全程不摔倒）
* **课程地形（Curriculum）**：`terrain_levels` 根据机器人走出的距离自动升降地形难度（网格盒子、随机凹凸、台阶、斜坡等）

---

## 2. MDP 五要素拆解

### 2.1 Action（动作空间：12 维）
* `JointPositionActionCfg(scale=0.25, use_default_offset=True)`
* 策略输出 12 维归一化动作 $a \in \mathbb{R}^{12}$，映射到 12 个关节的**目标位置残差**：
  $$q_{\text{target}} = q_{\text{default}} + 0.25 \cdot a$$
* 底层由 PD 控制器把 $q_{\text{target}}$ 转成关节力矩，避免 RL 从零学底层力矩控制。

### 2.2 Observation（观测空间：235 维，`policy` 组）
全部拼接为一个 235 维向量，且训练时开启观测加噪（`enable_corruption = True`）：

| 观测项 | 维度 | 均匀噪声范围 | 说明 |
| :--- | :---: | :---: | :--- |
| `base_lin_vel` | 3 | `[-0.1, 0.1]` | 机身线速度（真机通常难以直接测准，进阶可移入 `critic` 特权组） |
| `base_ang_vel` | 3 | `[-0.2, 0.2]` | IMU 陀螺仪角速度 |
| `projected_gravity` | 3 | `[-0.05, 0.05]` | 重力在机身坐标系下的投影（表征机身倾角） |
| `velocity_commands` | 3 | 无 | 目标速度指令 `(vx, vy, wz)`，每 10s 重采样一次 |
| `joint_pos` | 12 | `[-0.01, 0.01]` | 相对默认站立角的关节位置偏移 |
| `joint_vel` | 12 | `[-1.5, 1.5]` | 关节角速度 |
| `actions` | 12 | 无 | 上一步动作（帮助平滑控制） |
| `height_scan` | 187 | `[-0.1, 0.1]` | 机身下方 `1.6m × 1.0m`、分辨率 `0.1m` 的地形高度网格扫描（`17 × 11 = 187`） |

### 2.3 Reward（奖励函数：Go2 实际生效项）

| 奖励项 | Go2 权重 | 含义 |
| :--- | :---: | :--- |
| `track_lin_vel_xy_exp` | **`+1.5`** | 跟踪目标平面线速度 `(vx, vy)`（指数核，主任务） |
| `track_ang_vel_z_exp` | **`+0.75`** | 跟踪目标偏航角速度 `wz` |
| `lin_vel_z_l2` | `-2.0` | 惩罚机身上下剧烈颠簸 |
| `ang_vel_xy_l2` | `-0.05` | 惩罚机身翻滚/俯仰晃动 |
| `dof_torques_l2` | `-2e-4` | 惩罚关节力矩（节能） |
| `dof_acc_l2` | `-2.5e-7` | 惩罚关节加速度（防抖） |
| `action_rate_l2` | `-0.01` | 惩罚相邻两步动作突变（平滑步态） |
| `feet_air_time` | `+0.01` | 鼓励抬腿腾空时间（避免拖地小碎步；Go2 权重调得很小，基类为 `0.125`） |
| `flat_orientation_l2` | **`0.0`（未启用）** | 机身水平姿态惩罚 |
| `dof_pos_limits` | **`0.0`（未启用）** | 关节接近限位惩罚 |
| `undesired_contacts` | **`None`（被关闭）** | 大腿/非足端磕碰惩罚 |

### 2.4 Termination（终止条件）
* `time_out`：跑满 20 秒（1000 步）正常结束。
* `base_contact`：机身 `base` 接触力超过 `1.0 N`（摔倒/趴地）提前终止。

### 2.5 Event（域随机化 DR —— 关键发现！）
查看 `rough_env_cfg.py` 后发现，**官方 Go2 Baseline 其实关闭了大部分关键 DR**：

| 事件项 | 触发时机 | Go2 默认配置 | 实际状态 |
| :--- | :---: | :--- | :---: |
| `add_base_mass` | `startup` | `(-1.0, 3.0)` kg | ✅ 已开启 |
| `physics_material` | `startup` | 静摩擦 `(0.8, 0.8)`，动摩擦 `(0.6, 0.6)` | ⚠️ **区间退化为定值，未随机！** |
| `base_com` | `startup` | `None` | ❌ **被关闭（无质心偏移）** |
| `base_external_force_torque` | `reset` | `force=(0,0), torque=(0,0)` | ❌ **实际为 0** |
| `push_robot` | `interval` | `None` | ❌ **被关闭（无行进间随机推搡）** |
| `reset_robot_joints` | `reset` | `position_range=(1.0, 1.0)` | ⚠️ **初始关节未随机** |

---

## 3. PPO 训练超参要点（`rsl_rl_ppo_cfg.py`）
* **网络**：Actor & Critic 均为 `[512, 256, 128]` + `ELU` 激活。
* **采样与 Batch**：`4096 envs × 24 steps = 98,304` 步/轮；每轮更新 `5 epochs × 4 mini_batches`。
* **核心工程技巧**：`schedule="adaptive"` + `desired_kl=0.01`（根据 KL 散度动态调整学习率）。

---

## 4. 后续调参 & 域随机化对比实验设计建议
因为官方 Baseline 几乎没开真实 DR（摩擦定死、推力关闭、质心关闭），正好可以设计高含金量的对照实验：
1. **实验组 A（Reward Shaping）**：
   * 提高 `feet_air_time`（如 `0.01 → 0.25`）、启用 `flat_orientation_l2`（如 `-1.0`）或增大 `action_rate_l2`（如 `-0.01 → -0.05`），观察步态抬腿高度、机身平稳度与能耗的 trade-off。
2. **实验组 B（强 Domain Randomization）**：
   * 真正打开摩擦随机 `(0.3, 1.2)` + 行进间推力干扰 `push_robot`（每 8–12s 给机身随机速度冲击 `±0.5 m/s`）+ 质心偏移 `base_com`；
   * 在**强扰动测试场景**（低摩擦冰面 + 持续推搡）下，对拍「Baseline vs. 强 DR 策略」的存活率与速度跟踪误差（完美复刻你在 `AP` 里的“对拍评测”思路！）。
