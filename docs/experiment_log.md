# 实验记录日志（Experiment Log）

> 用于沉淀各阶段的训练命令、关键超参改动、核心指标对比与踩坑排错记录，方便复盘与简历整理。

---

## 记录模板

### [YYYY-MM-DD] 阶段X - 实验名称
* **环境/版本**：GPU 型号 / Docker 镜像或开源仓库 commit hash
* **运行命令**：
  ```bash
  # 完整启动命令
  ```
* **关键改动 / 超参**：
  * ...
* **指标与现象**：
  * ...
* **踩坑与解决方案**：
  * ...
* **产出文件**：`assets/xxx.gif` / `assets/xxx.png`

---

### [2026-12-20] 阶段一 - Unitree Go2 Rough Baseline（官方默认配置）
* **Run ID**：`2026-12-20_17-51-39`
* **环境/版本**：AutoDL `RTX 4090 (24GB)` / `Isaac Sim 4.5.0` / `IsaacLab v2.1.1` / `PyTorch 2.7.0+cu128` / `rsl_rl` PPO
* **运行命令**：
  ```bash
  ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Rough-Unitree-Go2-v0 \
    --num_envs 4096 \
    --max_iterations 1500 \
    --headless
  ```
* **关键配置说明**（详见 [03_go2_mdp_notes.md](03_go2_mdp_notes.md)）：
  * 控制频率 50 Hz（`sim.dt=0.005`, `decimation=4`），单局 1000 步（20s）
  * 观测 235 维（含 187 维 `height_scan`），动作 12 维关节位置残差（`scale=0.25`）
  * **DR 状态**：官方默认仅启用 `add_base_mass=(-1.0, 3.0)` 和观测加噪；摩擦随机化区间退化为定值（`static=0.8, dynamic=0.6`），`push_robot` 和 `base_com` 均为 `None`
* **核心指标（step 0 → 1499，直接从 TensorBoard API 拉取）**：

| 指标 | Step 0 | Step 1499 |
| :--- | :---: | :---: |
| `Train/mean_reward` | `-0.5164` | **`22.6267`** |
| `Train/mean_episode_length` | `12.97` | **`954.73`**（满分 1000） |
| `Curriculum/terrain_levels` | `3.53` | **`5.73`** |
| `Episode_Reward/track_lin_vel_xy_exp` | `0.0044` | **`1.2085`**（上限权重 1.5） |
| `Episode_Reward/track_ang_vel_z_exp` | `0.0032` | **`0.5704`**（上限权重 0.75） |
| `Metrics/base_velocity/error_vel_xy` | `0.0171` | `0.3908` |
| `Metrics/base_velocity/error_vel_yaw` | `0.0178` | `0.4360` |
| `Episode_Reward/lin_vel_z_l2` | `-0.0157` | `-0.0361` |
| `Episode_Reward/action_rate_l2` | `-0.0030` | `-0.1279` |
| `Policy/mean_noise_std` | `1.0001` | `0.6174` |
| `Episode_Termination/time_out` | `3.8333` | `3.5417` |
| `Episode_Termination/base_contact` | `0.0000` | `0.3333` |

* **结论与下一步**：
  * 官方 Baseline 完整跑满 1500 轮并良好收敛：平均存活时长达 **955/1000 步**，地形课程等级升至 **5.73**，速度跟踪奖励达权重上限约 76–80%。
  * 下一步：基于此干净 Baseline 设计 **Reward Shaping** 与 **强 Domain Randomization（摩擦随机 + `push_robot` + `base_com`）** 对拍实验。
* **踩坑与解决方案**：
  * 终端断开未用 `tmux` → 后续长训练统一放 `tmux` 会话中执行（参考 `tmux常用指令.md`）。
  * VS Code Remote-SSH 文件树转圈与 `6006` 端口转发失效 → 关闭 `Remote.SSH: Use Exec Server` 后恢复。
