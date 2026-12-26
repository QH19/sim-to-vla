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
  * 下一步：基于此干净 Baseline 设计 **Reward Shaping** 与 **强 Domain Randomization（摩擦随机 + `push_robot` + `base_com`）** 对比实验。
* **踩坑与解决方案**：
  * 终端断开未用 `tmux` → 后续长训练统一放 `tmux` 会话中执行（参考 `tmux常用指令.md`）。
  * VS Code Remote-SSH 文件树转圈与 `6006` 端口转发失效 → 关闭 `Remote.SSH: Use Exec Server` 后恢复。

---

### [2026-12-26] 阶段一 - 实验 B：Unitree Go2 强 Domain Randomization（StrongDR）+ OOD 定量对照评测
* **Run ID**：`2026-12-26_13-01-05`
* **环境/版本**：AutoDL `RTX 4080 (32GB vGPU)` / `Isaac Sim 4.5.0` / `IsaacLab v2.1.1` / `PyTorch 2.7.0+cu128` / `rsl_rl` PPO（耗时 `01:39:58`，`~24,986 steps/s`）
* **运行命令**：
  ```bash
  ./isaaclab.sh -p /root/autodl-tmp/sim-to-vla/phase1_isaac_rl/train_custom.py \
    --task Isaac-Velocity-Rough-Unitree-Go2-StrongDR-v0 \
    --num_envs 4096 --max_iterations 1500 --headless
  ```
* **关键改动（相对 Baseline，见 `phase1_isaac_rl/custom_go2_env_cfg.py`）**：
  * `physics_material`：静/动摩擦区间从定值 `(0.8, 0.8)/(0.6, 0.6)` 放开为 **`(0.3, 1.2)`**（`make_consistent=True`）
  * `base_com`：重新启用质心偏移（`x/y ∈ [-0.05, 0.05]m, z ∈ [-0.01, 0.01]m`）
  * `push_robot`：重新启用行进间随机速度冲击（每 `8~12s` 施加 `x/y ∈ [-0.5, 0.5] m/s`）
  * `reset_robot_joints`：初始关节缩放从 `(1.0, 1.0)` 放开为 `(0.8, 1.2)`
* **训练终点指标（Step 1499）**：
  * `Mean reward`：`21.45`（Baseline `22.63`，因训练场更恶劣略低属正常）
  * `Mean episode length`：**`960.64 / 1000`**（高于 Baseline 的 `954.73`）
  * `Curriculum/terrain_levels`：`5.48`（Baseline `5.73`）
  * `track_lin_vel_xy_exp`：`1.2065`（与 Baseline `1.2085` 持平）；`error_vel_xy`：`0.3663`（低于 Baseline `0.3908`）

#### OOD 压力测试定量对照评测（`eval_ood.py`，`seed=42`，`num_envs=512`，`1000 steps = 20s`）
原始数据归档：`phase1_isaac_rl/results/ood_results.jsonl`

| 测试场景 (`scenario`) | 策略 | 存活率 (%) | 平均存活步数 (/1000) | 线速度 XY RMSE (m/s) | 偏航 Yaw RMSE (rad/s) | 动作平滑度 L2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`nominal`**（正常摩擦 `0.8/0.6`，无推搡） | Baseline | **94.92%** | **979.3** | **0.2791** | **0.1978** | **1.6811** |
| | StrongDR | 92.38% (-2.54%) | 967.8 | 0.3198 | 0.2185 | 1.7778 |
| **`slippery`**（冰面摩擦 `0.20~0.25 / 0.15~0.20`） | Baseline | 60.16% | 782.8 | 0.4452 | 0.3528 | 2.6523 |
| | **StrongDR** | **78.52% (+18.36%)** | **890.4 (+107.6)** | **0.4432** | **0.3335** | **2.3653** |
| **`heavy_push`**（每 `4~6s` `±0.8 m/s` 强推搡） | Baseline | **91.80%** | **963.6** | **0.2740** | **0.2016** | **1.8257** |
| | StrongDR | 89.26% | 956.6 | 0.3283 | 0.2336 | 1.9268 |
| **`extreme`**（冰面 + 强推搡 + 质心偏移 + 配重） | Baseline | 50.78% | 729.5 | 0.4442 | 0.3578 | 2.8643 |
| | **StrongDR** | **73.24% (+22.46%)** | **874.9 (+145.4)** | 0.4547 | **0.3365** | **2.4638** |

* **核心工程结论**：
  1. **OOD 极端抗扰动显著提升**：在 `slippery`（冰面）和 `extreme`（混合魔鬼场）下，StrongDR 存活率分别暴涨 **`+18.36%`**（`60.16% → 78.52%`）和 **`+22.46%`**（`50.78% → 73.24%`），平均存活步数分别多撑 `+107.6` 步和 `+145.4` 步；且打滑时动作抖动（Action Rate L2）显著低于 Baseline（`2.86 → 2.46`），说明策略在失稳边缘更沉着不乱蹬。
  2. **标称性能 vs. 鲁棒性 Trade-off 可控**：在 `nominal` 正常路况下，StrongDR 存活率仅微降 `2.54%`，以极小的标称代价换取了极端环境下的大幅泛化增益。
  3. **单一推搡 vs. 复合扰动**：正常高摩擦下单独推搡（`heavy_push`），崎岖地形训出的 Baseline 仍可凭抓地力扛住（`91.80%`）；但一旦叠加低摩擦打滑（`extreme`），Baseline 抓地力失效瞬间崩盘（`50.78%`），充分验证了**摩擦随机化 + 外力推搡联合 DR** 对 Sim-to-Real 的关键价值。
* **踩坑与解决方案**：
  * `runpy.run_path` 调用 `train.py` 报 `ModuleNotFoundError: No module named 'cli_args'` → 在 `train_custom.py` 中将 `train.py` 所在目录加入 `sys.path` 解决。
