# sim-to-vla

具身智能全流程实战仓库：**Isaac Lab 强化学习 (Unitree Go2) → LeRobot 模仿学习 (ACT / Diffusion Policy) → $\pi_0$ (`openpi`) VLA 微调**。

> 本仓库仅保存自定义配置、训练/评测脚本、实验笔记与轻量可视化结果；大型开源框架（`IsaacLab`、`LeRobot`、`openpi`）不整体入库。

---

## 当前进度

- [x] **阶段一 · 里程碑 1**：AutoDL `RTX 4090` 上完成 `Isaac Sim 4.5.0` + `IsaacLab v2.1.1` + `rsl_rl` 环境部署与冒烟验证
- [x] **阶段一 · 里程碑 2**：跑通 Unitree Go2 崎岖地形 Baseline（1500 轮，`mean_reward = 22.63`，`mean_episode_length = 954.73 / 1000`）
- [x] **阶段一 · 里程碑 3**：完成 **Exp A（Reward Shaping）** 与 **Exp B（Strong DR）** 训练，并基于统一 OOD 压力测试（`nominal` / `slippery` / `heavy_push` / `extreme`）完成三方定量对比实验
- [ ] **阶段二**：`LeRobot` 框架下的 ACT vs. Diffusion Policy 复现与对比
- [ ] **阶段三**：$\pi_0$ (`openpi`) 架构精读与 LIBERO LoRA 微调

---

## 阶段一核心成果：Unitree Go2 崎岖地形 OOD 对比实验

基于 `IsaacLab v2.1.1` + `rsl_rl` PPO（`4096 envs × 1500 iters`），在统一压力测试场（`512 envs × 20s`，固定 `seed=42`）下对比了官方 **Baseline**、**Exp A（Reward Shaping）** 与 **Exp B（Strong DR）**：

![Phase 1 Unitree Go2 OOD Comparison](assets/phase1/phase1_go2_ood_comparison.png)

| 测试场景 | Baseline 存活率 / 平滑度 | Exp A: Reward Shaping | Exp B: Strong DR |
| :--- | :---: | :---: | :---: |
| **`nominal`（正常路况）** | **94.92%** / `1.68` | 92.97% / **`1.19 (↓29.4%)`** | 92.38% / `1.78` |
| **`slippery`（低摩擦冰面）** | 60.16% / `2.65` | 41.41% / **`2.33`** | **`78.52% (+18.36%)`** / `2.37` |
| **`heavy_push`（高摩擦强推）** | **91.80%** / `1.83` | 89.45% / **`1.30 (↓28.6%)`** | 89.26% / `1.93` |
| **`extreme`（冰面+强推+质心）** | 50.78% / `2.86` | 36.13% / **`2.39`** | **`73.24% (+22.46%)`** / `2.46` |

* **核心结论**：**Reward Shaping** 将正常/强推场景的动作抖动（Action Rate L2）降低了约 **29%**，但单靠调奖励无法解决低摩擦打滑失稳；**Strong DR** 在冰面与混合极端 OOD 场景下将 20s 存活率分别提升 **`+18.36%`** 和 **`+22.46%`**，以极小的标称代价（`-2.54%`）换取了显著的 Sim-to-Real 鲁棒性增益。

---

## 文档导航

* [CONTEXT.md](CONTEXT.md) — 项目背景、技术目标与协作规范
* [ROADMAP.md](ROADMAP.md) — 冲刺路线图
* [docs/phase1/01_isaac_env_setup.md](docs/phase1/01_isaac_env_setup.md) — Isaac Sim & Isaac Lab 环境部署与踩坑记录
* [docs/phase1/02_vscode_remote_ssh.md](docs/phase1/02_vscode_remote_ssh.md) — VS Code Remote-SSH 连接 AutoDL 与排错指南
* [docs/phase1/03_go2_mdp_notes.md](docs/phase1/03_go2_mdp_notes.md) — Unitree Go2 崎岖地形 MDP 源码笔记
* [docs/phase1/experiment_log.md](docs/phase1/experiment_log.md) — 阶段一实验流水账（Baseline / Exp A / Exp B 与 OOD 对比）
* [docs/phase2/01_imitation_learning_and_lerobot.md](docs/phase2/01_imitation_learning_and_lerobot.md) — 模仿学习基础、`LeRobot` 框架与 MuJoCo 仿真
* [docs/phase2/02_act_notes.md](docs/phase2/02_act_notes.md) — ACT（Action Chunking with Transformers）核心原理笔记
* [docs/phase2/03_diffusion_policy_notes.md](docs/phase2/03_diffusion_policy_notes.md) — Diffusion Policy 核心原理与易混点笔记
