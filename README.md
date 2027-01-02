# sim-to-vla

具身智能全流程实战仓库：**Isaac Lab 强化学习 (Unitree Go2) → LeRobot 模仿学习 (ACT / Diffusion Policy) → $\pi_0$ (`openpi`) VLA 微调**。

> 本仓库仅保存自定义配置、训练/评测脚本、实验笔记与轻量可视化结果；大型开源框架（`IsaacLab`、`LeRobot`、`openpi`）不整体入库。

---

## 当前进度

- [x] **阶段一 · 里程碑 1**：AutoDL `RTX 4090` 上完成 `Isaac Sim 4.5.0` + `IsaacLab v2.1.1` + `rsl_rl` 环境部署与冒烟验证
- [x] **阶段一 · 里程碑 2**：跑通 Unitree Go2 崎岖地形 Baseline（1500 轮，`mean_reward = 22.63`，`mean_episode_length = 954.73 / 1000`）
- [x] **阶段一 · 里程碑 3**：完成 **Exp A（Reward Shaping）** 与 **Exp B（Strong DR）** 训练，并基于统一 OOD 压力测试（`nominal` / `slippery` / `heavy_push` / `extreme`）完成三方定量对比实验
- [x] **阶段二**：`LeRobot` 框架下的 ACT（**78.0%**）vs. Diffusion Policy（**74.0%**）在 `AlohaTransferCube-v0` 上的复现与对照评测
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

## 阶段二核心成果：ALOHA 双臂操作 ACT vs. Diffusion Policy 对比实验

基于 `LeRobot 0.7.2` + MuJoCo 3D 仿真环境 `AlohaTransferCube-v0`（`lerobot/aloha_sim_transfer_cube_human`，50 条人类演示），在统一 50 局评测协议（固定 `seed=42`）下对比了 **ACT** 与 **Diffusion Policy (DDIM-16)**：

![Phase 2 ALOHA ACT vs Diffusion Policy](assets/phase2/phase2_aloha_act_vs_diffusion.png)

| 策略 | 训练步数 / 显存 | 成功率 (`pc_success`) ↑ | 平均最高分 (`0–4`) ↑ | 50 局评测耗时 ↓ | Rollout 演示 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ACT** | `100k` / `~3 GB` | **78.0%**（39 / 50） | **3.42** | **128.56 s** | ![ACT Demo](assets/phase2/act_aloha_demo.gif) |
| **Diffusion Policy (DDIM-16)** | `80k` / `~12.7 GB` | **74.0%**（37 / 50） | 3.10 | 137.47 s | ![DP Demo](assets/phase2/dp_aloha_demo.gif) |

* **核心结论**：在小样本（50 demos）高精度双臂协同任务上，**ACT** 凭借长动作块（`chunk_size=100`）与 L1 损失以 **78.0%** 略胜一筹，且显存仅 ~3 GB、训练更快；**Diffusion Policy** 在 **DDIM-16 步去噪 + 滚动时域（$T_p=16, T_a=8$）** 下同样取得 **74.0%** 高成功率，50 局总耗时仅比 ACT 多约 7%，验证了 DDIM 加速在实时控制中的工程可行性。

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
* [docs/phase2/experiment_log.md](docs/phase2/experiment_log.md) — 阶段二实验流水账（ALOHA ACT vs. Diffusion Policy 对照评测）
* [docs/phase3/01_pi0_architecture.md](docs/phase3/01_pi0_architecture.md) — $\pi_0$ 双专家 VLA 架构与 KV Cache 笔记
* [docs/phase3/02_flow_matching_notes.md](docs/phase3/02_flow_matching_notes.md) — Flow Matching（流匹配）原理笔记（初稿）
* [docs/phase3/03_lora_notes.md](docs/phase3/03_lora_notes.md) — LoRA 微调原理与 $\pi_0$ 适配笔记（初稿）
