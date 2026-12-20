# sim-to-vla

具身智能全流程实战仓库：**Isaac Lab 强化学习 (Unitree Go2) → LeRobot 模仿学习 (ACT / Diffusion Policy) → $\pi_0$ (`openpi`) VLA 微调**。

> 本仓库仅保存自定义配置、训练/评测脚本、实验笔记与轻量可视化结果；大型开源框架（`IsaacLab`、`LeRobot`、`openpi`）不整体入库。

---

## 当前进度

- [x] **阶段一 · 里程碑 1**：AutoDL `RTX 4090` 上完成 `Isaac Sim 4.5.0` + `IsaacLab v2.1.1` + `rsl_rl` 环境部署与冒烟验证
- [x] **阶段一 · 里程碑 2**：跑通 Unitree Go2 崎岖地形 Baseline（1500 轮，`mean_reward = 22.63`，`mean_episode_length = 954.73 / 1000`）
- [ ] **阶段一 · 里程碑 3**：Reward Shaping 与强 Domain Randomization（摩擦 / `push_robot` / `base_com`）对拍实验
- [ ] **阶段二**：`LeRobot` 框架下的 ACT vs. Diffusion Policy 复现与对比
- [ ] **阶段三**：$\pi_0$ (`openpi`) 架构精读与 LIBERO LoRA 微调

---

## 文档导航

* [CONTEXT.md](CONTEXT.md) — 项目背景、技术目标与协作规范
* [ROADMAP.md](ROADMAP.md) — 冲刺路线图
* [docs/01_isaac_env_setup.md](docs/01_isaac_env_setup.md) — Isaac Sim & Isaac Lab 环境部署与踩坑记录
* [docs/02_vscode_remote_ssh.md](docs/02_vscode_remote_ssh.md) — VS Code Remote-SSH 连接 AutoDL 与排错指南
* [docs/03_go2_mdp_notes.md](docs/03_go2_mdp_notes.md) — Unitree Go2 崎岖地形 MDP 源码笔记
* [docs/experiment_log.md](docs/experiment_log.md) — 实验流水账（命令 / 超参 / 指标 / 排错）
