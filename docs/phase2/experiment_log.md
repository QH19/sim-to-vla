# 阶段二实验记录：LeRobot 模仿学习（ACT vs. Diffusion Policy）

> **任务**：`AlohaTransferCube-v0`（MuJoCo 3D 双臂 14-DoF 精细操作：右臂抓取红色方块并交接给左臂）
> **数据集**：`lerobot/aloha_sim_transfer_cube_human`（50 条人类遥操作演示）
> **框架与硬件**：`LeRobot 0.7.2` + `PyTorch` + `MuJoCo (MUJOCO_GL=egl)`，AutoDL `RTX 4080 (32GB vGPU)`

---

## 1. 实验设置与对照设计

为保证公平对照，两个策略在**同一数据集**、**同一仿真环境**、**统一随机种子（`seed=42`）**及**统一 50 局离线评测协议**下进行对比实验：

| 配置项 | ACT | Diffusion Policy |
| :--- | :---: | :---: |
| **策略类型** | `act`（CVAE + DETR Transformer） | `diffusion`（1D Temporal UNet + FiLM + SpatialSoftmax） |
| **动作块 / 窗口** | `chunk_size = 100` | `T_o = 2`, `T_p = 16`, `T_a = 8` |
| **去噪采样器** | 单步前向（无迭代） | **DDIM（16 步推理）** |
| **Batch Size** | `8` | `32` |
| **训练步数** | `100,000 steps`（约 3 小时） | `80,000 steps`（约 7.1 小时，128 epochs，`loss = 0.002` 已充分收敛） |
| **训练显存占用** | **~3 GB** | ~12.7 GB |
| **评测协议** | `50 episodes`，`batch_size=10`，固定 `seed=42` | 同左 |

> **工程踩坑记录**：
> 1. `lerobot 0.7.2` 要求 `Python >= 3.12`，且将 `accelerate` 拆分到了 `lerobot[training]` extra，CLI 参数也从旧版 `--eval_freq` / `--wandb.enable` 变更为 `--env_eval_freq` / `--trackio.enable`。
> 2. Diffusion Policy 训练至 `80,000 steps` 保存 `optimizer_state` 时触发数据盘空间不足（`os error 28`），但 `080000/pretrained_model` 完整推理权重已成功落盘；此时已完成 128 个 epoch、`loss = 0.002`、学习率余弦衰减至 `9.7e-6`，直接采用 `080000` 权重完成统一评测。后续清理 `pip_cache`（12 GB）与中间 checkpoint 优化器状态，释放出 24 GB 可用空间。

---

## 2. 定量对照评测结果

原始数据保存在 [compare_results.jsonl](../../phase2_lerobot_il/results/compare_results.jsonl)，可视化图表由 [plot_compare.py](../../phase2_lerobot_il/plot_compare.py) 生成：

![Phase 2 ALOHA ACT vs Diffusion Policy](../../assets/phase2/phase2_aloha_act_vs_diffusion.png)

| 策略 | 训练步数 | 成功率 (`pc_success`) ↑ | 平均最高分 (`0–4`) ↑ | 平均累计分 ↑ | 50 局评测耗时 (`eval_s`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ACT** | 100k | **78.0%**（39 / 50） | **3.42** | **220.92** | **128.56 s** |
| **Diffusion Policy (DDIM-16)** | 80k | **74.0%**（37 / 50） | 3.10 | 212.44 | 137.47 s |

> `AlohaTransferCube-v0` 奖励刻度说明：`1` = 右夹爪接触方块；`2` = 右臂抬起方块；`3` = 左夹爪接触空中方块；`4` = 成功交接至左臂并悬空保持（判定为 `success`）。

---

## 3. 结果深度分析与工程结论

1. **小样本精细双臂操作上，ACT 以微弱优势胜出（`78.0%` vs `74.0%`）**：
   * `AlohaTransferCube-v0` 仅有 50 条人类演示，且任务轨迹模态相对集中（右臂抓起 → 中央交接 → 左臂接住），属于典型的高精度双臂协同任务。
   * **ACT** 的 L1 重建损失 + `chunk_size=100` 长动作块 + CVAE 隐变量设计，天然针对 ALOHA 这种高精度、小样本、长时序双臂操作优化，因此在成功率和平均最高分（`3.42` vs `3.10`）上均略占上风。
2. **Diffusion Policy 表现同样稳健（`74.0%`），且 DDIM-16 有效缓解了推理延迟瓶颈**：
   * 在仅看 2 帧观测、预测 16 步执行 8 步（滚动时域）的设置下，Diffusion Policy 同样拿到了 74% 的高成功率；
   * 借助 **DDIM 16 步跳步去噪** + 每 8 步才推理一次的摊薄效应，50 局仿真总耗时（`137.47 s`）仅比单步前向的 ACT（`128.56 s`）慢约 **7%**（其中大部分耗时为 MuJoCo 物理仿真与视频渲染开销），证明 DDIM 在工程部署中完全可行。
3. **训练成本与显存效率对比**：
   * **ACT** 显存仅 ~3 GB、100k 步训练约 3 小时，性价比极高，适合单卡快速迭代；
   * **Diffusion Policy** 显存 ~12.7 GB、80k 步训练约 7.1 小时，训练开销明显更高，但在**强多峰分布（如多路径避障、复杂物体重排）**任务中具备不可替代的建模优势。
