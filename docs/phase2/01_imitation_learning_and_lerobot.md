# 01. 模仿学习基础、`LeRobot` 框架与 MuJoCo 仿真

> 阶段二核心任务：`AlohaTransferCube-v0`（MuJoCo 3D 双臂机械臂，14 维连续动作 + 顶视相机 RGB 图像），对比 **ACT** 与 **Diffusion Policy**。

---

## 1. 为什么从 RL（阶段一）切换到模仿学习（阶段二）？

* **强化学习（RL）**：适合四足/人形移动控制等容易写稠密 Reward、且能靠 GPU 4096 并发试错的任务。
* **模仿学习（Imitation Learning, IL）**：面对机械臂精细操作（抓方块、双臂交接、插孔），Reward 极难设计且探索空间过大。工业界主流做法是先采集人类专家演示数据（图像 + 关节状态 + 动作），再通过**离线监督学习**训练策略——这也是通往阶段三 VLA 大模型（$\pi_0$）的直接桥梁。

---

## 2. 传统行为克隆（BC）的 2 大痛点与现代解法

最朴素的模仿学习是 **行为克隆（Behavior Cloning, BC）**：用神经网络直接回归 `当前观测 → 当前单步动作`。但它有两个致命缺陷：

### 2.1 累积误差（Compounding Error / Covariate Shift）
* **现象**：机械臂以 50 Hz 运行（一局 400 步），每步哪怕偏离 `1 mm`，几步后就会进入人类演示从未覆盖过的 OOD 状态，导致误差滚雪球、“一步错、步步错”。
* **解法：Action Chunking（动作分块）**：
  * 不再看一帧只预测 1 步，而是**看一帧一次性预测未来 $k$ 步（如 50–100 步）的整段动作序列**。
  * 将 400 步长决策链压缩成 4–8 次决策，大幅切断累积误差，同时能自然吸收人类演示中的短暂停顿。

### 2.2 多模态动作分布（Multimodal Action Distribution）
* **现象**：面对障碍物，人类演示中 50% 从左边绕（`-10`）、50% 从右边绕（`+10`）。确定性回归网络 $a = f(\text{obs})$ 每次只能输出一个固定值，在 MSE Loss 驱动下会妥协输出平均值 `0`（直接撞墙）。
* **解法：生成式动作建模**：
  * **ACT**：引入 **CVAE 隐变量 $z$** 编码不同演示风格；
  * **Diffusion Policy**：引入**随机初始噪声 $a_K \sim \mathcal{N}(0, I)$**，通过多步去噪沿着局部梯度场滑向最近的动作峰，每次干净地落入左峰或右峰之一，绝不取平均。

---

## 3. `LeRobot` 框架与数据格式

HuggingFace 开源的 **`LeRobot`** 是具身智能模仿学习的事实标准 PyTorch 代码框架（类比 NLP 的 `transformers`）：
* **内置模型与工具**：原生实现 ACT、Diffusion Policy、VQ-BeT、$\pi_0$ 等算法，提供统一训练（`lerobot-train`）与仿真评测（`lerobot-eval`）入口。
* **标准数据集格式（`LeRobotDataset`）**：
  * 多视角相机视频统一存为轻量 **`.mp4`**；
  * 关节状态 `observation.state` 与动作 `action` 存为 **`.parquet`** 表格，托管在 HuggingFace Hub 上开箱即用。
* **本阶段数据集**：`lerobot/aloha_sim_transfer_cube_human`（50 条人类遥操作演示）。
  * 输入：`observation.images.top`（`480×640` RGB）+ `observation.state`（14 维双臂关节角）
  * 输出：`action`（14 维双臂目标关节角）

---

## 4. MuJoCo 仿真器定位（对比 Isaac Lab）

| 对比维度 | Isaac Lab（阶段一） | MuJoCo（阶段二 / 三） |
| :--- | :--- | :--- |
| **底层引擎** | NVIDIA PhysX + Omniverse RTX | DeepMind MuJoCo（C/C++ 接触力学） |
| **核心优势** | GPU 4096 并发试错，专为大规模 RL 而生 | 轻量秒装、接触物理极稳、CPU 单环境极快 |
| **无头录屏** | 强依赖 Vulkan 驱动（云端容器易受限） | 走 OpenGL/EGL（`MUJOCO_GL=egl`），无头录 MP4/GIF 极其丝滑 |
| **典型基准** | Go2 / H1 / G1 腿式移动 RL | ALOHA Sim（双臂操作）、LIBERO（VLA 微调） |
