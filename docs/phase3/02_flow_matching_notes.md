# Flow Matching（流匹配）原理笔记（初稿 · 待下午深入完善）

> **状态**：初稿框架已建立；下午将结合扩散模型（DDPM/DDIM）深入梳理数学细节、与扩散模型的深层联系及常见问题后完善本文档。

---

## 1. 一句话直觉：为什么叫“流匹配”？

* 把随机采样的纯高斯噪声 $\epsilon \sim \mathcal{N}(0, I)$ 想象成撒在水面上的一群小纸船，把合法的机械臂动作 $a$ 想象成对岸的码头。
* **流（Flow）**：把小纸船从起点（纯噪声）平稳推送到终点（合法动作）的**水流速度场**。
* **匹配（Matching）**：训练神经网络去**匹配（拟合）**这条直线路径上每个位置、每个时刻的**真实水流速度 $v_{\text{target}} = a - \epsilon$**。

---

## 2. $\pi_0$ 中的 Flow Matching 训练与推理流程

### 2.1 训练阶段（单步前向，不跑去噪循环）
1. 采样一段真值动作块 $a \in \mathbb{R}^{50 \times D_a}$ 和一团标准高斯噪声 $\epsilon \sim \mathcal{N}(0, I)$。
2. 随机采样进度 $\tau \in [0, 1]$（类似 DDPM 中随机采样 $k \in [1, 100]$）。
3. **直线插值**构造带噪动作：
   $$a_\tau = (1 - \tau)\,\epsilon + \tau\, a$$
4. 目标速度（终点减起点）：
   $$v_{\text{target}} = a - \epsilon$$
5. Action Expert 预测速度 $\hat{v} = f_\theta(a_\tau, \text{state}, \text{kv\_cache}, \tau)$，最小化 MSE：
   $$\mathcal{L} = \|\hat{v} - (a - \epsilon)\|_2^2$$

### 2.2 推理阶段（10 步欧拉法沿直线前进）
从 $\tau = 0$ 的纯高斯噪声 $a = \epsilon \sim \mathcal{N}(0, I)$ 出发，步长 $\Delta\tau = 0.1$，循环 10 步：
```python
for i in range(10):
    tau = i * 0.1
    v_pred = action_expert(a, state, kv_cache, tau)
    a = a + 0.1 * v_pred
```

---

## 3. 待下午深入学习与补充的问题清单

- [ ] Flow Matching（ODE 直线轨迹）与 DDPM/DDIM（SDE/ODE 曲线轨迹）的深层对比
- [ ] 为什么 $\pi_0$ 训练时对 $\tau$ 使用 Beta 分布采样而不是均匀分布？
- [ ] 10 步欧拉积分的误差与步数权衡
