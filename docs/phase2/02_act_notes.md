# 02. ACT（Action Chunking with Transformers）核心原理笔记

> 论文：*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*（RSS 2023，Stanford ALOHA 团队）  
> `LeRobot` 核心源码：`lerobot/src/lerobot/policies/act/modeling_act.py`

---

## 1. 一句话定位

$$\text{ACT} = \text{CVAE（风格隐变量）} + \text{DETR 风格 Transformer（一次并行预测 } k \text{ 步动作）} + \text{Temporal Ensembling（平滑执行）}$$

* 用 **Action Chunking**（默认 $k = 100$ 步）解决模仿学习的**累积误差**；
* 用 **CVAE 隐变量 $z$** 缓解人类演示中的**多风格/噪声**问题。

---

## 2. 网络架构（训练时 vs. 推理时）

```text
【仅训练时存在，推理时直接扔掉】
当前关节状态 (14维) + 未来真实 100 步动作 (100, 14) ──▶ CVAE Encoder ──▶ 采样风格隐变量 z (32维)
                                                                              │
【训练 & 推理共用】                                                             ▼ (推理时直接令 z = 0)
顶视 RGB 图像 ──▶ ResNet-18 ──▶ 图像空间 Tokens ──┐
当前关节状态 (14维) ──────────────────────────────┼──▶ Transformer Encoder (Self-Attention)
                                                  │            │ (Cross-Attention: K, V)
100 个固定可学习 Query Tokens (nn.Embedding) ─────┴────────────▼
                                                      Transformer Decoder
                                                               │
                                                               ▼
                                             一次前向并行输出未来 100 步动作 (100, 14)
```

### 关键模块拆解与张量维度流转（以 `batch=1, d_model=512, n_heads=8` 为例）
1. **CVAE Encoder（仅训练阶段，默认 4 层 Self-Attention）**：
   * 输入：`[CLS]`（第 0 位总结位）+ 当前关节状态 + **未来 100 步真实人类动作** → 拼成 `(102, 512)`。
   * 输出：经过 4 层 Self-Attention 汇总后，**只取第 0 位 `[CLS]`**（`(512,)`），过 `Linear(512 → 64)` 切成两半：32 维均值 `mu` + 32 维对数方差 `logvar`，再通过重参数化 $z = \mu + \exp(0.5 \cdot \text{logvar}) \cdot \epsilon$ 采样得到 **32 维风格向量 $z$**。
   * 作用：把当前演示的“手法/节奏差异”压缩进 $z$，避免解码器在多种人类风格之间和稀泥取平均。
2. **视觉主干（ResNet-18）**：
   * 将 `480×640` 图像下采样 32 倍得到 `15×20` 特征图，加 2D 正弦位置编码，拉平为 **300 个图像 Token** `(300, 512)`。
3. **Transformer Encoder（默认 4 层 Self-Attention）**：
   * 将 `z` `(1, 512)`、关节状态 `B` `(1, 512)`、图像特征 `A` `(300, 512)` **沿序列长度维度拼接**为 `(302, 512)`（不是拼成 1536 维！），输出融合后的记忆库 `memory (302, 512)`。
4. **Transformer Decoder（DETR 风格，默认 7 层，每层含 Self-Attn + Cross-Attn + FFN）**：
   * 内置 `100` 个可学习的位置 Query 参数矩阵 `decoder_pos_embed = nn.Embedding(100, 512)`（训练时随梯度学出，推理时权重固定、无需外界输入）。
   * **第 1 层 `Q` 的生成**：输入全 0 矩阵加 `decoder_pos_embed`，直接乘 $W_Q$ 得到 $Q_1 (100, 512)$（两个可学习参数矩阵相乘完全可导）；从第 2 层起，`Q` 由上一层已吸收画面信息的输出继续追问精修。
   * **Cross-Attention 维度**：`Q (100, 512)` 去查 `memory (302, 512)`（经不同权重 $W_K, W_V$ 投影出 `K, V`），`Q @ K^T` 得到 `(100, 302)` 注意力分数表，再乘 `V` 得到 `(100, 512)`，最后过 `Linear(512 → 14)` 一次性并行输出 **`(100, 14)`**。
   * **宏观理解 & 为什么不用动态 Query**：100 个 Query 相当于 100 个分工固定的观察员（近期盯夹爪/方块，远期盯交接区）；第 1 层 Cross-Attention 跑完后它们就已动态融合当前画面，在 ALOHA 50 条小数据集上用静态 Query 参数极少、最防过拟合。

---

## 3. 训练损失函数（Loss）

$$\mathcal{L} = \underbrace{\|\hat{a}_{t:t+k} - a_{t:t+k}\|_1}_{\text{L1 重建损失}} + \beta \cdot \underbrace{D_{\text{KL}}\big(q(z \mid \text{obs}, a_{t:t+k}) \,\|\, \mathcal{N}(0, I)\big)}_{\text{KL 散度正则}}$$

* **L1 损失（而非 MSE）**：
  * L1 梯度恒为 $\pm 1$：对人类遥操作中的偶发手抖（大误差）不会被平方放大带偏；对最后几毫米的精细对齐（小误差）梯度也不衰减，抓握更干脆精准。
* **KL 散度（橡皮筋作用）**：
  * 正态分布 $\mathcal{N}(\mu, \sigma^2)$ 与标准正态 $\mathcal{N}(0, 1)$ 的 KL 散度闭式解析公式：
    $$D_{\text{KL}} = -\frac{1}{2} \sum_{j=1}^{32} \Big(1 + \log(\sigma_j^2) - \mu_j^2 - \sigma_j^2\Big)$$
  * **为什么推理时令 `z = 0` 能行**：不加 KL 散度时 Encoder 可能把 $z$ 扔到 `+1000 / -500` 等任意角落，推理时喂 `z = 0` 解码器根本没见过；KL 散度像橡皮筋把所有演示的 $z$ 拉回 `0` 附近的标准正态中心，保证推理时扔掉 Encoder、直接令 `z = 0` 也能稳稳解码出标准动作。

---

## 4. 推理时的时间集成（Temporal Ensembling）

* **类比 MPC（滚动时域控制）**：每一步都重新预测未来 $k$ 步，对同一时刻 $t$ 收集来自过去多步的重叠预测，按指数衰减权重 $w_i = \exp(-m \cdot i)$（默认 $m = 0.01$）加权平均。
* **为什么老预测（$i=0$）权重更高？**：防止单帧相机噪点或遮挡把机械臂猛地扯偏抖动——优先稳住既定大方向，把新预测温柔、渐进地融进已有轨迹。
* *(注：`LeRobot` 中默认关闭时间集成时，采用“预测 `chunk_size=100` 步、执行前 `n_action_steps` 步后重算”的折中策略，速度更快。)*

---

## 5. 优缺点小结

* **优势**：单次前向推理极快（几毫秒）、训练稳定、在双臂精细操作（ALOHA）上成功率高。
* **局限**：推理时强制令 $z = 0$，在强对称多模态任务上的多峰表达能力弱于 Diffusion Policy。
