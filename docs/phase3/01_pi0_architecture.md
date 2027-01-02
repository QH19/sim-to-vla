# $\pi_0$（Pi-Zero）核心架构笔记

> **论文 / 开源仓库**：Physical Intelligence, *$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control*（2024） / `openpi`
> **一句话定位**：**PaliGemma（3B 看图听话大脑）+ ACT 式动作分块（一次预测 50 步）+ Flow Matching 连续去噪（300M 动作专家，10 步生成）**。

---

## 1. 为什么需要 $\pi_0$？（对比早期 VLA 与阶段二小模型）

* **阶段二（ACT / Diffusion Policy）**：每个模型只能干**一个固定任务**，听不懂自然语言，换任务必须重训。
* **早期 VLA（如 RT-2、OpenVLA）**：把连续机械臂动作**离散化**成 256 个整数 Token，让大模型像写文字一样逐个自回归吐出——缺点是**频率低（3~5 Hz）、精度损失、动作不连贯**。
* **$\pi_0$ 的破局**：
  * 语义理解交给 **VLM（PaliGemma 3B）**；
  * 高频连续控制交给 **Action Expert（300M）**，用 Flow Matching 一次性生成未来 **`50` 步连续动作块**（支持 50 Hz 精细控制）。

---

## 2. 双专家共享注意力架构（Mixture-of-Experts）

$\pi_0$ 内部共有 **18 层 Transformer**，但拆成了**两套独立权重（两个专家）**，在每一层的 Self-Attention 里交汇：

```text
[多视角相机图像 (SigLIP)] + [自然语言指令]  ──► 专家 1：VLM 骨干 (PaliGemma 3B, 宽 2048)
                                                        │ (逐层共享 K, V 矩阵)
                                                        ▼
[1 个当前状态] + [50 个带噪动作 Token]       ──► 专家 2：Action Expert (300M, 宽 1024) ──► 预测速度场 v
```

### 2.1 输入 Token 怎么来？（精确维度）
1. **VLM 支路（`H_vlm`，形状 `(L_vlm, 2048)`）**：
   * **图像切块（ViT / SigLIP Patchify）**：每张相机图像缩放到 `224 × 224`，按 `14 × 14` 像素切块 $\implies$ `16 × 16 = 256` 个图像 Token，经 SigLIP + 线性投影变为 `(256, 2048)`。
   * **多视角 + 语言拼接**：以 LIBERO（全局相机 + 手腕相机 = 2 张图）+ 语言指令（补齐至 `48` Token）为例：
     $$L_{\text{vlm}} = 2 \times 256 + 48 = 560 \implies H_{\text{vlm}}^{(l)} \in \mathbb{R}^{560 \times 2048}$$
2. **Action Expert 支路（`H_act`，形状 `(51, 1024)`）**：
   * **第 0 个 Token**：机器人当前关节状态（如 7~14 维，内部统一 pad 到 `32` 维）线性投影到 `(1, 1024)`。
   * **后 50 个 Token**：未来 50 步带噪动作 `(50, D_a)` 与去噪进度 $\tau$ 编码拼接，过 MLP 投影到 `(50, 1024)`。
   * 拼在一起形成 `(51, 1024)`，全部 51 个 Token 一层一层往后传；跑完第 18 层后扔掉第 0 个状态 Token，只取后 50 个 Token 压回 `(50, D_a)`。

### 2.2 宽度不同（2048 vs 1024）怎么拼接做 Attention？
它们**不是直接拼接 `H`**，而是先各自乘自己的 $W_K, W_V$，把最后一维压到**完全相同的注意力维度（如 `256`）**后再沿 Token 维度拼接：
* $H_{\text{vlm}}$ `(560, 2048)` $\times W_K^{\text{vlm}}$ `(2048, 256)` $\implies K_{\text{vlm}}$ `(560, 256)`
* $H_{\text{act}}$ `(51, 1024)` $\times W_K^{\text{act}}$ `(1024, 256)` $\implies K_{\text{act}}$ `(51, 256)`
* 拼接：$K_{\text{all}} = [K_{\text{vlm}};\; K_{\text{act}}]$ `(611, 256)`，$V_{\text{all}}$ 同理。

### 2.3 分块掩码（Block-wise Mask）与 KV Cache 加速
* **掩码规则**：
  * VLM Token 之间互相看，但**禁止看** Action Token；
  * Action Token 能看前面**全部 VLM Token**，且内部 51 个 Token 互相看。
* **为什么能提速 5 倍以上？**
  * 因为 VLM 从头到尾不看 Action，所以**“逐层同步算”与“VLM 先一口气跑完 18 层再跑 Action”数学上 100% 等价**！
  * **训练时**：只算 1 遍，两边逐层同步并行计算；
  * **推理时（10 步去噪循环）**：相机画面和语言指令在 10 步内不变，因此庞大的 **3B VLM 只在循环外跑 1 遍**，缓存下 18 层的 $(K_{\text{vlm}}^{(l)}, V_{\text{vlm}}^{(l)})$（不接词表头、不输出文字）；循环内 10 步只跑轻量的 **300M Action Expert**（总共过 `18 层 × 10 遍 = 180` 次层计算），总计算量从 `33B` 骤降到 `6B`！

---

## 3. 架构设计 Q&A（复习重点）

### Q1：为什么 18 层逐层对应，而不是只取 VLM 最后一层接解码器？
1. **浅层保几何，深层保语义**：VLM 浅层（1~6 层）保留物体边缘与精确像素位置，深层（13~18 层）偏抽象任务语义；逐层交互让动作专家同时吃到精准定位和语义意图。
2. **省模块、零额外开销**：不用额外再建 Cross-Attention 子层，且 VLM 推理本来就要算 18 层，顺手存下每层 KV Cache 没有任何多余计算。

### Q2：Action Expert 和阶段二的 ACT Decoder 有什么区别？
| 对比维度 | ACT Decoder | $\pi_0$ Action Expert |
| :--- | :--- | :--- |
| **注意力结构** | Self-Attention + Cross-Attention 拆成两层 | 合二为一：拼接 `[K_vlm; K_act]` 一次完成 |
| **看视觉的方式** | 仅看 Encoder 最后 1 层输出 | 18 层逐层对齐看 VLM 每层 KV Cache |
| **生成方式** | 固定 Query，单步前向直出 100 步 | 高斯噪声起点，10 步 Flow Matching 去噪出 50 步 |
