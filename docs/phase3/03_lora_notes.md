# LoRA 微调原理与 $\pi_0$ 适配笔记（初稿 · 待下午深入完善）

> **状态**：初稿框架已建立；下午将深入学习 LoRA 的数学原理、超参（$r, \alpha$）作用以及在 `openpi` / $\pi_0$ 上的具体适配方式后完善本文档。

---

## 1. 为什么 $\pi_0$ 单卡微调必须用 LoRA？

* **全参微调**：$\pi_0$ 约 3.3B 参数，全参更新 + 优化器状态需要 **`> 70 GB`** 显存（需多卡或 H100/A100 80G）。
* **LoRA（Low-Rank Adaptation）**：冻结原始大模型权重 $W$，只在旁边并联两个极小的低秩矩阵 $A$、$B$（秩 $r \ll d$）：
  $$W_{\text{new}} = W_{\text{frozen}} + \frac{\alpha}{r} \cdot B \cdot A$$
* **效果**：可训练参数量降到约 **1%**，显存降至 **`~22.5 GB`**，单卡 32GB（RTX 4080 32GB / RTX 4090 48GB）即可稳跑，同时避免破坏 PaliGemma 原有的视觉语言通用能力。

---

## 2. 待下午深入学习与补充的问题清单

- [ ] LoRA 的低秩分解原理、初始化策略（$A$ 高斯初始化、$B$ 全零初始化的原因）
- [ ] 超参数 `rank (r)`、`lora_alpha` 与作用层（`q_proj / k_proj / v_proj / o_proj` vs MLP）的选择
- [ ] `openpi` 中对 $\pi_0$（PaliGemma VLM 支路 vs Action Expert 支路）分别怎么加 LoRA 或冻结？
