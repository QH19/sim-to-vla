# Unitree Go2 学习方案（明天公司碎片时间阅读清单）

> **原则**：不啃复杂解析动力学推导，聚焦 **模型配置 → Reward/DR 源码 → Sim-to-Real 闭环**，每一步都直接服务于接下来的对比实验和面试表达。

---

## 一、明天只需看 3 个源码文件（按优先级）

### 1. Go2 机器人模型与 PD 参数（约 15 分钟）
* **路径**：`IsaacLab-2.1.1/source/isaaclab_assets/isaaclab_assets/robots/unitree.py`
* **搜索关键词**：`UNITREE_GO2_CFG`
* **重点看 3 处**：
  1. `init_state`：默认机身高度与 12 个关节的初始站立角度。
  2. `actuators`（**PD 控制器参数**）：`stiffness` ($K_p$)、`damping` ($K_d$)、`effort_limit`（最大力矩）—— 理解策略输出的 `joint_pos` 残差是怎么转成真实力矩的。
  3. 关节命名：`FL/FR/RL/RR`（前左/前右/后左/后右） × `hip / thigh / calf`。

### 2. 核心 Reward 函数实现（约 25 分钟）
* **路径**：`IsaacLab-2.1.1/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/rewards.py`
* **只精读 3 个函数**：
  1. `track_lin_vel_xy_exp`：为什么用指数核 $\exp(-\|e\|^2 / \sigma^2)$ 而不是直接负误差？
  2. `feet_air_time`：如何用 `ContactSensor` 判断“足端刚落地”并计算腾空时间奖励？
  3. `action_rate_l2`：为什么惩罚 $\|a_t - a_{t-1}\|^2$ 能显著抑制步态抖动？

### 3. 域随机化（DR）事件实现（约 15 分钟）
* **路径**：`IsaacLab-2.1.1/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py`（对照 `03_go2_mdp_notes.md` 的第 2.5 节）
* **想清楚 2 个问题**：
  1. `startup`（启动时一次）、`reset`（每局重置）、`interval`（行进中定期）三种触发时机分别适合哪些 DR？
  2. 为什么我们发现官方 Go2 默认的摩擦随机化退化成了定值、且关闭了 `push_robot` 和 `base_com`？

---

## 二、带着 2 个面试高频问题思考

1. **特权信息（Asymmetric Actor-Critic）**：
   * 观测 235 维里的 `base_lin_vel` 和完美 `height_scan` 在真机上怎么拿？如果拿不准，在 `IsaacLab` 里怎么把它们放进 `critic` 组而不喂给 `actor`？
2. **Sim-to-Real / Sim-to-Sim 评测设计**：
   * 怎么像之前 `AP` 项目那样做**定量对拍**？（例如在低摩擦 + 外力推搡场景下，对比 Baseline vs. 强 DR 策略的存活率和速度跟踪误差。）

---

## 三、看完后的下一步（回到家开机就跑）
1. 在 `phase1_isaac_rl/` 新建自定义配置继承 `UnitreeGo2RoughEnvCfg`。
2. 跑 2 组对照实验：
   * **Exp A（Reward Shaping）**：启用 `flat_orientation_l2`、调大 `feet_air_time` / `action_rate_l2`。
   * **Exp B（强 DR）**：打开摩擦随机 `(0.3, 1.2)` + `push_robot` + `base_com`，在扰动场景下与 Baseline 对拍。
3. 导出策略 GIF + 对比曲线，记录进 `docs/experiment_log.md`。
