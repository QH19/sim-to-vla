# 03. Unitree Go2 崎岖地形 MDP 源码笔记（IsaacLab v2.1.1）

> 对应任务：`Isaac-Velocity-Rough-Unitree-Go2-v0`  
> 核心源码分布（相对于 `IsaacLab-2.1.1/` 根目录）：
> 1. **配置组装（谁开谁关、权重多少）**：
>    * 通用基类：`source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py`
>    * Go2 覆写：`source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/rough_env_cfg.py`
>    * PPO 算法配置：`source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/agents/rsl_rl_ppo_cfg.py`
> 2. **任务专属 MDP 函数**（`feet_air_time`、`terrain_levels_vel` 等）：
>    * `source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/`（重点看 `rewards.py`、`curriculums.py`）
> 3. **框架通用 MDP 函数库**（被上面 `mdp/__init__.py` 自动导入的基础积木，如 `track_lin_vel_xy_exp`、`action_rate_l2`、`height_scan`、`base_contact`、`push_by_setting_velocity`）：
>    * `source/isaaclab/isaaclab/envs/mdp/`（按 `rewards.py` / `observations.py` / `events.py` / `terminations.py` / `actions/` / `commands/` 分类）

---

## 1. 仿真与控制节拍（类比规控系统）

* **物理步长**：`sim.dt = 0.005s`（**200 Hz**）
* **控制降采样**：`decimation = 4` → 策略推理频率 **50 Hz**（`0.02s/step`）
* **单局时长**：`episode_length_s = 20.0s` → 满局 **1000 步**（训练日志里 `Mean episode length` 趋近 `1000` 即全程不摔倒）
* **课程地形（Curriculum）**：`terrain_levels` 根据机器人走出的距离自动升降地形难度（网格盒子、随机凹凸、台阶、斜坡等）

---

## 2. MDP 五要素拆解

### 2.1 Action（动作空间：12 维）
* `JointPositionActionCfg(scale=0.25, use_default_offset=True)`
* 策略输出 12 维归一化动作 $a \in \mathbb{R}^{12}$，映射到 12 个关节的**目标位置残差**：
  $$q_{\text{target}} = q_{\text{default}} + 0.25 \cdot a$$
* 底层由 PD 控制器把 $q_{\text{target}}$ 转成关节力矩，避免 RL 从零学底层力矩控制。

### 2.2 Observation（观测空间：235 维，`policy` 组）
全部拼接为一个 235 维向量，且训练时开启观测加噪（`enable_corruption = True`）：

| 观测项 | 维度 | 均匀噪声范围 | 说明 |
| :--- | :---: | :---: | :--- |
| `base_lin_vel` | 3 | `[-0.1, 0.1]` | 机身线速度（真机通常难以直接测准，进阶可移入 `critic` 特权组） |
| `base_ang_vel` | 3 | `[-0.2, 0.2]` | IMU 陀螺仪角速度 |
| `projected_gravity` | 3 | `[-0.05, 0.05]` | 重力在机身坐标系下的投影（表征机身倾角） |
| `velocity_commands` | 3 | 无 | 目标速度指令 `(vx, vy, wz)`，每 10s 重采样一次 |
| `joint_pos` | 12 | `[-0.01, 0.01]` | 相对默认站立角的关节位置偏移 |
| `joint_vel` | 12 | `[-1.5, 1.5]` | 关节角速度 |
| `actions` | 12 | 无 | 上一步动作（帮助平滑控制） |
| `height_scan` | 187 | `[-0.1, 0.1]` | 以机身为中心 `1.6m × 1.0m`（前后各 `0.8m`、左右各 `0.5m`）、分辨率 `0.1m` 的地形高度网格扫描（`17 × 11 = 187`），覆盖前进/倒退与后腿落脚点 |

### 2.3 Reward（奖励函数：Go2 实际生效项）

| 奖励项 | Go2 权重 | 含义 |
| :--- | :---: | :--- |
| `track_lin_vel_xy_exp` | **`+1.5`** | 跟踪目标平面线速度 `(vx, vy)`（指数核，主任务） |
| `track_ang_vel_z_exp` | **`+0.75`** | 跟踪目标偏航角速度 `wz` |
| `lin_vel_z_l2` | `-2.0` | 惩罚机身上下剧烈颠簸 |
| `ang_vel_xy_l2` | `-0.05` | 惩罚机身翻滚/俯仰晃动 |
| `dof_torques_l2` | `-2e-4` | 惩罚关节力矩（节能） |
| `dof_acc_l2` | `-2.5e-7` | 惩罚关节加速度（防抖） |
| `action_rate_l2` | `-0.01` | 惩罚相邻两步动作突变（平滑步态） |
| `feet_air_time` | `+0.01` | 鼓励抬腿腾空时间（避免拖地小碎步；Go2 权重调得很小，基类为 `0.125`） |
| `flat_orientation_l2` | **`0.0`（未启用）** | 机身水平姿态惩罚 |
| `dof_pos_limits` | **`0.0`（未启用）** | 关节接近限位惩罚 |
| `undesired_contacts` | **`None`（被关闭）** | 大腿/非足端磕碰惩罚 |

### 2.4 Termination（终止条件）
* `time_out`：跑满 20 秒（1000 步）正常结束。
* `base_contact`：机身 `base` 接触力超过 `1.0 N`（摔倒/趴地）提前终止。

### 2.5 Event（域随机化 DR —— 关键发现！）
查看 `rough_env_cfg.py` 后发现，**官方 Go2 Baseline 其实关闭了大部分关键 DR**：

| 事件项 | 触发时机 | Go2 默认配置 | 实际状态 |
| :--- | :---: | :--- | :---: |
| `add_base_mass` | `startup` | `(-1.0, 3.0)` kg | ✅ 已开启 |
| `physics_material` | `startup` | 静摩擦 `(0.8, 0.8)`，动摩擦 `(0.6, 0.6)` | ⚠️ **区间退化为定值，未随机！** |
| `base_com` | `startup` | `None` | ❌ **被关闭（无质心偏移）** |
| `base_external_force_torque` | `reset` | `force=(0,0), torque=(0,0)` | ❌ **实际为 0** |
| `push_robot` | `interval` | `None` | ❌ **被关闭（无行进间随机推搡）** |
| `reset_robot_joints` | `reset` | `position_range=(1.0, 1.0)` | ⚠️ **初始关节未随机** |

---

## 3. PPO 训练超参要点（`rsl_rl_ppo_cfg.py`）
* **网络**：Actor & Critic 均为 `[512, 256, 128]` + `ELU` 激活。
* **采样与 Batch**：`4096 envs × 24 steps = 98,304` 步/轮；每轮更新 `5 epochs × 4 mini_batches`。
* **核心工程技巧**：`schedule="adaptive"` + `desired_kl=0.01`（根据 KL 散度动态调整学习率）。

---

## 4. Isaac Lab 源码分层与调用链

`IsaacLab/source/` 包含 5 个独立子包，由 `scripts/` 下的入口脚本串联调用：

```text
scripts/reinforcement_learning/rsl_rl/train.py  (命令行入口)
   ├── 1. gym.make(task)      ──▶ source/isaaclab_tasks   (任务配置、专属 MDP、PPO 超参)
   │        └── 加载机器人     ──▶ source/isaaclab_assets  (硬件配置：UNITREE_GO2_CFG)
   │        └── 跑仿真与MDP    ──▶ source/isaaclab         (PhysX 引擎、7 大 Manager、通用 MDP 库)
   ├── 2. RslRlVecEnvWrapper  ──▶ source/isaaclab_rl      (环境与 rsl_rl 的接口适配层)
   └── 3. OnPolicyRunner      ──▶ pip 安装的 rsl_rl 库     (GPU 并行 PPO 训练循环)
```
* *（另有 `source/isaaclab_mimic` 用于模仿学习数据扩增，Phase 1 四足 RL 暂不涉及。）*
* **环境与算法解耦**：Reward 定义在 `isaaclab_tasks`（绑定具体任务目标），而 `rsl_rl` 只接收标准 Gym 接口吐出的标量分数，与具体任务无关。

---

## 5. Go2 资产与 PD 执行器模型（`UNITREE_GO2_CFG`）

源码：`source/isaaclab_assets/isaaclab_assets/robots/unitree.py`

### 5.1 12 维关节结构与正则匹配
Go2 共 4 条腿（`FL` 前左、`FR` 前右、`RL` 后左、`RR` 后右），每条腿 3 个旋转关节：
* **`hip`（髋关节）**：左右侧摆（外展/内收）
* **`thigh`（大腿关节）**：前后摆动（迈步/蹬地）
* **`calf`（小腿/膝关节）**：弯曲/伸直（抬腿/缓冲）

`init_state.joint_pos` 通过 Python 正则匹配（`resolve_matching_names_values`）批量赋值，展开后正好 12 维：
* `.*L_hip_joint: 0.1`（2 个）、`.*R_hip_joint: -0.1`（2 个）
* `F[L,R]_thigh_joint: 0.8`（2 个）、`R[L,R]_thigh_joint: 1.0`（2 个）
* `.*_calf_joint: -1.5`（4 个）；`joint_vel: {".*": 0.0}`（12 个全置零）

### 5.2 电机模型与 PD 控制器（`DCMotorCfg`）
策略输出目标关节角 $q_{\text{target}}$ 后，底层 PD 控制器计算关节力矩并按直流电机特性限幅：
$$\tau = \text{clip}\Big(K_p (q_{\text{target}} - q) - K_d \dot{q},\; -\tau_{\max},\; +\tau_{\max}\Big)$$

* **Go2 默认参数**：`stiffness` ($K_p$) = `25.0`，`damping` ($K_d$) = `0.5`，`effort_limit` / `saturation_effort` = `33.5 N·m`，`velocity_limit` = `21.0 rad/s`，`friction` = `0.0`。
* **工程经验量级**：小型四足（12–15 kg）一般 $K_p \in [20, 40], K_d \in [0.5, 1.5]$；中大型四足（40–60 kg）$K_p \in [80, 160], K_d \in [2, 5]$；$K_p / K_d$ 通常在 20–50 倍左右，RL 偏爱稍软的 $K_p$ 以吸收落地冲击。

---

## 6. 核心 Reward 源码精读

> `velocity/mdp/__init__.py` 先 `from isaaclab.envs.mdp import *` 导入框架通用库，再 `from .rewards import *` 导入腿式移动专属奖励，因此配置中统一用 `mdp.xxx` 调用。

### 6.1 `track_lin_vel_xy_exp`（通用库：`isaaclab/envs/mdp/rewards.py`）
$$r = \exp\left( - \frac{(v_x^{\text{cmd}} - v_x^{\text{body}})^2 + (v_y^{\text{cmd}} - v_y^{\text{body}})^2}{\sigma^2} \right)$$
* **数学本质**：高斯函数 / RBF 核函数，将速度误差平滑映射为 $(0, 1]$ 的相似度得分。
* **为什么用指数核而非 $-e^2$**：
  1. **恒为正 $(0, 1]$，防止“自杀倾向”**：训练初期误差大时不会狂扣负分，避免策略学会“原地摔倒提前终止来止损”。
  2. **天然有界，数值极其稳定**：即使摔飞导致误差飙升，奖励仍被锁在 $(0, 1]$，防止 Critic Value Loss 和梯度爆炸。
  3. **方便配平权重**：满分固定为 `1.0`，与其他惩罚项容易对齐量级。
* **`std`（$\sigma$）取值经验**：人工超参，通常取目标指令量级的 `1/3 ~ 1/2`（Go2 速度范围 `[-1, 1]`，取 `std = sqrt(0.25) = 0.5`）。太小会导致初期无梯度学不动，太大会缺乏区分度。

### 6.2 `feet_air_time`（专属库：`velocity/mdp/rewards.py`）
* **落地瞬间检测**：`ContactSensor.compute_first_contact(env.step_dt)` 判断哪些脚刚好在当前 `0.02s` 步长内从悬空变为触地。
* **只在落地帧结算**：`sum((last_air_time - threshold) * first_contact)`，逼迫机器狗完成“抬腿 → 迈步 → 落地”完整周期，防止一直举腿不落地的 Reward Hacking。
* **阈值 `threshold = 0.5s`**：腾空不足 `0.5s` 的拖地小碎步反而得负分（解释了训练初期该项为负）。
* **静止门控**：乘以 `norm(cmd_xy) > 0.1`，要求原地站立时清零，防止机器狗原地踏步刷分。

### 6.3 `action_rate_l2`（通用库：`isaaclab/envs/mdp/rewards.py`）
* 计算 $\|a_t - a_{t-1}\|^2$ 并配负权重（Go2 默认 `-0.01`）。
* **作用**：在 50 Hz 控制频率下充当时间轴上的“平滑约束”，抑制相邻帧动作剧烈跳变导致的四腿高频抖动（保护真机电机）。
* **L2 平方优势**：对小幅微调宽容，对剧烈突变重罚；调参时负权重不宜过大（否则响应迟钝易摔倒，通常在 `-0.01 ~ -0.05`）。

---

## 7. 域随机化（DR）与课程学习机制

### 7.1 `EventCfg` 三种触发时机（`velocity_env_cfg.py`）

| 触发时机 | 触发频率 | 典型 DR 项 | 原因（物理 + 性能） |
| :--- | :--- | :--- | :--- |
| **`startup`** | 整个训练仅 1 次（4096 环境各分一套） | 摩擦系数 `physics_material`、机身配重 `add_base_mass`、质心偏移 `base_com` | 属于静态硬件/场地属性，且修改 PhysX 材质与惯量开销大。 |
| **`reset`** | 每局重置时（摔倒/超时） | 初始位姿 `reset_base`、初始关节角 `reset_robot_joints`、恒定外力 `base_external_force_torque` | 防止过拟合固定开局；仅改 GPU 状态张量，开销极低。 |
| **`interval`** | 行进中每隔几秒 | 随机速度冲击 `push_robot` | 模拟动态突发外力（被人踹一脚/撞击），训练抗冲击救回能力。 |

* **记忆口诀**：`startup` 随硬件与场地、`reset` 随开局姿势、`interval` 随半路挨踹。
* **`randomize_rigid_body_material` 原理**：在 `__init__` 预生成 `num_buckets=64` 组材质池（保证动摩擦 ≤ 静摩擦），启动时为 4096 个环境抽签并写入每只狗脚底刚体；若叠加场景级地面材质分区，PhysX 按合并模式（默认 `multiply`）计算实际摩擦 $\mu_{\text{实际}} = \mu_{\text{脚底}} \times \mu_{\text{地面}}$。
* **为何官方 Go2 默认关闭强 DR**：Baseline 定位是 1500 轮内快速收敛的最小基准，且父类 `velocity_env_cfg.py` 原本按 40 kg 级 ANYmal 调参，直接套用强推力/质心偏移对 15 kg 的 Go2 过猛。

### 7.2 地形课程学习与 GPU 并行采样
* **地形棋盘（`ROUGH_TERRAINS_CFG`）**：`10 行（0~9 级难度线性递增）× 20 列（6 种地形类型）`，开局随机撒在 `0~5` 级（`max_init_terrain_level=5`）。日志里的 `terrain_levels` 是 4096 个环境的平均等级（因此为小数，如 `3.53 → 5.73`）。
* **共享大脑 + 4096 分身 vs. A3C**：4096 只狗共享同一套 Actor-Critic 权重，在 GPU 上**同步锁步**采样，只汇总经验数据（`4096 × 24 = 98,304` 步/轮）统一做超大 Batch 的 PPO 梯度更新；相比 CPU 时代异步交梯度的 A3C，无陈旧梯度且样本高度去相关、吞吐量高出两个数量级。

---

## 8. Sim-to-Real 进阶设计与定量对拍思路

### 8.1 非对称 Actor-Critic（特权信息）
* **痛点**：真机上 `base_lin_vel`（IMU 积分易漂移、打滑时运动学反推失准）和完美 `height_scan` 均难以直接获取。
* **解法**：部署时只保留 Actor、扔掉 Critic。在 `ObservationsCfg` 中同时声明 `policy`（仅本体可测观测，加噪）和 `critic`（继承本体观测 + 追加 `base_lin_vel`、`height_scan`、真实摩擦/外力等无噪特权真值）。`RslRlVecEnvWrapper` 与 `rsl_rl` 会自动按组名分发，无需改动 PPO 代码。

### 8.2 OOD 压力测试定量对拍
* **为什么不能直接比训练曲线的 `mean_reward`**：Baseline（温室）与强 DR（魔鬼考场）训练难度不同，强 DR 训练分往往更低。
* **控制变量对拍方案**：将不同策略（`model_1499.pt`）放入**同一套测试场**、固定种子跑满 1000 步（20s），设置 3 档考场：
  1. **Nominal（正常路况）**：摩擦 `0.8`、无推搡（验证强 DR 基本盘未退化）。
  2. **Slippery（低摩擦冰面）**：摩擦 `0.2 ~ 0.3`（测抗打滑）。
  3. **Heavy Push（持续强推搡）**：每 4s 给 `±0.8 m/s` 冲击（测抗外力救回）。
* **4 个核心硬指标**：存活率（未触发 `base_contact` 占比）、平均存活步数（满分 1000）、速度跟踪 RMSE、动作平滑度/能耗（Action Rate / Torque L2）。
* **可选加分项**：导出 ONNX 到 **MuJoCo** 做跨物理引擎零样本 Sim-to-Sim 验证。

---

## 9. 后续调参 & 域随机化对比实验设计建议
因为官方 Baseline 几乎没开真实 DR（摩擦定死、推力关闭、质心关闭），正好可以设计高含金量的对照实验：
1. **实验组 A（Reward Shaping）**：
   * 提高 `feet_air_time`（如 `0.01 → 0.25`）、启用 `flat_orientation_l2`（如 `-1.0`）或增大 `action_rate_l2`（如 `-0.01 → -0.05`），观察步态抬腿高度、机身平稳度与能耗的 trade-off。
2. **实验组 B（强 Domain Randomization）**：
   * 真正打开摩擦随机 `(0.3, 1.2)` + 行进间推力干扰 `push_robot`（每 8–12s 给机身随机速度冲击 `±0.5 m/s`）+ 质心偏移 `base_com`；
   * 在**强扰动测试场景**（低摩擦冰面 + 持续推搡）下，对拍「Baseline vs. 强 DR 策略」的存活率与速度跟踪误差（完美复刻你在 `AP` 里的“对拍评测”思路！）。
