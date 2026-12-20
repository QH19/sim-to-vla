# 01. Isaac Sim & Isaac Lab 环境部署（AutoDL）

> 记录阶段一在 AutoDL 云端 GPU 主机上的环境搭建步骤、关键参数说明与避坑点。

---

## 1. 云端硬件与镜像选型

* **算力平台**：AutoDL
* **GPU**：`RTX 4090 (24GB)` × 1
  * *避坑提示*：`Isaac Sim` 渲染依赖光追核心（RT Core），**不要选 A100 / V100 / H100**；可选 `RTX 4090` / `4090D` / `3090 (24GB)`。若选 RTX 50 系列（Blackwell 架构），需改用 CUDA 12.8+ 镜像。
* **基础镜像**：`PyTorch 2.5.1 / Python 3.12 / Ubuntu 22.04 / CUDA 12.4`
* **磁盘分区**：
  * 系统盘 `/`：30G（**不要**放大型环境、缓存与代码）
  * 数据盘 `/root/autodl-tmp`：50G（单独挂载，所有环境、缓存、仓库均放此处）

---

## 2. 部署步骤

### 2.1 检查 GPU 与磁盘
> 注：AutoDL 已停止维护 `source /etc/network_turbo`（学术加速），直接跳过，改用国内镜像源。

```bash
nvidia-smi
df -h / /root/autodl-tmp
```

### 2.2 创建独立的 Python 3.10 Conda 环境
`Isaac Sim 4.5.0` 底层 C++ 扩展强绑定 **Python 3.10**，无法直接运行在镜像默认的 Python 3.12 中。

```bash
export PIP_CACHE_DIR=/root/autodl-tmp/pip_cache
mkdir -p /root/autodl-tmp/conda_envs /root/autodl-tmp/pip_cache
conda create -p /root/autodl-tmp/conda_envs/isaaclab python=3.10 -y

# 若提示 CondaError: Run 'conda init' before 'conda activate'
conda init
source ~/.bashrc

conda activate /root/autodl-tmp/conda_envs/isaaclab
```

> **关于 `-p`（指定路径）vs `-n`（指定名称）**：
> * 正常本地开发且磁盘空间充裕时，用 `conda create -n isaaclab python=3.10` 更方便，激活只需 `conda activate isaaclab`。
> * 但在 AutoDL 上，`-n` 默认会把环境装进系统盘 `/root/miniconda3/envs/`，`Isaac Sim` + `PyTorch` 会迅速撑爆 30G 系统盘；因此这里用 **`-p`** 强制把环境建在 50G 数据盘 `/root/autodl-tmp/conda_envs/isaaclab` 中，以节省系统盘空间。

### 2.3 安装 PyTorch (CUDA 12.4) 与 Isaac Sim 4.5.0
```bash
pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install 'isaacsim[all,extscache]==4.5.0' -i https://pypi.tuna.tsinghua.edu.cn/simple --extra-index-url https://pypi.nvidia.com
```
参数说明：
* `[all]`：一次性装齐 Isaac Sim 所有可选扩展组件。
* `[extscache]`：预装所有扩展的二进制缓存，避免首次启动时联网逐个下载导致卡死或超时。
* `-i 清华源` + `--extra-index-url https://pypi.nvidia.com`：普通依赖走国内源加速，NVIDIA 专有包从官方源拉取。

### 2.4 克隆 Isaac Lab (`v2.1.1`) 并安装 `rsl-rl`
> 注：`IsaacLab` 的 `main` 分支已升级到 `v3.x`，与 `Isaac Sim 4.5.0` 匹配的稳定 tag 为 **`v2.1.1`**。

```bash
cd /root/autodl-tmp
git clone https://github.com/isaac-sim/IsaacLab.git
# 若 GitHub 克隆较慢，可替换为代理前缀：
# git clone https://ghproxy.com/https://github.com/isaac-sim/IsaacLab.git

cd IsaacLab
git checkout v2.1.1
./isaaclab.sh --install rsl_rl
```
* 说明：`./isaaclab.sh --install rsl_rl` 会自动将 `torch` 升级为 `2.7.0+cu128`（pip 包自带 CUDA 运行库，不影响系统驱动），无需手动干预。

---

## 3. 踩坑记录：`flatdict` 编译失败导致 `No module named 'isaaclab'`
* **现象**：运行 `train.py` 报错 `ModuleNotFoundError: No module named 'isaaclab'`，检查 `pip list | grep isaaclab` 发现缺少 `isaaclab` 核心包（仅装了 `isaaclab_assets`、`isaaclab_tasks` 等）。
* **原因**：新版 `setuptools` 移除了 `pkg_resources`，导致 `isaaclab` 的依赖 `flatdict==4.0.1` 在构建 wheel 时报错。
* **解决方案**：固定 `setuptools<81` 并用 `--no-build-isolation` 编译安装 `flatdict`，再补装 `source/isaaclab`：
  ```bash
  pip install "setuptools<81" -i https://pypi.tuna.tsinghua.edu.cn/simple
  pip install --no-build-isolation "flatdict==4.0.1" -i https://pypi.tuna.tsinghua.edu.cn/simple
  pip install -e source/isaaclab -i https://pypi.tuna.tsinghua.edu.cn/simple
  ```
* **验证命令**（首次启动输入 `Yes` 接受 EULA）：
  ```bash
  python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
  ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Rough-Unitree-Go2-v0 --num_envs 64 --max_iterations 5 --headless
  ```

### 3.2 缺少 `libSM.so.6` / `libXt.so.6` 导致 PhysX 插件加载失败
* **现象**：启动仿真时报错 `libSM.so.6: cannot open shared object file`、`libXt.so.6: cannot open shared object file`，随后引发 `libhdx.so` 和 `omni.physx` 连锁加载失败。
* **原因**：AutoDL 精简 Ubuntu 镜像缺少 Omniverse USD 依赖的基础 X11 运行库。
* **解决方案**：
  ```bash
  apt-get update && apt-get install -y libsm6 libxt6 libxext6 libxrender1 libxi6 libglu1-mesa
  ```

---

## 4. 常用省钱与防丢策略
* 跑训练时正常开机（4090）；仅改代码/查日志时可使用 AutoDL **无卡模式开机**。
* 连续长时间关机（约 15 天）实例会被回收，**代码、配置与轻量结果及时 `git push` 到远程仓库**。
