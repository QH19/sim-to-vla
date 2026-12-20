# 02. VS Code Remote-SSH 连接 AutoDL 指南

> 非必需项；但需要预览服务器生成的曲线图、GIF 视频、TensorBoard 或翻阅 `/root/autodl-tmp/IsaacLab` 源码时，使用 VS Code Remote-SSH 会比纯终端方便很多。

---

## 1. 前置准备（本地 Windows）
1. 在 VS Code 扩展商店安装 **`Remote - SSH`** 插件。
2. 在 AutoDL 控制台找到对应实例，复制 **SSH 登录指令** 和 **密码**（格式通常为 `ssh -p <端口> root@<主机地址>`）。

---

## 2. 配置连接
1. 在 VS Code 中按 `Ctrl + Shift + P`，输入并选择 **`Remote-SSH: Connect to Host...`**。
2. 选择 **`Add New SSH Host...`**，直接粘贴 AutoDL 给的 SSH 命令：
   ```text
   ssh -p <端口> root@<主机地址>
   ```
3. 选择保存到默认配置文件（如 `C:\Users\<用户名>\.ssh\config`）。
4. 再次按 `Ctrl + Shift + P` → `Remote-SSH: Connect to Host...`，选中刚添加的主机，系统选择 **`Linux`**，输入 AutoDL 提供的密码即可连上。

---

## 3. 常用技巧
* **打开工作目录**：连接成功后，点击左侧资源管理器「打开文件夹」，输入 `/root/autodl-tmp`。
* **端口转发看 TensorBoard**：
  * 在云端终端启动 `tensorboard --logdir <日志目录> --port 6006`。
  * VS Code 底部切换到 **「端口（Ports）」** 面板，点击添加 `6006`，即可在本地浏览器直接打开 `http://localhost:6006` 查看曲线。
* **无卡模式同样可用**：AutoDL 使用「无卡模式开机」时 SSH 依然畅通，可以低成本连上去整理文件、看日志或改代码。
* **更换实例与清理旧配置**：
  * 同一台实例关机再开机一般无需重配（若端口变化，直接修改 `C:\Users\<用户名>\.ssh\config` 中的 `Port` 即可）。
  * 克隆或新建实例会新增一条配置（不会覆盖旧记录）。若要删除已销毁的旧实例记录，按 `Ctrl + Shift + P` → **`Remote-SSH: Open SSH Configuration File`** → 打开 `.ssh/config`，直接删掉对应 `Host ...` 及其下方缩进的那几行并保存即可。

---

## 4. 常见排错：文件树一直转圈 / 端口转发回车无效
* **现象**：SSH 连接已建立，但左侧文件浏览器长时间转圈，底部 `Ports` 面板输入 `6006` 回车后消失。
* **原因**：VS Code Remote-SSH 默认开启的新连接协议（`useExecServer`）在部分 Docker 容器环境下会卡死。
* **解决方法**：
  1. 点击 VS Code 左下角齿轮图标 → **设置（Settings）**（或 `Ctrl + ,`），搜索 **`useExecServer`**，取消勾选 **`Remote.SSH: Use Exec Server`**。
  2. 在服务器终端清理残留进程后重连：
     ```bash
     pkill -f vscode-server
     rm -rf ~/.vscode-server/cli/servers/*
     ```
