# Linux 服务器运维速成（大模型部署只用掌握这 20% 高频命令）

租昇腾云服务器后，你面对的是一个没有图形界面的 Linux 终端。下面只列 **大模型部署/训练每天都会用到** 的 6 组命令。

---

## 1. `tmux`：防断连神器（上机第一件事！）

SSH 一旦断网，你终端里正在下载的 60GB 模型或跑了 2 小时的压测/微调就会直接被杀掉。**永远先开 `tmux` 再干活。**

```bash
# 新建一个名为 serve 的持久化会话
tmux new -s serve

# 在里面跑耗时任务（比如拉模型、起 vLLM 服务）
# 想暂时退回原终端但让任务继续在后台跑：
#   按 Ctrl+b，松手，再按 d  （detach）

# 查看当前有哪些后台会话
tmux ls

# 重新连回去看日志
tmux attach -t serve

# 彻底关掉某个会话
tmux kill-session -t serve
```

> **翻页看历史日志**：在 `tmux` 里不能直接用鼠标滚轮时，按 `Ctrl+b` 再按 `[` 进入滚动模式，用方向键/PageUp 翻页，按 `q` 退出。

---

## 2. SSH 端口转发：把远程 8000 端口映射到本地浏览器/脚本

云服务器防火墙通常不会把 8000（vLLM API）或 7860（Gradio/WebUI）直接暴露在公网上。用 `-L` 建立安全隧道：

```bash
# 在你自己的电脑上执行：
# 把远程服务器的 127.0.0.1:8000 映射到你本地的 127.0.0.1:8000
ssh -L 8000:127.0.0.1:8000 root@<服务器IP> -p <SSH端口>
```

连上之后，你在自己电脑上访问 `http://127.0.0.1:8000/v1/models`，流量会自动通过 SSH 加密转发到远程昇腾服务器。

---

## 3. 硬件、磁盘与内存排查（防“磁盘满导致模型下到一半崩掉”）

```bash
df -h                     # 看各个盘剩余空间（7B模型约15GB，32B约65GB，72B约145GB！）
du -sh /data/*            # 看目录下每个文件夹占了多大空间
free -h                   # 看宿主机 CPU 内存（加载大模型权重时主机内存也会瞬间飙高）
lscpu | head -n 20        # 看 CPU 核心数与架构（注意区分 x86_64 还是 ARM/aarch64！）
uname -m                  # 最关键：昇腾服务器很多是 aarch64 (ARM)，拉 Docker 镜像必须选对架构！
```

> **血泪坑提醒**：华为昇腾服务器（鲲鹏 + 昇腾）大量是 **`aarch64`（ARM64）** 架构，不是 Intel/AMD 的 `x86_64`！拉镜像、下 `.whl` 离线包之前**永远先敲 `uname -m`**。

---

## 4. 进程与端口排查（解决“端口被占用 / 显存没释放”）

```bash
# 看是谁占着 8000 端口
ss -tlnp | grep 8000

# 查正在运行的 python / vllm 进程
ps aux | grep -E "python|vllm|mindie"

# 优雅结束进程（先用普通 kill，杀不掉再用 -9）
kill <PID>
kill -9 <PID>

# 昇腾卡专用：查看 NPU 显存占用和卡上挂着的进程 PID
npu-smi info
```

---

## 5. 日志查看与过滤（排查报错核心手法）

```bash
# 实时追踪日志最后 100 行
tail -f -n 100 server.log

# 在大日志里搜索报错关键字（-i 忽略大小写，-n 显示行号，-C 3 显示前后 3 行上下文）
grep -in -C 3 "error\|oom\|exception\|hccl" server.log

# 启动服务时同时把日志打印到屏幕并保存到文件
bash launch_vllm_ascend.sh 2>&1 | tee server.log
```

---

## 6. 环境变量与脚本执行权限

```bash
# 给自己写的脚本加可执行权限
chmod +x check_npu_env.sh

# 昇腾环境每次开新终端都要加载 CANN 环境变量（核心！）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 指定当前命令只使用 0 号和 1 号昇腾卡（类似 CUDA 的 CUDA_VISIBLE_DEVICES）
export ASCEND_RT_VISIBLE_DEVICES=0,1

# 检查语法错误（不真正执行脚本！本地写完必跑）
bash -n launch_vllm_ascend.sh
```
