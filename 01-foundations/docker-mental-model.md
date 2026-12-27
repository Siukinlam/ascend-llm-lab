# 给 C++ 开发者的 Docker 心智模型（含昇腾 NPU 容器挂载全解）

你之前只在 AI 编程里用过 Docker，感觉它像一团黑盒。其实用 **C++ 的概念** 对照，5 分钟就能彻底吃透。

---

## 1. 一张表建立心智模型（C++ ↔ Docker）

| Docker 概念 | C++ / 操作系统类比 | 一句话理解 |
| :--- | :--- | :--- |
| **Dockerfile** | `CMakeLists.txt` + 源码 | 构建环境的配方说明书 |
| **Image（镜像）** | 编译好的静态可执行文件 / `class` 定义 | 只读模板，里面已经打包好了 Ubuntu + CANN + Python + PyTorch + `vLLM-Ascend` |
| **Container（容器）** | 运行起来的进程 / `new` 出来的对象实例 | 镜像跑起来后的活体环境；删掉容器不会毁掉镜像 |
| **Volume (`-v`)** | 指针 / 软链接指向宿主机目录 | **容器删了里面改动会丢**，把模型权重和代码目录 `-v` 挂进去，改完数据留在宿主机盘上 |
| **Port (`-p`)** | 端口转发 / 反向代理 | 把容器内部的 8000 端口暴露到宿主机的 8000 端口 |
| **Device (`--device`)** | 硬件句柄直通 | 容器默认隔离看不到 NPU 芯片，必须显式把 `/dev/davinci*` 传进去 |
| **Shared Memory (`--shm-size`)** | 进程间共享内存 (`/dev/shm`) | Docker 默认只有 64MB！多卡 PyTorch / vLLM 通信必爆，必须调大到 `32g`~`64g` |

---

## 2. 逐行拆解一条真实的昇腾 `docker run` 命令

别死背，把下面每一行当成函数参数看：

```bash
docker run -itd \                                         # -i交互 -t终端 -d后台运行（不会一退终端就关机）
  --name vllm-ascend-dev \                                # 给这个容器起个名字，方便进出和管理
  --net=host \                                            # 直接复用宿主机网络（容器里开 8000 端口，宿主机直接就是 8000）
  --shm-size=64g \                                        # 调大共享内存，防止多卡 TP / DataLoader 崩溃
  --device=/dev/davinci0 \                                # 挂载 0 号昇腾卡（多卡就加 davinci1, davinci2...）
  --device=/dev/davinci_manager \                         # 昇腾设备管理节点（必挂）
  --device=/dev/devmm_svm \                               # 昇腾内存管理节点（必挂）
  --device=/dev/hisi_hdc \                                # 昇腾主机-芯片通信通道（必挂）
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \ # 只读挂载宿主机 NPU 驱动（容器 CANN 要调宿主机驱动！）
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \   # 把宿主机的 npu-smi 监控命令也挂进容器
  -v /data/models:/models:ro \                            # 把宿主机大模型目录挂到容器内 /models（只读防误删）
  -v /data/ascend-llm-lab:/workspace \                    # 把本代码仓库挂到容器内 /workspace（读写）
  -w /workspace \                                         # 进容器后的默认工作目录
  quay.io/ascend/vllm-ascend:latest \                     # 要启动的官方镜像名:版本号（实际请锁定具体版本 Tag！）
  /bin/bash                                               # 容器启动后跑的初始进程
```

### 记住 3 个最容易踩的坑
1. **为什么驱动要从宿主机 `-v` 挂进去？**  
   内核驱动绑定在宿主机操作系统上，镜像里只装 CANN 用户态库，不装宿主机驱动。如果不把 `/usr/local/Ascend/driver` 挂进去，容器里 `npu-smi` 和 `torch_npu` 全部失灵。
2. **为什么镜像 Tag 别用 `:latest`？**  
   生产与排错时必须写死明确版本（例如 `:v0.7.3rc1`），否则明天换台机器拉到的 `:latest` 可能版本变了导致不兼容。
3. **容器里装的东西怎么持久化？**  
   原则：**不要在容器里手改一堆东西指望永远留着**。代码与脚本放 `-v /data/ascend-llm-lab:/workspace`（存在宿主机上），模型放 `/data/models`，环境靠固定镜像 Tag 复现。

---

## 3. 日常最高频的 8 条 Docker 操作命令

```bash
docker images                              # 查看本地已下载的镜像
docker ps -a                               # 查看所有容器（运行中 + 已停止）
docker exec -it vllm-ascend-dev /bin/bash  # 进入正在运行的容器终端（最常用！）
docker logs -f --tail 100 vllm-ascend-dev  # 不进容器直接看它的输出日志
docker stop vllm-ascend-dev                # 停止容器
docker start vllm-ascend-dev               # 重新启动已停止的容器
docker rm -f vllm-ascend-dev               # 强制删除容器（-v 挂载的宿主机文件不会丢！）

# 政企断网离线交付必用（Stage 5 会用脚本自动化）：
docker save <镜像名:tag> | gzip > image.tar.gz   # 外网机导出镜像为压缩包
docker load -i image.tar.gz                      # 内网断网机导入镜像
```
