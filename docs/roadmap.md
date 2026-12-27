# 华为昇腾（910B → 950DT）大模型部署、调优与训练自学路线

本路线以 **“拿 910B 低成本练手，按 950DT 标准构建能力，同时打通推理部署与微调训练”** 为目标，周期约 **6~10 周**，总算力预算控制在 **200~500 元** 以内。

---

## 整体阶段规划

### Stage 1：补齐前置地基（第 1~2 周，0 元本地完成）
- **Linux 运维核心**：`tmux` 会话保活（防 SSH 断连丢进程）、SSH 端口转发（`-L`）、进程/显存/磁盘排查、环境变量与 Shell 脚本排错。
- **Docker 容器化思维**：理解 Image 与 Container、目录挂载（`-v`）、端口映射（`-p`）、宿主机设备直通（`--device` 映射 `/dev/davinci*`）、镜像导出与离线加载（`docker save` / `docker load`）。
- **Python 工程读码与改写（面向 C++ 背景）**：快速阅读 PyTorch / Transformers 代码中的张量维度、字典配置、装饰器、上下文管理器（`with torch.no_grad()`）和命令行入口（`argparse`）。
- **大模型推理显存与指标模型**：
  - 显存公式：`总显存 ≈ 模型权重 + KV Cache + 激活值与框架预留`
  - 精度与带宽：FP16 / BF16 (2B)、FP8 / INT8 (1B)、INT4 / FP4 (0.5B)
  - 核心指标：首字时延 **TTFT**（由 Prefill 算力决定）、单路生成速度 **TPOT / Token/s**（由 Decode 显存带宽决定）、系统总吞吐 **Throughput (tok/s)**、**Continuous Batching** 与 **PagedAttention**。

### Stage 2：从零理解 LLM 核心结构（第 2 周，0 元本地完成）
- 不依赖黑盒框架，跑通最小 Transformer 解码器前向推理：
  - `Tokenize → Embedding → RMSNorm → RoPE → GQA Attention (+ KV Cache) → SwiGLU FFN → LM Head`
- 通过代码直观验证：为什么 **Prefill** 是一次矩阵乘（算力受限），而 **Decode** 每步只吐 1 个 token 需要反复搬运全部权重和 KV Cache（访存带宽受限）——这也直接解释了为什么昇腾 950DT 把 HBM 带宽拉升到 4TB/s。

### Stage 3：打通昇腾 NPU "Hello World"（第 3 周，免费算力）
- **推荐平台**：启智社区（OpenI）或魔乐社区（Modelers）免费 NPU 额度。
- **核心任务**：
  1. 熟悉 `npu-smi info` 查看芯片型号、显存、功耗、温度与进程。
  2. 理解软件栈分层：`驱动与固件 (Driver/Firmware) → CANN (异构计算架构) → torch_npu (PyTorch 适配插件) → 上层框架 (Transformers / vLLM-Ascend / MindIE)`。
  3. 拉起官方预装镜像，运行 `03-ascend-hello-world/check_npu_env.sh` 与 `infer_transformers_npu.py`，在单卡 910B 上加载 `Qwen2.5-7B-Instruct` 或 `DeepSeek-R1-Distill-Qwen-7B` 跑通对话并记录单路速度。

### Stage 4：生产级推理引擎部署与压测（第 4~5 周，按小时租 910B）
- **核心框架**：华为昇腾重点掌握 **`vLLM-Ascend`** 与 **`MindIE`**（横向可了解海光 DCU 的 vLLM / SGLang）。
- **核心任务**：
  1. 拉起兼容 OpenAI Chat Completions 格式的 API 服务（单卡 7B/14B + 多卡 TP=2/4 跑 32B/72B）。
  2. 编写并执行流式客户端冒烟测试（`openai_client_smoke.py`）。
  3. 使用 `vLLM benchmark_serving` 或 `EvalScope` 模拟 **1 / 10 / 20 / 50 并发**，记录 **TTFT (Mean/P99)**、**TPOT** 与 **总吞吐量**，输出规范的压测验收报告。

### Stage 5：进阶调优与政企断网离线交付（第 6~7 周）
- **量化与显存优化**：使用昇腾 **ModelSlim** 将 BF16 模型做 **W8A8** 或 **W4A16** 量化，对比量化前后的显存占用、并发上限、吞吐增益与评测精度损失。
- **长上下文与防 OOM 调优**：针对 32K / 100K 长文本，开启 **Prefix Caching（前缀缓存）**，调优 `--max-num-seqs`、`--max-model-len`、`--gpu-memory-utilization`（NPU 显存占比）和 chunked prefill。
- **政企断网离线交付全演练**：模拟无外网机房，在有网环境用 `05-tuning-and-offline/offline_bundle.sh` 完整打包 Docker 镜像、模型权重、Python 离线 wheel 依赖和校验清单（SHA256），再于断网环境还原并拉起服务。

### Stage 6：昇腾 910B → 950DT 生态迁移（贯穿第 6~8 周）
80% 以上在 910B 练熟的容器化部署、排错、调参、压测和离线交付技能可直接平移至 950DT，重点补齐 3 个代际变化：
1. **软件栈升级至 CANN 9.x**（9.1.0 / 9.2.0+）：不再沿用 910B 常见的旧版 CANN 8.x 镜像。
2. **量化重心转向 FP8 / FP4 / MXFP4 / HiF8**：配合单卡 144GB HiZQ 2.0 HBM（4TB/s 带宽），调优重点变为 **FP8 / W4A4 + MTP 投机解码 + EP（专家并行）**。
3. **拓扑升级为 PD 分离与超节点**：950PR 主攻 Prefill，950DT 主攻 Decode 与训练，重点理解多机 PD 分离拓扑与灵衢（UB）互联跨机调度。

### Stage 7：昇腾大模型微调与训练（第 7~10 周）
- **Layer A（单卡 LoRA SFT）**：理解训练显存构成（权重 + 梯度 + AdamW 优化器状态 + 激活值）、梯度检查点（Gradient Checkpointing）和 LoRA 低秩适配，在 910B 上用 `torch_npu` + `peft` 跑通 7B LoRA 微调。
- **Layer B（工程化微调框架）**：使用 **LLaMA-Factory（昇腾 NPU 适配）** 完成领域数据 SFT、合并 LoRA 权重并无缝导入 Stage 4 的 `vLLM-Ascend` 提供服务（形成「训练 → 评测 → 量化 → 部署」闭环）。
- **Layer C（多机多卡分布式训练原理）**：学习 **MindSpeed / MindSpeed-LLM**（Megatron-LM 昇腾适配）中的 3D 并行（DP / TP / PP）、ZeRO、重计算与 HCCL 集合通信，理解集群 MFU（算力利用率）瓶颈排查思路。

---

## 新手最容易踩的 3 个坑

1. **版本地狱**：Driver/Firmware、CANN、Python、PyTorch、`torch_npu` 和推理框架强绑定。**铁律：先查官方兼容性矩阵表，直接拉官方 Docker 镜像，不要自己 `pip install --upgrade` 乱升版本。**
2. **只看单路出字，不做并发压测**：单用户能吐字不代表能交付，务必用真实 prompt 长度与 10~50 并发压出 TTFT P99 和吞吐拐点。
3. **忽略离线交付能力**：政企与金融内网通常完全断网，提前演练好离线打包和 SHA256 校验，能省掉现场 90% 的返工时间。
