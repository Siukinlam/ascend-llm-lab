# Ascend LLM Lab

从零理解大语言模型（LLM）底层机制，并在 **华为昇腾（Ascend 910B → 950DT）** 服务器上跑通 **推理部署、并发压测、量化调优、断网离线交付与微调训练** 的工程化实操仓库。

> **核心原则：本地写脚本，云端跑验证。**  
> 所有环境体检、推理启动、压测、离线打包和训练脚本都在本地先写好并静态验证；租用 NPU 机器后直接 `git clone` 执行，把每一分钟算力费用花在真实验证和性能调优上。

---

## 仓库目录结构

```text
ascend-llm-lab/
├── docs/
│   ├── roadmap.md                  # 完整技术学习路线（910B 练手 → 950DT 标准）
│   ├── cann-compatibility.md       # 驱动 / CANN / PyTorch / vLLM-Ascend 版本避坑矩阵
│   └── troubleshooting.md          # 实操排错与故障复盘记录模板
├── 01-foundations/                 # Stage 1：Linux / Docker / Python(C++对照) / 显存计算（0 成本本地跑）
│   ├── README.md
│   ├── linux-server-essentials.md  # tmux / SSH 端口转发 / 进程与日志运维速成
│   ├── docker-mental-model.md      # 用 C++ 思维理解 Docker 与 NPU 设备挂载
│   ├── python-for-cpp-devs.md      # C++ 开发者速通 AI Python 代码阅读与编写
│   ├── vram_kv_calculator.py       # 零依赖 CLI：权重 + KV Cache + 并发数估算工具
│   └── test_vram_kv_calculator.py  # 单元测试
├── 02-llm-from-scratch/            # Stage 2：从零跑通 Transformer 推理与 KV Cache（0 成本本地跑）
│   ├── README.md
│   └── mini_gpt_kv_cache.py        # 纯 Python 演示 Prefill vs Decode 与 KV Cache 加速原理
├── 03-ascend-hello-world/          # Stage 3：免费昇腾 NPU 上机体检 & Transformers 7B/8B 推理
│   ├── README.md
│   ├── check_npu_env.sh            # 一键检查 npu-smi / CANN / torch_npu 矩阵算子
│   └── infer_transformers_npu.py   # 单卡 910B 原生 torch_npu 推理 + TTFT/吞吐计时
├── 04-serving-benchmark/           # Stage 4：生产级推理引擎（vLLM-Ascend / MindIE）与并发压测
│   ├── README.md
│   ├── launch_vllm_ascend.sh       # 单卡 / 多卡 TP=2/4 OpenAI 兼容服务启动脚本
│   ├── openai_client_smoke.py      # 流式接口冒烟测试（实测客户端 TTFT / Token/s）
│   └── benchmark_concurrency.sh    # 1~50 并发压测脚本模板
├── 05-tuning-and-offline/          # Stage 5：ModelSlim 量化、长上下文调优与政企断网离线交付
│   ├── README.md
│   └── offline_bundle.sh           # 镜像 + 依赖 + 权重离线打包与无网还原工具
├── 06-950dt-migration/             # Stage 6：昇腾 910B → 950DT 迁移要点（CANN 9.x / FP8-FP4 / PD 分离）
│   └── README.md
└── 07-ascend-training/             # Stage 7：昇腾微调与训练（torch_npu LoRA / LLaMA-Factory / MindSpeed）
    ├── README.md
    ├── lora_sft_ascend.py          # 支持 CPU 干跑 + NPU 实跑的 LoRA SFT 模板
    └── llamafactory_ascend_lora.yaml
```

---

## 快速开始（现在就能在本地 0 成本运行）

不需要 GPU/NPU，也不需要安装第三方依赖（纯 Python 3 标准库）：

```bash
# 1. 运行显存与 KV Cache 估算器（对比 Qwen2.5-7B/32B 在昇腾 910B 64GB vs 950DT 144GB 上的并发上限）
python3 01-foundations/vram_kv_calculator.py --model qwen2.5-7b --dtype bf16 --seq-len 4096 --concurrency 32 --card 910b
python3 01-foundations/vram_kv_calculator.py --model qwen2.5-32b --dtype int8 --seq-len 8192 --concurrency 16 --card 910b --tp 2
python3 01-foundations/vram_kv_calculator.py --model deepseek-r1-32b --dtype fp8 --seq-len 32768 --concurrency 16 --card 950dt

# 2. 运行单元测试，顺便熟悉 Python 的 unittest 与类型标注
python3 -m unittest discover -s 01-foundations -v

# 3. 亲眼看懂 Prefill vs Decode 与 KV Cache（打印每一步张量维度与计算量对比）
python3 02-llm-from-scratch/mini_gpt_kv_cache.py
```

---

## 低成本昇腾练手算力渠道

| 平台 | 硬件 | 计费方式 | 适用阶段 |
| :--- | :--- | :--- | :--- |
| **启智社区 (OpenI)** / **魔乐社区 (Modelers)** | Ascend 910 / 910B | 免费算力积分 / 新手额度 | Stage 3（`npu-smi`、CANN、`torch_npu` 跑通 7B） |
| **华为云 ModelArts** / 第三方昇腾算力云 | Ascend 910B (64GB) | 按小时 / 核时包按需付费 | Stage 4~5 & Stage 7（`vLLM-Ascend` 并发压测、量化、LoRA 微调） |
| **光合开发者社区 (SCNet)** | 海光 DCU | 新手免费机时 / 按核时 | 横向扩展对比（DTK / 类 ROCm 生态） |

**省钱铁律**：
1. 永远优先选官方预装好驱动与 CANN 的 Docker 镜像，不要在按小时计费的机器上从零编译驱动。
2. 本地写好脚本并跑通 `bash -n` / `python3 -m py_compile`，开机后只做拉取、运行、导出压测数据，测完立即关机释放。

---

## 学习进度打卡

- [ ] **Stage 1**：掌握 Linux (`tmux`/SSH 转发)、Docker 核心模型、C++→Python 读码与显存估算
- [ ] **Stage 2**：跑通纯 Python Mini-GPT，理解 Prefill (Compute-bound) vs Decode (Memory-bandwidth-bound) 与 KV Cache
- [ ] **Stage 3**：在免费昇腾环境跑通 `check_npu_env.sh` 与 `Qwen2.5-7B` 原生 `torch_npu` 推理
- [ ] **Stage 4**：用 `vLLM-Ascend` / `MindIE` 拉起 OpenAI 兼容 API，跑出 1/10/20/50 并发 TTFT 与吞吐报表
- [ ] **Stage 5**：完成 `ModelSlim` W8A8/W4A16 量化对比、长文本 Prefix Caching 调优与断网离线打包还原演练
- [ ] **Stage 6**：掌握 950DT 迁移要点（CANN 9.x、FP8/FP4、MTP 投机解码、PD 分离架构）
- [ ] **Stage 7**：在昇腾 910B 上跑通 LoRA SFT 微调（`torch_npu` / LLaMA-Factory），并理解 MindSpeed 分布式并行训练原理
