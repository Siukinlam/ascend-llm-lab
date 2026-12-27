# 昇腾实操排错与复盘日志（Troubleshooting Log）

遇到报错时，不要凭感觉乱改，按 **“环境层 → 硬件/通信层 → 框架/显存层 → 精度/算子层”** 四步逐层定位，并把每次真实排错记录沉淀下来。

---

## 高频典型故障速查

### 1. 找不到 NPU 或 `import torch_npu` 报错
- **典型现象**：`torch.npu.is_available()` 返回 `False`，或报 `libascendcl.so: cannot open shared object file`。
- **排查顺序**：
  1. 是否忘记加载 CANN 环境变量？执行：
     ```bash
     source /usr/local/Ascend/ascend-toolkit/set_env.sh
     ```
  2. Docker 启动时是否映射了所有必需设备？（`/dev/davinci0`、`/dev/davinci_manager`、`/dev/devmm_svm`、`/dev/hisi_hdc` 以及宿主机驱动目录 `/usr/local/Ascend/driver`）。
  3. 检查 `ASCEND_RT_VISIBLE_DEVICES` 是否设置了不存在的卡号。

### 2. 高并发 OOM（Out Of Memory）
- **典型现象**：单请求正常，一上 20~50 并发或 32K 长文本就报 NPU HBM 内存不足。
- **排查与解决**：
  1. 先用 `01-foundations/vram_kv_calculator.py` 核对理论权重 + KV Cache 显存是否已超单卡 64GB。
  2. 调低 `--max-num-seqs`（同时处理的并发序列上限）和 `--max-model-len`。
  3. 调整 `--gpu-memory-utilization`（vLLM-Ascend 中控制 NPU HBM 分配比例，默认过高时给 CANN 算子留的 workspace 不够，常降到 `0.85`~`0.90`）。
  4. 开启 `--enable-prefix-caching`（相同 System Prompt / RAG 前缀复用 KV Cache）。

### 3. 输出乱码、重复死循环或 `NaN`
- **典型现象**：模型输出全是感叹号、乱码或推理/训练 Loss 突然变 `NaN`。
- **排查顺序**：
  1. **dtype 溢出**：部分模型（尤其是 Qwen / DeepSeek 系）在 `fp16` 下容易上溢，优先改用 **`bf16`**。
  2. **量化校准问题**：W8A8 / W4A16 量化时检查校准集是否覆盖了真实业务分布（避免全英文校准集拿去跑中文长文）。
  3. **Chat Template 错配**：确认客户端调用的是 `/v1/chat/completions` 且服务端加载了正确的 `tokenizer_config.json`。

### 4. 多卡并行（TP=2/4）卡死或 HCCL 超时
- **典型现象**：单卡正常，一开 `--tensor-parallel-size 2` 就卡住或报 `HCCL timeout`。
- **排查顺序**：
  1. 检查 `npu-smi info -t topo` 查看卡间互联拓扑（HCCS / PCIe）。
  2. Docker 容器是否加了 `--shm-size=64g`（共享内存太小会导致多进程通信直接挂掉）和 `--net=host`。
  3. 检查环境变量 `HCCL_CONNECT_TIMEOUT`、`HCCL_IF_IP` 是否指向了正确的网卡。

---

## 个人真实踩坑记录（模板）

> 每次上机遇到新坑，复制下面模板追加一条，日后既能直接复用，也能整理成高质量避坑文章。

```markdown
### [YYYY-MM-DD] 问题简述（如：vLLM-Ascend 启动 Qwen2.5-32B 报 HCCL 初始化超时）
- **环境**：Ascend 910B x2 / CANN x.x / 镜像 tag
- **复现命令**：
- **报错关键日志**：
- **根因分析**：
- **最终解决方案**：
- **验证结果**：
```
