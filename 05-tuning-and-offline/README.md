# Stage 5：量化调优、长上下文防 OOM 与政企断网离线交付

能把 7B/32B 跑起来只是入门；能把 **显存压下去、高并发不 OOM、在完全断网的内网机房一次拉起服务**，才是企业交付的核心竞争力。

---

## 1. 量化与显存优化（ModelSlim：W8A8 / W4A16）

在昇腾 910B（64GB）上，32B BF16 权重就要约 61GB，单卡根本装不下；而做完 **W8A8** 或 **W4A16** 量化后：
- **W8A8（权重 INT8 + 激活 INT8）**：权重显存减半，且在昇腾 910B INT8 Cube 单元上获得显著算力增益，适合追求高吞吐的生产服务。
- **W4A16（权重 INT4 + 激活 FP16/BF16）**：权重显存直接压到 1/4（32B 模型压缩到 ~17GB，单卡 910B 就能跑起来还能留出 40GB 给 KV Cache！）。

### 量化验收三维度（缺一不可）
1. **显存降幅**：实测权重占用与最大并发提升倍数。
2. **吞吐收益**：复用 Stage 4 压测脚本对比 BF16 vs W8A8/W4A16 的 TTFT 与总吞吐。
3. **精度回归**：用中文/代码/业务真实样例（或 EvalScope / C-Eval / GSM8K 子集）确认没有出现逻辑退化或乱码。

---

## 2. 长上下文（32K / 100K）与高并发防 OOM 调优清单

1. **开启 Prefix Caching**：`--enable-prefix-caching`。在 RAG、多轮对话、固定长 System Prompt 场景下，相同前缀只算一次 Prefill，TTFT 可直降 50%~80%。
2. **控制单卡显存比例**：`--gpu-memory-utilization 0.85`~`0.88`，给 CANN 融合算子与通信留足 workspace，避免突发 OOM。
3. **合理封顶并发队列**：结合 `01-foundations/vram_kv_calculator.py` 算出的安全并发上限，设置 `--max-num-seqs` 与 `--max-model-len`，宁可让超出的请求在队列里平稳排队，也不要把 KV Cache 撑爆触发整机重算/驱逐（preemption）。

---

## 3. 政企断网内网离线交付演练

政企、高校与金融涉密机房通常 **完全断网**，且 CPU 架构可能是 **`aarch64`（鲲鹏 ARM）**。务必在有网机器上提前演练完整离线打包流程：

### 外网机打包
```bash
# 确认目标内网机的 CPU 架构（x86_64 或 aarch64）！
bash 05-tuning-and-offline/offline_bundle.sh pack \
  --image quay.io/ascend/vllm-ascend:<你的实测版本Tag> \
  --model-dir /data/models/Qwen2.5-7B-Instruct \
  --out-dir /data/offline_bundle_qwen7b
```

### 拷贝至断网内网机后校验与还原
```bash
bash 05-tuning-and-offline/offline_bundle.sh unpack \
  --bundle-dir /data/offline_bundle_qwen7b
```

### 离线交付现场 Checklist
- [ ] 核对内网宿主机 `uname -m` 与镜像架构一致。
- [ ] 核对内网宿主机 `npu-smi info` 驱动版本满足容器内 CANN 最低要求。
- [ ] `sha256sum -c SHA256SUMS.txt` 校验全部通过（大权重拷贝极易因 U 盘/传输中断损坏导致莫名其妙加载报错）。
- [ ] 启动容器时显式关闭任何联网检查（`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`）。
