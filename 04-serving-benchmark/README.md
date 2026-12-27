# Stage 4：生产级推理引擎部署（vLLM-Ascend / MindIE）与并发压测

原生 `transformers` 只能做单路测试。真正的职场交付与接私单，核心看的是 **高并发下的首字时延（TTFT P99）与总吞吐稳定性**。

---

## 1. 拉起兼容 OpenAI 格式的 `vLLM-Ascend` 服务

### 单卡 910B 跑 7B/14B
```bash
MODEL_PATH=/data/models/Qwen2.5-7B-Instruct \
SERVED_MODEL_NAME=qwen2.5-7b \
TP_SIZE=1 \
MAX_MODEL_LEN=8192 \
bash 04-serving-benchmark/launch_vllm_ascend.sh
```

### 双卡/四卡 910B 跑 32B/72B（张量并行 TP=2 / TP=4）
```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
MODEL_PATH=/data/models/Qwen2.5-32B-Instruct \
SERVED_MODEL_NAME=qwen2.5-32b \
TP_SIZE=2 \
MAX_MODEL_LEN=16384 \
bash 04-serving-benchmark/launch_vllm_ascend.sh
```

---

## 2. 流式客户端冒烟测试（零依赖，可直接在本地或服务器跑）

```bash
python3 04-serving-benchmark/openai_client_smoke.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen2.5-7b \
  --prompt "简述 vLLM 中 PagedAttention 和 Continuous Batching 解决的核心问题。"
```

脚本会以 SSE 流式读取响应，实测打印客户端视角的 **TTFT（首字时延）**、**总耗时** 与 **输出速率（char/s & 估算 tok/s）**。

---

## 3. 阶梯并发压测（1 → 10 → 20 → 50 并发）

```bash
MODEL_PATH=/data/models/Qwen2.5-7B-Instruct \
SERVED_MODEL_NAME=qwen2.5-7b \
bash 04-serving-benchmark/benchmark_concurrency.sh
```

### 交付验收报表模板（每次压测后整理到仓库）

| 硬件配置 | 模型 & 精度 | 推理框架 | 输入/输出长度 | 并发数 | TTFT Mean (ms) | TTFT P99 (ms) | TPOT (ms) | 总吞吐 (tok/s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1x 910B (64GB) | Qwen2.5-7B BF16 | vLLM-Ascend | 1024 / 512 | 1 | _待测_ | _待测_ | _待测_ | _待测_ |
| 1x 910B (64GB) | Qwen2.5-7B BF16 | vLLM-Ascend | 1024 / 512 | 10 | _待测_ | _待测_ | _待测_ | _待测_ |
| 1x 910B (64GB) | Qwen2.5-7B BF16 | vLLM-Ascend | 1024 / 512 | 20 | _待测_ | _待测_ | _待测_ | _待测_ |
| 1x 910B (64GB) | Qwen2.5-7B BF16 | vLLM-Ascend | 1024 / 512 | 50 | _待测_ | _待测_ | _待测_ | _待测_ |

---

## 关于 MindIE（华为官方推理引擎）
在政企信创标书里，甲方经常明确要求 **MindIE** 而非社区版 vLLM。完成 `vLLM-Ascend` 后，建议按同样套路体验一次 MindIE：
- 配置文件通常位于 `/usr/local/Ascend/mindie/latest/mindie-service/conf/config.json`（关注 `modelWeightPath`、`npuDeviceIds`、`worldSize`、`maxSeqLen`、`maxBatchSize`）。
- MindIE 同样暴露 OpenAI 兼容接口，**直接复用本目录的 `openai_client_smoke.py` 和压测脚本**即可做横向对比（`vLLM-Ascend` vs `MindIE`）。
