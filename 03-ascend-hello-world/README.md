# Stage 3：打通华为昇腾 NPU "Hello World"（免费算力练手）

拿到免费昇腾算力（**启智社区 OpenI** / **魔乐社区 Modelers**）或按小时租到单卡 910B 后，按下面 3 步执行，**15 分钟内完成首次上机闭环**。

---

## Step 1：先做环境一键体检（记录软硬件基线）

```bash
bash 03-ascend-hello-world/check_npu_env.sh
```

把输出里的 `Driver`、`CANN`、`PyTorch`、`torch_npu` 版本顺手记回 [docs/cann-compatibility.md](../docs/cann-compatibility.md)。

---

## Step 2：下载 7B/8B 开源模型（国内加速）

国内机器下载 HuggingFace 经常超时，推荐用 **ModelScope（魔搭）** 或 HuggingFace 镜像：

```bash
# 方式 A：HF 镜像（需安装 huggingface_hub）
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir /data/models/Qwen2.5-7B-Instruct

# 方式 B：魔搭 ModelScope（国内最快）
pip install -U modelscope
modelscope download --model Qwen/Qwen2.5-7B-Instruct --local_dir /data/models/Qwen2.5-7B-Instruct
```

---

## Step 3：原生 `transformers` + `torch_npu` 跑通单卡对话推理

```bash
python3 03-ascend-hello-world/infer_transformers_npu.py \
  --model-path /data/models/Qwen2.5-7B-Instruct \
  --prompt "请用三句话向 C++ 工程师解释什么是 LLM 的 KV Cache。" \
  --max-new-tokens 128
```

### 本阶段验收标准
- [ ] 能独立看懂 `npu-smi info` 的芯片型号、HBM 显存占用（Memory-Usage）、功耗与温度。
- [ ] `check_npu_env.sh` 全部检查项 PASS，确认 `torch_npu` 矩阵乘法正常跑在 `npu:0`。
- [ ] 成功加载 7B 模型并输出流畅中文回答，同时记录下原生 `transformers` 的单路生成速度（方便在 Stage 4 与 `vLLM-Ascend` 做速度对比）。
