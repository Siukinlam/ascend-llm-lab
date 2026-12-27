# Stage 2：从零理解 LLM 核心结构与 KV Cache（0 元本地跑）

很多工程师只背命令行参数，一旦碰到「为什么首字慢（TTFT）但后面快」「为什么长文本显存爆炸」「为什么 950DT 拼命堆 4TB/s HBM 带宽和 PD 分离」就一头雾水。

本目录用一个 **零第三方依赖的纯 Python 最小 Decoder 实现**，让你亲眼看到大模型内部到底发生了什么。

---

## 现代开源 LLM（Qwen2.5 / DeepSeek / LLaMA）单层内部流水线

```text
输入 token_id
  └── Embedding 查表  →  向量 x (维度 d_model)
        └── [循环 N 层 Transformer Block]
              ├── 1. RMSNorm（归一化，稳住数值防溢出）
              ├── 2. 线性投影生成 Q, K, V（GQA 中 K/V 头数远少于 Q，专省 KV Cache）
              ├── 3. RoPE（旋转位置编码，让模型知道 token 之间的相对距离）
              ├── 4. Causal Self-Attention（带因果掩码 + KV Cache 复用）
              ├── 5. 残差连接 (x = x + attn_out)
              ├── 6. RMSNorm
              ├── 7. SwiGLU FFN（前馈网络，存知识的大头）
              └── 8. 残差连接 (x = x + ffn_out)
        └── Final RMSNorm + LM Head 线性投影 → 词表 logits → 采样出下一个 token
```

---

## 为什么要跑 `mini_gpt_kv_cache.py`？

执行命令：

```bash
python3 02-llm-from-scratch/mini_gpt_kv_cache.py
```

脚本会用完全相同的权重和输入，跑两遍自回归生成：
1. **无 KV Cache（朴素方式）**：每多生成 1 个 token，都把整段历史从头再算一遍，计算量随长度呈 $O(T^2)$ 暴涨。
2. **有 KV Cache（生产级方式）**：
   - **Prefill 阶段**：一次性并行算出整个 Prompt 的 Q/K/V，把 K/V 缓存进显存 → **算力受限（Compute-bound），决定 TTFT（首字时延）**。
   - **Decode 阶段**：每步只送入最新生成的 **1 个 token**，只算它自己的 Q/K/V，再和缓存的历史 K/V 做注意力 → **计算量大幅骤降，瓶颈转移到每步都要把全部权重 + KV Cache 从显存搬到计算单元（Memory-Bandwidth-bound），决定单路吐字速度 Token/s**。
3. 脚本最后会自动断言：**两种方式算出来的每一步 logits 完全一致（误差 < `1e-9`）**，并打印精确的乘加运算次数（MACs）节省比例。

> **直连昇腾硬件直觉**：理解了 Prefill（吃算力）和 Decode（吃显存带宽）的分裂，你就秒懂了 Stage 6 里华为为什么把 950 系列拆成 **950PR（专打 Prefill）** 和 **950DT（4TB/s 高带宽专打 Decode）** 来做 **PD 分离**。
