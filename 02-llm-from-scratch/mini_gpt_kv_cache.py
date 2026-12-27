#!/usr/bin/env python3
"""
纯 Python 最小 LLM Decoder 前向推理演示：直观对比「无 KV Cache」vs「有 KV Cache」。

包含现代开源大模型（Qwen / LLaMA / DeepSeek）的核心组件：
- RMSNorm
- Grouped-Query Attention (GQA) + Causal Mask
- SwiGLU Feed-Forward Network
- Prefill + Decode KV Cache 缓存机制

零第三方依赖，直接运行即可验证两种方式的数值完全等价，并统计乘加运算次数（MACs）。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

Vector = List[float]
Matrix = List[List[float]]


@dataclass
class OpCounter:
    """统计矩阵向量乘法的乘加次数（MACs），量化 KV Cache 省掉的计算量。"""

    macs: int = 0


def matvec(weight: Matrix, x: Vector, counter: OpCounter) -> Vector:
    """矩阵乘向量：y = W @ x。W 形状 [out_dim, in_dim]，x 形状 [in_dim]。"""
    out: Vector = []
    in_dim = len(x)
    for row in weight:
        acc = 0.0
        for i in range(in_dim):
            acc += row[i] * x[i]
        out.append(acc)
    counter.macs += len(weight) * in_dim
    return out


def rms_norm(x: Vector, gamma: Vector, eps: float = 1e-6) -> Vector:
    """RMSNorm：现代 LLM 替代 LayerNorm 的标准归一化层。"""
    mean_sq = sum(v * v for v in x) / len(x)
    inv_rms = 1.0 / math.sqrt(mean_sq + eps)
    return [v * inv_rms * g for v, g in zip(x, gamma)]


def silu(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def softmax(xs: Vector) -> Vector:
    max_x = max(xs)
    exps = [math.exp(v - max_x) for v in xs]
    total = sum(exps)
    return [e / total for e in exps]


def rand_matrix(rows: int, cols: int, rng: random.Random) -> Matrix:
    scale = 1.0 / math.sqrt(cols)
    return [[rng.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]


class MiniDecoderLayer:
    """单层 Decoder Block（支持 GQA + KV Cache + SwiGLU）。"""

    def __init__(
        self,
        d_model: int,
        num_q_heads: int,
        num_kv_heads: int,
        d_ff: int,
        rng: random.Random,
    ) -> None:
        assert d_model % num_q_heads == 0
        assert num_q_heads % num_kv_heads == 0
        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_q_heads
        self.kv_dim = num_kv_heads * self.head_dim

        self.norm1 = [1.0] * d_model
        self.wq = rand_matrix(d_model, d_model, rng)
        self.wk = rand_matrix(self.kv_dim, d_model, rng)
        self.wv = rand_matrix(self.kv_dim, d_model, rng)
        self.wo = rand_matrix(d_model, d_model, rng)

        self.norm2 = [1.0] * d_model
        self.w_gate = rand_matrix(d_ff, d_model, rng)
        self.w_up = rand_matrix(d_ff, d_model, rng)
        self.w_down = rand_matrix(d_model, d_ff, rng)

    def _attention_single_token(
        self,
        q_vec: Vector,
        k_hist: List[Vector],
        v_hist: List[Vector],
        counter: OpCounter,
    ) -> Vector:
        """计算单个 Query token 对所有历史 K/V（长度 t）的 Grouped-Query Attention。"""
        group_size = self.num_q_heads // self.num_kv_heads
        scale = 1.0 / math.sqrt(self.head_dim)
        concat_out: Vector = []

        for qh in range(self.num_q_heads):
            kvh = qh // group_size
            q_slice = q_vec[qh * self.head_dim : (qh + 1) * self.head_dim]

            scores: Vector = []
            for k_vec in k_hist:
                k_slice = k_vec[kvh * self.head_dim : (kvh + 1) * self.head_dim]
                dot = sum(a * b for a, b in zip(q_slice, k_slice))
                counter.macs += self.head_dim
                scores.append(dot * scale)

            probs = softmax(scores)

            head_out = [0.0] * self.head_dim
            for p, v_vec in zip(probs, v_hist):
                v_slice = v_vec[kvh * self.head_dim : (kvh + 1) * self.head_dim]
                for d in range(self.head_dim):
                    head_out[d] += p * v_slice[d]
                counter.macs += self.head_dim

            concat_out.extend(head_out)

        return concat_out

    def forward_sequence(
        self,
        xs: List[Vector],
        counter: OpCounter,
        kv_cache: Optional[Tuple[List[Vector], List[Vector]]] = None,
    ) -> Tuple[List[Vector], Tuple[List[Vector], List[Vector]]]:
        """
        前向传播。
        - 如果 kv_cache 为 None：从头计算整段序列（Prefill 或无 Cache 模式）。
        - 如果 kv_cache 存在：仅输入新产生的 token(s)，把它们的 K/V 追加进缓存（Decode 模式）。
        """
        k_cache, v_cache = ([], []) if kv_cache is None else (list(kv_cache[0]), list(kv_cache[1]))
        outputs: List[Vector] = []

        for x in xs:
            h = rms_norm(x, self.norm1)
            q = matvec(self.wq, h, counter)
            k = matvec(self.wk, h, counter)
            v = matvec(self.wv, h, counter)

            # 因果掩码天然成立：每处理一个新位置，只把当前 K/V 追加到历史末尾
            k_cache.append(k)
            v_cache.append(v)

            attn_concat = self._attention_single_token(q, k_cache, v_cache, counter)
            attn_out = matvec(self.wo, attn_concat, counter)
            x1 = [a + b for a, b in zip(x, attn_out)]

            # SwiGLU FFN: down(silu(gate(h2)) * up(h2))
            h2 = rms_norm(x1, self.norm2)
            gate = matvec(self.w_gate, h2, counter)
            up = matvec(self.w_up, h2, counter)
            swiglu = [silu(g) * u for g, u in zip(gate, up)]
            ffn_out = matvec(self.w_down, swiglu, counter)
            x2 = [a + b for a, b in zip(x1, ffn_out)]
            outputs.append(x2)

        return outputs, (k_cache, v_cache)


class MiniLLM:
    def __init__(
        self,
        vocab_size: int = 32,
        d_model: int = 16,
        num_layers: int = 2,
        num_q_heads: int = 4,
        num_kv_heads: int = 2,
        d_ff: int = 32,
        seed: int = 42,
    ) -> None:
        rng = random.Random(seed)
        self.vocab_size = vocab_size
        self.embeddings = rand_matrix(vocab_size, d_model, rng)
        self.layers = [
            MiniDecoderLayer(d_model, num_q_heads, num_kv_heads, d_ff, rng)
            for _ in range(num_layers)
        ]
        self.final_norm = [1.0] * d_model
        self.lm_head = rand_matrix(vocab_size, d_model, rng)

    def logits_no_cache(self, token_ids: List[int], counter: OpCounter) -> Vector:
        """无 KV Cache：每次把全部 token_ids 重算一遍，最后只取最后一个 token 的 logits。"""
        xs = [self.embeddings[t] for t in token_ids]
        for layer in self.layers:
            xs, _ = layer.forward_sequence(xs, counter, kv_cache=None)
        last_hidden = rms_norm(xs[-1], self.final_norm)
        return matvec(self.lm_head, last_hidden, counter)

    def forward_with_cache(
        self,
        new_token_ids: List[int],
        caches: List[Optional[Tuple[List[Vector], List[Vector]]]],
        counter: OpCounter,
    ) -> Tuple[Vector, List[Tuple[List[Vector], List[Vector]]]]:
        """有 KV Cache：Prefill 传入完整 prompt，Decode 每步只传入 [last_token]。"""
        xs = [self.embeddings[t] for t in new_token_ids]
        next_caches: List[Tuple[List[Vector], List[Vector]]] = []
        for layer, cache in zip(self.layers, caches):
            xs, updated = layer.forward_sequence(xs, counter, kv_cache=cache)
            next_caches.append(updated)
        last_hidden = rms_norm(xs[-1], self.final_norm)
        return matvec(self.lm_head, last_hidden, counter), next_caches


def argmax(xs: Vector) -> int:
    return max(range(len(xs)), key=lambda i: xs[i])


def run_demo(prompt_len: int = 8, gen_steps: int = 12) -> None:
    model = MiniLLM()
    prompt = [(i * 3 + 1) % model.vocab_size for i in range(prompt_len)]

    # 1. 无 KV Cache 生成
    c_no_cache = OpCounter()
    seq_no_cache = list(prompt)
    logits_history_no_cache: List[Vector] = []
    for _ in range(gen_steps):
        logits = model.logits_no_cache(seq_no_cache, c_no_cache)
        logits_history_no_cache.append(logits)
        seq_no_cache.append(argmax(logits))

    # 2. 有 KV Cache 生成（Prefill + Decode）
    c_with_cache = OpCounter()
    caches: List[Optional[Tuple[List[Vector], List[Vector]]]] = [None] * len(model.layers)

    # Prefill：一次吃进整个 prompt
    logits, caches = model.forward_with_cache(prompt, caches, c_with_cache)
    prefill_macs = c_with_cache.macs
    seq_with_cache = list(prompt) + [argmax(logits)]
    logits_history_with_cache: List[Vector] = [logits]

    # Decode：每步只送入最新 1 个 token
    for _ in range(gen_steps - 1):
        logits, caches = model.forward_with_cache([seq_with_cache[-1]], caches, c_with_cache)
        logits_history_with_cache.append(logits)
        seq_with_cache.append(argmax(logits))

    decode_macs = c_with_cache.macs - prefill_macs

    # 3. 数值一致性校验（证明 KV Cache 是严格数学等价加速，不是近似！）
    max_diff = max(
        abs(a - b)
        for la, lb in zip(logits_history_no_cache, logits_history_with_cache)
        for a, b in zip(la, lb)
    )
    assert seq_no_cache == seq_with_cache, "生成 token 序列不一致！"
    assert max_diff < 1e-9, f"数值误差过大: {max_diff}"

    speedup = c_no_cache.macs / c_with_cache.macs
    print("=" * 68)
    print(f"Mini-LLM KV Cache 验证完成 (Prompt={prompt_len}, Decode={gen_steps} tokens)")
    print("-" * 68)
    print(f"  生成序列完全一致 : {seq_with_cache}")
    print(f"  最大数值误差     : {max_diff:.2e}  (严格数学等价)")
    print("-" * 68)
    print(f"  无 KV Cache 总 MACs : {c_no_cache.macs:,}")
    print(f"  有 KV Cache 总 MACs : {c_with_cache.macs:,}  (Prefill={prefill_macs:,} + Decode={decode_macs:,})")
    print(f"  计算量缩减倍数      : {speedup:.2f}x  (序列越长，省得越多！)")
    print("=" * 68)


if __name__ == "__main__":
    run_demo()
