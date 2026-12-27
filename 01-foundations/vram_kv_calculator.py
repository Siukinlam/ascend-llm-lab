#!/usr/bin/env python3
"""
大模型推理显存（权重 + KV Cache + 激活开销）与昇腾 NPU 并发上限估算工具。

设计目标：
1. 纯 Python 3 标准库实现（零外部依赖），在任何电脑上直接运行。
2. 代码按 C++ 工程师熟悉的 struct(@dataclass) + 类型标注风格编写，方便阅读和二次修改。

核心公式：
- 模型权重显存 ≈ 参数量(B) * 单参数字节数 / TP
- 单条请求的 KV Cache 显存 = 2(K和V) * 层数 * num_kv_heads * head_dim * 序列总长度 * KV精度字节数
  (开启 TP 张量并行后，每张卡分摊 1/TP 的 KV heads)
- Decode 理论单路吐字上限 ≈ (总显存带宽 / 单次前向搬运的总权重字节数)  [Memory-Bandwidth Bound]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict


# 类似 C++ 的 const struct，frozen=True 表示只读不可变
@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_billion: float      # 参数量（单位：十亿 / B）
    num_layers: int            # Transformer 层数
    num_q_heads: int           # Query 注意力头数
    num_kv_heads: int          # KV 注意力头数（GQA 架构下远小于 num_q_heads，大幅省 KV Cache）
    head_dim: int              # 每个头的维度


@dataclass(frozen=True)
class CardSpec:
    name: str
    hbm_gb: float              # 单卡 HBM 显存容量 (GB)
    bandwidth_tb_s: float      # 单卡理论显存带宽 (TB/s)，决定 Decode 阶段吐字速度上限


@dataclass(frozen=True)
class MemoryReport:
    weights_gb_per_card: float
    kv_cache_gb_per_req_per_card: float
    kv_cache_total_gb_per_card: float
    runtime_overhead_gb: float
    total_gb_per_card: float
    card_usable_hbm_gb: float
    fits: bool
    max_safe_concurrency: int
    theoretical_decode_tok_s: float


# 常见开源模型架构预设（可在练习中自行新增）
MODEL_PRESETS: Dict[str, ModelSpec] = {
    "qwen2.5-7b": ModelSpec(
        name="Qwen2.5-7B-Instruct",
        params_billion=7.6,
        num_layers=28,
        num_q_heads=28,
        num_kv_heads=4,
        head_dim=128,
    ),
    "deepseek-r1-7b": ModelSpec(
        name="DeepSeek-R1-Distill-Qwen-7B",
        params_billion=7.6,
        num_layers=28,
        num_q_heads=28,
        num_kv_heads=4,
        head_dim=128,
    ),
    "qwen2.5-14b": ModelSpec(
        name="Qwen2.5-14B-Instruct",
        params_billion=14.7,
        num_layers=48,
        num_q_heads=40,
        num_kv_heads=8,
        head_dim=128,
    ),
    "qwen2.5-32b": ModelSpec(
        name="Qwen2.5-32B-Instruct",
        params_billion=32.5,
        num_layers=64,
        num_q_heads=40,
        num_kv_heads=8,
        head_dim=128,
    ),
    "deepseek-r1-32b": ModelSpec(
        name="DeepSeek-R1-Distill-Qwen-32B",
        params_billion=32.5,
        num_layers=64,
        num_q_heads=40,
        num_kv_heads=8,
        head_dim=128,
    ),
    "qwen2.5-72b": ModelSpec(
        name="Qwen2.5-72B-Instruct",
        params_billion=72.7,
        num_layers=80,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=128,
    ),
}

# 昇腾常见硬件规格参考
CARD_PRESETS: Dict[str, CardSpec] = {
    "910b": CardSpec(name="Ascend 910B (64GB)", hbm_gb=64.0, bandwidth_tb_s=1.6),
    "950dt": CardSpec(name="Ascend 950DT (144GB HiZQ 2.0)", hbm_gb=144.0, bandwidth_tb_s=4.0),
}

# 各量化精度对应的每参数字节数
DTYPE_BYTES: Dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "w8a8": 1.0,
    "int4": 0.5,
    "fp4": 0.5,
    "w4a16": 0.5,
}

GIB = 1024 ** 3


def estimate_memory(
    model: ModelSpec,
    card: CardSpec,
    weight_dtype: str,
    kv_dtype: str,
    seq_len: int,
    concurrency: int,
    tp: int = 1,
    memory_utilization: float = 0.90,
    runtime_overhead_gb: float = 2.5,
) -> MemoryReport:
    """估算单卡显存占用、是否装得下、安全并发上限与理论 Decode 速度上限。"""
    if tp < 1:
        raise ValueError("tp (张量并行卡数) 必须 >= 1")
    if seq_len < 1 or concurrency < 1:
        raise ValueError("seq_len 和 concurrency 必须 >= 1")
    if not (0.1 <= memory_utilization <= 1.0):
        raise ValueError("memory_utilization 必须在 [0.1, 1.0] 之间")

    w_bytes = DTYPE_BYTES[weight_dtype]
    kv_bytes = DTYPE_BYTES[kv_dtype]

    # 1. 模型权重显存（按 TP 均匀切分到每张卡）
    total_weights_bytes = model.params_billion * 1e9 * w_bytes
    weights_gb_per_card = (total_weights_bytes / tp) / GIB

    # 2. KV Cache 显存
    # 注意：如果 TP > num_kv_heads，某些实现会复制 KV heads，这里按最小每卡 1 个 KV head 估算
    kv_heads_per_card = max(1.0, model.num_kv_heads / tp)
    kv_bytes_per_token_per_card = (
        2.0 * model.num_layers * kv_heads_per_card * model.head_dim * kv_bytes
    )
    kv_cache_gb_per_req_per_card = (kv_bytes_per_token_per_card * seq_len) / GIB
    kv_cache_total_gb_per_card = kv_cache_gb_per_req_per_card * concurrency

    # 3. 汇总单卡需求
    total_gb_per_card = weights_gb_per_card + kv_cache_total_gb_per_card + runtime_overhead_gb
    card_usable_hbm_gb = card.hbm_gb * memory_utilization
    fits = total_gb_per_card <= card_usable_hbm_gb

    # 4. 反推单卡（在给定 seq_len 下）最多能安全承载多少并发
    free_for_kv = card_usable_hbm_gb - weights_gb_per_card - runtime_overhead_gb
    if free_for_kv <= 0 or kv_cache_gb_per_req_per_card <= 0:
        max_safe_concurrency = 0
    else:
        max_safe_concurrency = int(free_for_kv // kv_cache_gb_per_req_per_card)

    # 5. Decode 阶段（Batch=1）的理想访存带宽天花板（忽略通信与 KV 搬运，仅作数量级直觉）
    #    实际生产中由于算子效率与 HCCL 通信开销，通常能达到理论值的 50%~75%
    effective_bw_bytes_s = card.bandwidth_tb_s * 1e12 * tp
    theoretical_decode_tok_s = effective_bw_bytes_s / total_weights_bytes

    return MemoryReport(
        weights_gb_per_card=weights_gb_per_card,
        kv_cache_gb_per_req_per_card=kv_cache_gb_per_req_per_card,
        kv_cache_total_gb_per_card=kv_cache_total_gb_per_card,
        runtime_overhead_gb=runtime_overhead_gb,
        total_gb_per_card=total_gb_per_card,
        card_usable_hbm_gb=card_usable_hbm_gb,
        fits=fits,
        max_safe_concurrency=max_safe_concurrency,
        theoretical_decode_tok_s=theoretical_decode_tok_s,
    )


def format_report(
    model: ModelSpec,
    card: CardSpec,
    weight_dtype: str,
    kv_dtype: str,
    seq_len: int,
    concurrency: int,
    tp: int,
    report: MemoryReport,
) -> str:
    status = "PASS (可部署)" if report.fits else "OOM RISK (显存不足，请量化 / 增卡 TP / 降并发或上下文)"
    lines = [
        "=" * 68,
        f"模型: {model.name} ({model.params_billion:.1f}B, L={model.num_layers}, KV_Heads={model.num_kv_heads})",
        f"硬件: {card.name} x TP={tp} | 权重精度: {weight_dtype.upper()} | KV精度: {kv_dtype.upper()}",
        f"场景: 上下文长度={seq_len} tokens | 目标并发={concurrency}",
        "-" * 68,
        f"  [1] 模型权重 / 卡      : {report.weights_gb_per_card:6.2f} GiB",
        f"  [2] 单请求 KV Cache/卡 : {report.kv_cache_gb_per_req_per_card:6.3f} GiB",
        f"  [3] 总 KV Cache / 卡   : {report.kv_cache_total_gb_per_card:6.2f} GiB  (x{concurrency} 并发)",
        f"  [4] CANN/激活预留 / 卡 : {report.runtime_overhead_gb:6.2f} GiB",
        "-" * 68,
        f"  合计预计占用 / 卡      : {report.total_gb_per_card:6.2f} GiB  (可用预算: {report.card_usable_hbm_gb:.2f} GiB)",
        f"  部署判定               : {status}",
        f"  当前长度安全并发上限   : ~{report.max_safe_concurrency} 并发",
        f"  单路 Decode 带宽天花板 : ~{report.theoretical_decode_tok_s:.1f} tok/s (实战约 50%~75%)",
        "=" * 68,
    ]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="大模型推理显存（权重 + KV Cache）与华为昇腾并发上限估算器"
    )
    parser.add_argument("--model", choices=sorted(MODEL_PRESETS.keys()), default="qwen2.5-7b")
    parser.add_argument("--card", choices=sorted(CARD_PRESETS.keys()), default="910b")
    parser.add_argument("--dtype", choices=sorted(DTYPE_BYTES.keys()), default="bf16", help="权重精度")
    parser.add_argument("--kv-dtype", choices=sorted(DTYPE_BYTES.keys()), default="bf16", help="KV Cache 精度")
    parser.add_argument("--seq-len", type=int, default=4096, help="单条请求平均总长度 (Prompt + Output)")
    parser.add_argument("--concurrency", type=int, default=16, help="目标并发请求数")
    parser.add_argument("--tp", type=int, default=1, help="张量并行卡数 (Tensor Parallel)")
    parser.add_argument("--util", type=float, default=0.90, help="单卡显存利用率上限 (0.1~1.0)")
    parser.add_argument("--overhead-gb", type=float, default=2.5, help="CANN workspace 与激活预留 (GiB)")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    model = MODEL_PRESETS[args.model]
    card = CARD_PRESETS[args.card]
    report = estimate_memory(
        model=model,
        card=card,
        weight_dtype=args.dtype,
        kv_dtype=args.kv_dtype,
        seq_len=args.seq_len,
        concurrency=args.concurrency,
        tp=args.tp,
        memory_utilization=args.util,
        runtime_overhead_gb=args.overhead_gb,
    )
    print(
        format_report(
            model=model,
            card=card,
            weight_dtype=args.dtype,
            kv_dtype=args.kv_dtype,
            seq_len=args.seq_len,
            concurrency=args.concurrency,
            tp=args.tp,
            report=report,
        )
    )


if __name__ == "__main__":
    main()
