#!/usr/bin/env python3
"""
单卡华为昇腾 NPU 原生 Transformers + torch_npu 推理 Hello World 脚本。

特点：
1. 自动探测设备优先级：npu:0 -> cuda:0 -> cpu（方便先在本地做语法和流程验证）。
2. 正确使用 device synchronize 统计加载耗时与生成吞吐（Token/s）。
3. 显式展示 dtype=bfloat16 与 torch.no_grad() 的最佳实践。
"""

from __future__ import annotations

import argparse
import time


def resolve_device_and_sync():
    import torch

    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass

    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu:0"), torch.npu.synchronize, "npu"
    if torch.cuda.is_available():
        return torch.device("cuda:0"), torch.cuda.synchronize, "cuda"
    return torch.device("cpu"), (lambda: None), "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="昇腾 NPU Transformers 单卡对话推理脚本")
    parser.add_argument("--model-path", required=True, help="本地模型路径或 HuggingFace 模型 ID")
    parser.add_argument("--prompt", default="请用三句话解释什么是大模型推理中的 KV Cache。")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, sync_fn, backend = resolve_device_and_sync()
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map[args.dtype] if backend != "cpu" else torch.float32

    print(f"[INFO] 后端设备: {device} | 精度: {torch_dtype} | 模型: {args.model_path}")

    t_load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    sync_fn()
    print(f"[INFO] 模型加载耗时: {time.perf_counter() - t_load_start:.2f} s")

    messages = [
        {"role": "system", "content": "你是一名精通 AI 系统与国产算力部署的资深工程师。"},
        {"role": "user", "content": args.prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = args.prompt

    inputs = tokenizer([text], return_tensors="pt").to(device)
    prompt_tokens = int(inputs["input_ids"].shape[-1])

    # 预热一次小步生成，避免把首次图编译 / 算子初始化时间算进正式测速
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=4, do_sample=False)
    sync_fn()

    t_gen_start = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
    sync_fn()
    elapsed = time.perf_counter() - t_gen_start

    generated_ids = output_ids[0][prompt_tokens:]
    gen_tokens = int(generated_ids.shape[0])
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)

    print("\n" + "=" * 68)
    print("模型回复：")
    print(response)
    print("=" * 68)
    print(
        f"[METRICS] Prompt={prompt_tokens} tokens | Output={gen_tokens} tokens | "
        f"耗时={elapsed:.2f} s | 平均速度={gen_tokens / max(elapsed, 1e-6):.2f} tok/s"
    )


if __name__ == "__main__":
    main()
