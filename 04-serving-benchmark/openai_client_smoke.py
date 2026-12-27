#!/usr/bin/env python3
"""
零依赖 OpenAI 兼容接口流式冒烟测试工具（适用于 vLLM-Ascend / MindIE / 任何 OpenAI 协议服务）。

测量指标：
- TTFT (Time To First Token): 发出请求到收到第一个非空内容分片的时间
- Total Latency: 完整响应耗时
- Streaming Speed: 字符/秒与 chunk 速率（如服务端返回 usage 则精确输出 tok/s）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenAI 兼容接口流式冒烟测试（零依赖）")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="服务端 API 基地址")
    parser.add_argument("--api-key", default="EMPTY", help="API Key（本地部署通常为 EMPTY）")
    parser.add_argument("--model", required=True, help="served-model-name")
    parser.add_argument("--prompt", default="请简述为什么大模型 Decode 阶段受显存带宽限制。")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    url = args.base_url.rstrip("/") + "/chat/completions"

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {args.api_key}",
        },
        method="POST",
    )

    t_start = time.perf_counter()
    ttft: Optional[float] = None
    chunks = 0
    total_chars = 0
    completion_tokens: Optional[int] = None

    print(f"[INFO] POST {url} (model={args.model})")
    print("-" * 68)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[len("data:") :].strip()
                if body == "[DONE]":
                    break
                event = json.loads(body)

                usage = event.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                    completion_tokens = int(usage["completion_tokens"])

                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t_start
                    chunks += 1
                    total_chars += len(piece)
                    sys.stdout.write(piece)
                    sys.stdout.flush()
    except urllib.error.URLError as exc:
        print(f"\n[ERROR] 请求失败: {exc}", file=sys.stderr)
        sys.exit(1)

    total_time = time.perf_counter() - t_start
    print("\n" + "-" * 68)
    ttft_ms = (ttft * 1000.0) if ttft is not None else -1.0
    decode_time = max(total_time - (ttft or 0.0), 1e-6)
    print(f"[METRICS] TTFT={ttft_ms:.1f} ms | Total={total_time:.2f} s | Chunks={chunks} | Chars={total_chars}")
    if completion_tokens is not None:
        print(
            f"[METRICS] Completion Tokens={completion_tokens} | "
            f"Decode Speed={completion_tokens / decode_time:.2f} tok/s"
        )


if __name__ == "__main__":
    main()
