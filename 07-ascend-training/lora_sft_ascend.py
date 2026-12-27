#!/usr/bin/env python3
"""
单卡华为昇腾 NPU 最小 LoRA SFT 微调模板（transformers + peft + torch_npu）。

设计特点：
1. 支持 `--dry-run` 在无 NPU/无第三方库的本地机器上直接检查训练超参、示例样本与流程。
2. 上机后自动检测 `npu:0` -> `cuda:0` -> `cpu`，展示 BF16 + Gradient Checkpointing + LoRA 核心配置。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class TrainConfig:
    model_path: str
    output_dir: str
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    max_steps: int = 20
    max_seq_len: int = 512
    grad_accum_steps: int = 4


# 最小内置指令微调样例（实际项目替换为 JSONL 数据集）
TINY_SFT_SAMPLES: List[Dict[str, str]] = [
    {
        "instruction": "华为昇腾卡查看显存和算力占用的常用命令是什么？",
        "output": "在华为昇腾 NPU 环境下，使用 `npu-smi info` 查看芯片型号、HBM 显存占用、功耗、温度及卡上进程。",
    },
    {
        "instruction": "为什么在昇腾服务器上拉取 Docker 镜像前要先执行 uname -m？",
        "output": "因为许多鲲鹏+昇腾服务器采用 aarch64 (ARM64) CPU 架构而非 x86_64，镜像和离线 wheel 包必须与 CPU 架构严格匹配。",
    },
    {
        "instruction": "为什么大模型 Decode 阶段更依赖显存带宽而不是峰值算力？",
        "output": "开启 KV Cache 后，Decode 每步只生成一个新 token，计算密度极低，但仍需将完整模型权重和历史 KV Cache 从 HBM 搬运到计算单元，因此受显存带宽限制。",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="华为昇腾 NPU 最小 LoRA SFT 微调脚本")
    parser.add_argument("--model-path", default="/data/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--output-dir", default="outputs/lora-npu-demo")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--dry-run", action="store_true", help="仅打印配置与样例数据，不加载模型权重")
    return parser.parse_args()


def run_training(cfg: TrainConfig) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass

    if hasattr(torch, "npu") and torch.npu.is_available():
        device = torch.device("npu:0")
        dtype = torch.bfloat16
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
        dtype = torch.bfloat16
    else:
        device = torch.device("cpu")
        dtype = torch.float32

    print(f"[INFO] Device={device} | Dtype={dtype}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    # 训练时必须关闭 KV Cache，并开启梯度检查点大幅省显存
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg).to(device)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    model.train()

    for step in range(1, cfg.max_steps + 1):
        sample = TINY_SFT_SAMPLES[(step - 1) % len(TINY_SFT_SAMPLES)]
        text = f"### 指令:\n{sample['instruction']}\n\n### 回答:\n{sample['output']}{tokenizer.eos_token}"
        batch = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=cfg.max_seq_len,
        ).to(device)

        outputs = model(**batch, labels=batch["input_ids"])
        loss = outputs.loss / cfg.grad_accum_steps
        loss.backward()

        if step % cfg.grad_accum_steps == 0 or step == cfg.max_steps:
            optimizer.step()
            optimizer.zero_grad()

        if step == 1 or step % 5 == 0 or step == cfg.max_steps:
            print(f"[STEP {step:03d}/{cfg.max_steps}] loss={outputs.loss.item():.4f}")

    model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"[DONE] LoRA Adapter 已保存至: {cfg.output_dir}")


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        model_path=args.model_path,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        learning_rate=args.lr,
        max_steps=args.max_steps,
        max_seq_len=args.max_seq_len,
    )

    if args.dry_run:
        print("=" * 68)
        print("[DRY-RUN] Ascend LoRA SFT 配置预览（未加载模型权重）")
        for k, v in asdict(cfg).items():
            print(f"  {k:18s}: {v}")
        print(f"  builtin_samples   : {len(TINY_SFT_SAMPLES)} 条")
        print("=" * 68)
        return

    run_training(cfg)


if __name__ == "__main__":
    main()
