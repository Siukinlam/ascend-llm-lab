# Stage 7：华为昇腾大模型微调与训练（LoRA → LLaMA-Factory → MindSpeed）

完成推理部署（Stage 1~6）后，本阶段打通 **“训练/微调 → 合并权重 → 导入 vLLM-Ascend 部署”** 的全栈闭环。

---

## 先算清训练显存（比推理大得多！）

为什么 7B 模型 BF16 推理只要 ~15GB，但全参训练动辄爆 64GB？因为训练时每 1 个参数大约需要 **16~18 字节** 显存：
- 模型权重（BF16）：2B
- 梯度（BF16/FP32）：2B~4B
- AdamW 优化器状态（FP32 权重副本 + 一阶动量 + 二阶动量）：12B
- 再加上前向激活值（Activation，随序列长度与 batch size 线性增长）

**因此在单卡昇腾 910B（64GB）上，标准起手式是 `LoRA + BF16 + Gradient Checkpointing`**：只训练不到 1% 的低秩旁路矩阵参数，把 7B/14B 的训练显存压到 20~35GB 以内。

---

## 三层递进训练路线

### Layer A：读懂最小 `torch_npu` + PEFT LoRA 训练脚本
查看 [lora_sft_ascend.py](./lora_sft_ascend.py)：
- 先在本地用 `--dry-run` 模式检查数据格式、超参数和代码结构（无需 NPU，0 成本）：
  ```bash
  python3 07-ascend-training/lora_sft_ascend.py --dry-run
  ```
- 上单卡 910B 后直接运行最小 SFT 微调并保存 LoRA Adapter：
  ```bash
  python3 07-ascend-training/lora_sft_ascend.py \
    --model-path /data/models/Qwen2.5-7B-Instruct \
    --output-dir outputs/qwen7b-lora-npu \
    --max-steps 30
  ```

### Layer B：工程化微调框架（LLaMA-Factory on Ascend NPU）
实际业务交付不会从零手写 Trainer，主流使用 **LLaMA-Factory（昇腾 NPU 原生支持）**。本目录提供了开箱即用的单卡 910B 配置文件 [llamafactory_ascend_lora.yaml](./llamafactory_ascend_lora.yaml)：

```bash
# 安装带昇腾支持的 LLaMA-Factory 后：
ASCEND_RT_VISIBLE_DEVICES=0 llamafactory-cli train 07-ascend-training/llamafactory_ascend_lora.yaml
```

微调完成后，用 `llamafactory-cli export` 将 LoRA 合并回基座权重，再直接交给 Stage 4 的 `launch_vllm_ascend.sh` 启动服务，完成端到端闭环。

### Layer C：多机多卡分布式预训练 / 全参微调（MindSpeed / MindSpeed-LLM）
当你迈向 32B/72B 全参微调或集群训练（对应昇腾万卡/超节点场景），重点学习华为基于 Megatron-LM 适配的 **MindSpeed-LLM**，掌握 4 个核心概念：
1. **DP / ZeRO（数据并行与状态切分）**：把优化器状态分散到多张卡，消除冗余显存。
2. **TP（张量并行）**：单层大矩阵按行/列切分，要求卡间高带宽（HCCS / 灵衢 UB），通常限于机内。
3. **PP（流水线并行）**：按 Transformer 层切分到不同机器，注意通过 1F1B 调度压低 Bubble（流水线气泡）。
4. **MFU（Model FLOPs Utilization）与通信重叠**：借助昇腾 `torch_npu.profiler` 抓 Trace，看计算与 HCCL 通信是否存在长时间等待气泡。
