# C++ 开发者速通 AI Python（看懂大模型代码 + 敢动手改）

你有 C++ 基础，其实比零基础更有优势：**你懂内存布局、字节大小、指针/引用和性能瓶颈**。AI 工程不需要你手写算法竞赛题，只需要你能快速读懂 PyTorch / Transformers / vLLM 脚本，并稳准狠地改配置、写压测和排错工具。

---

## 1. 高频语法 C++ ↔ Python 对照表

| 你在 AI 代码里常看到的 Python 写法 | C++ 等价直觉 | 读代码时的抓手 |
| :--- | :--- | :--- |
| `x: int = 10` / `def f(a: str) -> float:` | 显式类型声明 | **类型标注（Type Hints）**：运行时不强校验，但极大提升代码可读性，写工具时建议加上 |
| `@dataclass class ModelSpec:` | `struct ModelSpec { ... };` | 用来装结构化配置（层数、头数、显存），比裸 `dict` 好读十倍 |
| `with torch.no_grad():` | RAII 作用域守卫 (`std::lock_guard`) | 进块关闭梯度计算（省一半显存），出块自动恢复；`with open(...) as f:` 同理自动关文件 |
| `[x * 2 for x in nums if x > 0]` | `for` 循环 + `if` + `push_back` | **列表推导式**：从右往左或先看 `for`，再看 `if`，最后看左边结果 |
| `arr[start:end:step]` / `x[:, -1, :]` | 子数组视图 / 多维切片 | `:` 表示整维全选，`-1` 表示最后一个元素。`logits[:, -1, :]` = 取 batch 中每个样本**最后一个 token** 的词表打分 |
| `**kwargs` / `model(**inputs)` | 把 `map<string, any>` 拆成命名参数传进去 | HuggingFace 极常用：`inputs` 是 `{"input_ids": ..., "attention_mask": ...}`，加 `**` 展开传参 |
| `f"VRAM: {gb:.2f} GB"` | `std::format("VRAM: {:.2f} GB", gb)` | 字符串格式化，`:.2f` 保留两位小数 |
| `if __name__ == "__main__":` | `int main()` | 只有直接运行该 `.py` 文件时才执行，被别的脚本 `import` 时不执行 |

---

## 2. 读懂大模型 PyTorch / `torch_npu` 代码的 4 个锚点

看到一个陌生的推理或训练脚本时，**不要逐行死抠语法，直接找这 4 样东西**：

1. **找设备搬运（Device）**：
   - CUDA 是 `.to("cuda")` / `torch.cuda.synchronize()`
   - 华为昇腾是先 `import torch_npu`，然后 `.to("npu:0")` / `torch.npu.synchronize()`（部分框架用 `torch_npu.contrib.transfer_to_npu` 自动劫持 `.cuda()` 调用）。
   - **为什么测速一定要 `synchronize()`？** 和 CUDA 一样，NPU 算子发射是**异步的**！不加 `synchronize()` 测出来的只是 CPU 下发指令的时间，不是芯片真正算完的时间。
2. **找精度（Dtype）**：
   - `torch.bfloat16`（首选，动态范围大不易溢出）vs `torch.float16`（容易 `NaN`）。
3. **找张量形状（Shape）**：
   - 看不懂某段 Transformer 代码时，直接加一句 `print(x.shape, x.dtype, x.device)`。
   - LLM 里最经典的 3D/4D 形状：
     - `input_ids`: `[batch_size, seq_len]`（整数 token ID）
     - `hidden_states`: `[batch_size, seq_len, hidden_size]`
     - `K / V cache`: `[batch_size, num_kv_heads, seq_len, head_dim]`
4. **找入口参数（`argparse` / YAML）**：
   - 大多数 AI 脚本真正的行为控制都在底部的 `argparse` 或外部 `.yaml` 配置里（模型路径、并发数、TP 数量、学习率、LoRA rank）。

---

## 3. “古法写不出来”完全正常，正确的工程练法

在 AI 辅助编程时代，你不需要背诵标准库 API，但需要具备 **3 项不可替代的能力**：
1. **能设计数据结构与接口**（靠你的 C++ 功底：输入是什么、输出是什么、边界条件是什么）。
2. **能读懂并审计 AI 生成的每一行关键逻辑**（比如张量维度对不对、有没有忘记 `torch.no_grad()`、有没有内存泄漏）。
3. **能通过写小单测（`unittest`）和打日志快速定位 Bug**。

> 下一步：直接打开同目录下的 [vram_kv_calculator.py](./vram_kv_calculator.py)（不到 250 行、带完整类型标注和中文注释），用 C++ 的眼光从上往下通读一遍，然后跑起来并试着加一个新模型。
