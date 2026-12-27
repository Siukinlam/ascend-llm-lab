# Stage 1：前置地基（第 1~2 周，0 元本地完成）

本阶段**不需要租任何昇腾卡**。全部内容面向 **有 C++ 基础、Linux 只会基础命令、没系统学过 Docker、Python 读得慢** 的工程师定制，目标是在花第一分算力钱之前，把所有上机必备的“肌肉记忆”在本地练熟。

---

## 本阶段学习顺序（建议 7~10 天）

1. **Day 1~2：Linux 服务器运维速成** → 阅读并敲完 [linux-server-essentials.md](./linux-server-essentials.md)
   - 核心过关标准：会用 `tmux` 挂后台防断连、会用 `ssh -L` 把远程 8000 端口转发到本地、会看磁盘/内存/进程日志。
2. **Day 3~4：Docker 核心模型与昇腾容器启动** → 阅读 [docker-mental-model.md](./docker-mental-model.md)
   - 核心过关标准：拿到一条 15 行的 `docker run ... /dev/davinci0 ...` 命令时，每一行参数都知道它在干什么，出了挂载/权限报错会自己改。
3. **Day 5~6：C++ 视角的 AI Python 速通** → 阅读 [python-for-cpp-devs.md](./python-for-cpp-devs.md)
   - 核心过关标准：不再被列表推导式、`*args/**kwargs`、`with`、`dataclass`、张量切片卡住，能顺畅看懂并修改 `transformers` / `vLLM` / `torch_npu` 脚本。
4. **Day 7~10：大模型推理显存与性能估算实战** → 运行并改写 [vram_kv_calculator.py](./vram_kv_calculator.py)
   - 核心过关标准：拿到任意开源模型（7B / 14B / 32B / 72B）和并发要求，能自己算清楚「单卡 910B (64GB) 装不装得下」「需要 TP 几卡」「要不要开 W8A8/W4A16 量化」。

---

## 动手练习（现在就能在终端执行）

```bash
# 1. 算一算 Qwen2.5-7B 在单卡昇腾 910B (64GB) 上跑 32 并发、4K 上下文占多少显存
python3 01-foundations/vram_kv_calculator.py \
  --model qwen2.5-7b --dtype bf16 --seq-len 4096 --concurrency 32 --card 910b

# 2. 算一算 Qwen2.5-32B 在 2 卡 910B (TP=2) 上用 INT8 量化能扛多少并发
python3 01-foundations/vram_kv_calculator.py \
  --model qwen2.5-32b --dtype int8 --seq-len 8192 --concurrency 16 --card 910b --tp 2

# 3. 对比 910B (64GB) vs 950DT (144GB, FP8, 4TB/s 带宽) 跑 32K 长上下文
python3 01-foundations/vram_kv_calculator.py \
  --model deepseek-r1-32b --dtype fp8 --seq-len 32768 --concurrency 16 --card 950dt

# 4. 跑一遍单元测试
python3 -m unittest discover -s 01-foundations -v
```

### 给 C++ 开发者的“改代码练习”（不靠死背语法）
打开 [vram_kv_calculator.py](./vram_kv_calculator.py)，试着只改 5~10 行代码：
1. 在 `MODEL_PRESETS` 字典里新增一个你关心的模型（例如 `qwen2.5-14b` 或 `llama3-8b`）。
2. 在 [test_vram_kv_calculator.py](./test_vram_kv_calculator.py) 里加一条测试，验证你的新模型在 `910b` 上能算对显存。
3. 再跑 `python3 -m unittest discover -s 01-foundations -v`，看到全部 `OK` 就算通过。
