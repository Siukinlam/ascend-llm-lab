# 昇腾软件栈版本兼容性避坑手册（Version Hell Survival Guide）

在昇腾生态里，**80% 的新手报错本质上都是版本不匹配**。昇腾的软件栈是一条严格耦合的依赖链：

```text
宿主机 NPU 驱动 & 固件 (Driver / Firmware)
    └── CANN Toolkit & Kernels (910B 常用 8.x；950DT 需 9.1.0 / 9.2.0+)
        └── Python (常见 3.10 / 3.11)
            └── PyTorch + torch_npu (必须与 CANN 版本精确匹配)
                └── 上层引擎 (vLLM-Ascend / MindIE / ModelSlim / LLaMA-Factory / MindSpeed)
```

---

## 铁律（上机前必看）

1. **绝对不要在裸机上手动瞎装全套环境**：优先使用 **昇腾镜像仓库 / Quay / DockerHub 官方预装镜像**（例如 `vllm-ascend` 官方镜像或华为 `MindIE` 官方镜像）。
2. **宿主机驱动不能太老**：容器内的 CANN 版本受宿主机 Driver 向下/向上兼容范围约束。进机器第一件事就是跑 `03-ascend-hello-world/check_npu_env.sh` 记下宿主机 Driver 与 Firmware 版本。
3. **禁用盲目 `pip install --upgrade torch`**：直接升级 `torch` 会立刻导致 `torch_npu` 动态库符号找不到（`ImportError: undefined symbol` 或 `libtorch_npu.so` 报错）。
4. **每次验证成功立刻冻结依赖**：
   ```bash
   pip freeze > verified-requirements.txt
   ```

---

## 910B vs 950DT 常见环境检查表

| 层级 | 检查命令 | Ascend 910B 常见基线 | Ascend 950DT 注意事项 |
| :--- | :--- | :--- | :--- |
| 硬件芯片与显存 | `npu-smi info` | 910B1/B2/B3/B4（常见 64GB HBM） | 950DT（144GB HiZQ 2.0 HBM） |
| 驱动与固件 | `npu-smi info -t board -i 0` | 需与容器 CANN 匹配 | 需升级至支持 CANN 9.x 的新版驱动 |
| CANN 工具包 | `cat /usr/local/Ascend/ascend-toolkit/latest/version.cfg` | CANN 8.0.RC3 / 8.1+ | **必须切至 CANN 9.1.0 / 9.2.0+** |
| 环境变量 | `echo $ASCEND_TOOLKIT_HOME` | 必须 `source set_env.sh` | 同样需 `source set_env.sh` |
| PyTorch / NPU | `python3 -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__)"` | PyTorch 2.1 / 2.3 / 2.5 + 对应 `torch_npu` | 跟随 `vllm-ascend` 官方 950DT 镜像矩阵 |
| 推理框架 | `python3 -c "import vllm, vllm_ascend"` | `vLLM-Ascend` / `MindIE` | 查 `vLLM-Ascend` Release Note 确认 950DT 支持与 FP8/MTP 开关 |

---

## 我的实测通过镜像记录表（每次上机后填一行）

> 把自己亲测跑通的组合记在这里，下次开机直接复用，拒绝重复踩坑。

| 日期 | 算力平台 | 芯片型号 | 宿主机 Driver | Docker 镜像 Tag | CANN | PyTorch / `torch_npu` | 推理/训练框架 | 验证模型 | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| _待实测_ | OpenI / 魔乐 | 910B | - | - | - | - | transformers + torch_npu | Qwen2.5-7B-Instruct | Stage 3 首个里程碑 |
| _待实测_ | 华为云 / 算力云 | 910B | - | - | - | - | vLLM-Ascend | Qwen2.5-7B-Instruct | Stage 4 并发压测 |
