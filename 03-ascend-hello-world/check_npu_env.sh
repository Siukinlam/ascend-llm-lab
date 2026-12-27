#!/usr/bin/env bash
# 华为昇腾 NPU 环境一键体检脚本
# 用法: bash 03-ascend-hello-world/check_npu_env.sh

set -euo pipefail

echo "============================================================"
echo "  Huawei Ascend NPU Environment Check"
echo "============================================================"

echo "[1/5] CPU 架构与内存/磁盘概览"
echo "  Arch   : $(uname -m)"
echo "  Kernel : $(uname -r)"
free -h | sed -n '1,2p'
df -h / | sed -n '1,2p'

echo ""
echo "[2/5] 加载 CANN 环境变量（若存在）"
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  echo "  已加载: /usr/local/Ascend/ascend-toolkit/set_env.sh"
else
  echo "  [WARN] 未找到 /usr/local/Ascend/ascend-toolkit/set_env.sh（若在自定义路径请手动 source）"
fi

if [[ -f /usr/local/Ascend/ascend-toolkit/latest/version.cfg ]]; then
  echo "  CANN version.cfg:"
  sed 's/^/    /' /usr/local/Ascend/ascend-toolkit/latest/version.cfg
fi

echo ""
echo "[3/5] 检查 npu-smi info"
if command -v npu-smi >/dev/null 2>&1; then
  npu-smi info
else
  echo "  [ERROR] 未找到 npu-smi。请确认当前在昇腾机器上，且容器已挂载 /usr/local/sbin/npu-smi 和驱动目录。"
  exit 1
fi

echo ""
echo "[4/5] 检查 Python / PyTorch / torch_npu 版本与 NPU 算子冒烟测试"
python3 - <<'PY'
import sys
import time

print(f"  Python    : {sys.version.split()[0]}")
try:
    import torch
    print(f"  PyTorch   : {torch.__version__}")
except ImportError as exc:
    print(f"  [ERROR] 无法导入 torch: {exc}")
    sys.exit(1)

try:
    import torch_npu
    print(f"  torch_npu : {torch_npu.__version__}")
except ImportError as exc:
    print(f"  [ERROR] 无法导入 torch_npu: {exc}")
    sys.exit(1)

if not torch.npu.is_available():
    print("  [ERROR] torch.npu.is_available() == False")
    sys.exit(1)

count = torch.npu.device_count()
print(f"  可用 NPU 卡数: {count}")
for i in range(count):
    print(f"    npu:{i} -> {torch.npu.get_device_name(i)}")

# 做一个小矩阵乘法，确认计算与同步通道畅通
device = torch.device("npu:0")
a = torch.randn((1024, 1024), dtype=torch.bfloat16, device=device)
b = torch.randn((1024, 1024), dtype=torch.bfloat16, device=device)
torch.npu.synchronize()
t0 = time.perf_counter()
c = torch.matmul(a, b)
torch.npu.synchronize()
dt_ms = (time.perf_counter() - t0) * 1000.0
print(f"  [PASS] npu:0 BF16 MatMul (1024x1024) 成功 | shape={tuple(c.shape)} | 耗时={dt_ms:.2f} ms")
PY

echo ""
echo "[5/5] 可选推理引擎检查"
python3 - <<'PY'
for pkg in ("transformers", "vllm", "vllm_ascend", "peft"):
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "installed")
        print(f"  {pkg:14s}: {ver}")
    except ImportError:
        print(f"  {pkg:14s}: (未安装)")
PY

echo "============================================================"
echo "  体检完成！"
echo "============================================================"
