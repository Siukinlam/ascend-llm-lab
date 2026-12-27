#!/usr/bin/env bash
# 政企断网内网离线交付：镜像 + 模型权重 + SHA256 校验清单 打包与还原脚本
#
# 外网打包示例：
#   bash 05-tuning-and-offline/offline_bundle.sh pack \
#     --image quay.io/ascend/vllm-ascend:v0.7.3rc1 \
#     --model-dir /data/models/Qwen2.5-7B-Instruct \
#     --out-dir /data/offline_bundle_qwen7b
#
# 内网还原示例：
#   bash 05-tuning-and-offline/offline_bundle.sh unpack \
#     --bundle-dir /data/offline_bundle_qwen7b

set -euo pipefail

usage() {
  cat <<'EOF'
用法:
  offline_bundle.sh pack   --image <IMAGE:TAG> --model-dir <MODEL_DIR> --out-dir <OUT_DIR> [--req <requirements.txt>]
  offline_bundle.sh unpack --bundle-dir <BUNDLE_DIR> [--model-dest <DEST_DIR>]
EOF
}

cmd_pack() {
  local image=""
  local model_dir=""
  local out_dir=""
  local req_file=""

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --image) image="$2"; shift 2 ;;
      --model-dir) model_dir="$2"; shift 2 ;;
      --out-dir) out_dir="$2"; shift 2 ;;
      --req) req_file="$2"; shift 2 ;;
      *) echo "[ERROR] 未知参数: $1"; usage; exit 1 ;;
    esac
  done

  if [[ -z "${image}" || -z "${model_dir}" || -z "${out_dir}" ]]; then
    echo "[ERROR] pack 需要 --image, --model-dir, --out-dir"
    usage
    exit 1
  fi

  mkdir -p "${out_dir}"
  echo "[1/4] 记录宿主机架构与元信息..."
  cat > "${out_dir}/MANIFEST.txt" <<EOF
CREATED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
HOST_ARCH=$(uname -m)
IMAGE=${image}
MODEL_NAME=$(basename "${model_dir}")
EOF

  echo "[2/4] 导出 Docker 镜像 (${image}) -> image.tar.gz ..."
  docker save "${image}" | gzip -1 > "${out_dir}/image.tar.gz"

  echo "[3/4] 打包模型权重 (${model_dir}) -> model.tar ..."
  # 模型权重本身多为高熵浮点数，gzip 压缩收益很低且极慢，用普通 tar 打包最快
  tar -cf "${out_dir}/model.tar" -C "$(dirname "${model_dir}")" "$(basename "${model_dir}")"

  if [[ -n "${req_file}" && -f "${req_file}" ]]; then
    echo "[3.5/4] 下载 Python 离线 wheel 包..."
    mkdir -p "${out_dir}/wheels"
    pip download -r "${req_file}" -d "${out_dir}/wheels"
  fi

  echo "[4/4] 生成 SHA256 校验清单..."
  (
    cd "${out_dir}"
    sha256sum MANIFEST.txt image.tar.gz model.tar > SHA256SUMS.txt
  )

  echo "[DONE] 离线交付包制作完成: ${out_dir}"
  ls -lh "${out_dir}"
}

cmd_unpack() {
  local bundle_dir=""
  local model_dest="/data/models"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --bundle-dir) bundle_dir="$2"; shift 2 ;;
      --model-dest) model_dest="$2"; shift 2 ;;
      *) echo "[ERROR] 未知参数: $1"; usage; exit 1 ;;
    esac
  done

  if [[ -z "${bundle_dir}" ]]; then
    echo "[ERROR] unpack 需要 --bundle-dir"
    usage
    exit 1
  fi

  echo "[1/4] 检查包元信息与宿主机架构..."
  cat "${bundle_dir}/MANIFEST.txt"
  echo "CURRENT_HOST_ARCH=$(uname -m)"

  echo "[2/4] 校验 SHA256 完整性..."
  (
    cd "${bundle_dir}"
    sha256sum -c SHA256SUMS.txt
  )

  echo "[3/4] 导入 Docker 镜像..."
  docker load -i "${bundle_dir}/image.tar.gz"

  echo "[4/4] 解压模型权重到 ${model_dest} ..."
  mkdir -p "${model_dest}"
  tar -xf "${bundle_dir}/model.tar" -C "${model_dest}"

  echo "[DONE] 离线还原完成！启动服务时请务必设置: export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
}

main() {
  if [[ $# -lt 1 ]]; then
    usage
    exit 1
  fi
  local subcmd="$1"
  shift
  case "${subcmd}" in
    pack) cmd_pack "$@" ;;
    unpack) cmd_unpack "$@" ;;
    -h|--help) usage ;;
    *) echo "[ERROR] 未知子命令: ${subcmd}"; usage; exit 1 ;;
  esac
}

main "$@"
