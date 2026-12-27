# Stage 6：昇腾 910B → 950DT 生态迁移与新卡标准备忘

在 **昇腾 910B** 上练会的 Docker 容器化部署、软件栈排查逻辑、`vLLM-Ascend` / `MindIE` 参数调优、并发压测与断网离线交付，**80% 以上可直接平移至昇腾 950DT**。但 950DT 并不是简单的“显存放大版 910B”，需要提前补齐以下 3 个核心代际变化。

---

## 1. 应用与推理部署层的 3 大变化

| 维度 | Ascend 910B（现网主力练手卡） | Ascend 950DT（新一代主力卡） | 工程应对动作 |
| :--- | :--- | :--- | :--- |
| **软件栈基线** | CANN 8.x 镜像为主 | **CANN 9.1.0 / 9.2.0+** 重点适配 | 不可直接沿用旧版 CANN 8.x 镜像；体检脚本与环境检测需随新版 Release Note 更新 |
| **显存与量化** | 64GB HBM，量化主打 **INT8 / W8A8 / W4A16** | **144GB 自研 HiZQ 2.0 HBM（4TB/s 带宽）**；原生支持 **FP8 (1 PFLOPS)、FP4 (2 PFLOPS)、MXFP4、HiF8** | 调优重心转向 **FP8 / W4A4 权重 + MTP 投机解码 + EP 专家并行**，榨干高带宽下的吐字速度 |
| **核心部署拓扑** | 单机单卡 / 单机多卡 TP | **PD 分离 + 超节点（灵衢 UB 互联）** | 950PR 偏重 Prefill，950DT 凭借超高访存带宽主攻 Decode 与训练；高频涉及多机 PD 分离与跨机调度 |

---

## 2. 底层算子开发层（Ascend C）的硬性代际差异

如果未来深入到用 **Ascend C** 手写底层融合算子：
- 950 系列在底层硬件微架构上有较大变动（如调整数据直通路径、UB Bank 结构变化、Vector 核架构切换、取消 4:2 结构化稀疏等旧特性）。
- 910B 上做过极限硬件调优的旧版自定义算子**不能直接照搬**到 950 系列。
- 常规开源大模型的应用级部署与微调，底层算子适配由华为官方及 `vLLM-Ascend` / `MindIE` / `MindSpeed` 社区承担。

---

## 3. 提前掌握的 3 项 950DT 知识清单

- [ ] **精读 `vLLM-Ascend` 官方文档中关于 Ascend 950DT 的部署与并行章节**：重点搞清楚 MoE 模型（如 DeepSeek 系列）的 **DP（数据并行）+ TP（张量并行）+ EP（专家并行）** 混合配置、FP8/W4A4 量化开关以及 **MTP（Multi-Token Prediction）投机解码** 参数。
- [ ] **吃透 PD 分离（Prefill-Decode Disaggregation）架构**：
  - 结合 Stage 2 的 `mini_gpt_kv_cache.py` 直觉：Prefill（吃算力）和 Decode（吃带宽）混部在同一组卡上会互相干扰，导致高并发下首字与解码抖动。
  - PD 分离将 Prefill 实例与 Decode 实例解耦，Prefill 算完后通过高速互联把 KV Cache 传给 Decode 实例续吐 token。
- [ ] **持续跟踪昇腾社区 CANN 9.x Release Note 与真机踩坑帖**：第一时间记录新版本的兼容性变更到 [docs/cann-compatibility.md](../docs/cann-compatibility.md)。
