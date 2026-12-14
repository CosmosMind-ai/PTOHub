<p align="center">
  <img src="assets/cosmosmind_logo.svg" alt="CosmosMind" height="110"/>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/metarsi_logo.png" alt="MetaRSI" height="110"/>
</p>

<h3 align="center">
  <b>PTOHub</b><br/>
  A mountable PTO component ecosystem for LLM inference serving stacks<br/>
  <sub>面向大模型推理部署的 PTO 组件生态库</sub>
</h3>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat&labelColor=555555" alt="License"/></a>
  <img src="https://img.shields.io/badge/Components-292-brightgreen?style=flat&labelColor=555555" alt="Components"/>
  <img src="https://img.shields.io/badge/Python-%E2%89%A53.9-blue?style=flat&labelColor=555555" alt="Python"/>
</p>

<p align="center">
  <a href="docs/mounting.md"><b>Mounting Guide 挂载指南</b></a> |
  <a href="#组件示例"><b>Examples 组件示例</b></a> |
  <a href="benchmarks/README.md"><b>Benchmarks 实测协议</b></a> |
  <a href="examples/serve_demo.sh"><b>Example 示例</b></a> |
  <a href="CONTRIBUTING.md"><b>Contributing 参与</b></a>
</p>

<p align="center">
  <b>中文</b> | <a href="README_EN.md"><b>English</b></a>
</p>

---

## PTO 与 PTOHub

**PTO**（Parallel Tile Operation）是昇腾面向 Tile（硬件感知数据块）的并行编程范式，由虚拟指令集（PTO-ISA）、编译器（PyPTO）与运行时三层组成。它以 Python 原生的方式表达核内计算：开发者通过 `@pypto.frontend.jit` 编写核函数，显式控制 tile 切分、片上 SRAM 分配与指令流水，编译链路经多级 IR 逐级降级到 NPU 设备二进制。

这套范式相对通用算子路径的优势在于：

- **显式的硬件控制**：数据搬运（MTE2/MTE3）、矩阵核与向量核（CUBE/VEC）流水、片上内存都在源码级可控，通用算子为兼容性保留的余量可以被直接收回
- **可预测**：单次编译结果确定，性能不随 autotune 的策略漂移
- **可观测**：IR trace、芯片泳道、核内泳道、replay 全部文本化，每个优化决策的效果可精确归因
- **可组合**：核函数是独立的 Python 模块，可按调用点替换、叠加与二次开发

PTOHub 是把这套能力落成可直接取用的组件库：**213 件 PTO 内核组件**，每一件都经过正确性核验，并且带与生产算子序列在同输入形状下对测的实测加速比，原始测量输出随件附上。全部组件由我们自研的 **MetaRSI**（自治递归自我改进框架）在真实加速器部署栈上持续演化产出。

## 组件版图（按推理层）

| 推理层 | PTO 内核 | 内容 |
|---|---:|---|
| `attention/` | 92 | MLA、Lightning Indexer、旋转位置编码、engram 短卷积等注意力路径 |
| `ops/` | 60 | glue 暂存区、KV 追加、layer 参数管理等通用算子与量化路径 |
| `sample/` | 40 | 采样尾链：penalty、top-k/top-p 门控、logits 处理 |
| `distributed/` | 18 | EP/多卡协同与集合通信路径 |
| `spec_decode/` | 2 | 投机采样的 draft/verify 流水线 |
| `worker/` | 1 | model runner 输入准备 |
| 小计 | **213** | |

另收 91 件 serving 补丁组件（`components/`）：与 PTO 无关的 serving 层改进（调度器、worker、KV 内存等，37 件带 128K 长上下文端到端实测数字），作为补充一并收录；逐件分布见 `components/INDEX.json`。

## 组件示例

逐件独立的内核组件示例，数字均为同输入形状下对生产 CANN 算子序列的实测加速比（完整口径见[测量协议](docs/measurement.md)）：

| 组件 | 推理层 | 机制 | 实测 |
|---|---|---|---|
| [engram_shortconv_residual](kernels/attention/engram_shortconv_residual) | attention | engram 短卷积残差路径（三抽头历史布局，对照真实 conv2d 链） | ×10.73 |
| [hbg_mla_scale_view_contract](kernels/attention/hbg_mla_scale_view_contract) | attention | MLA 逐行动态量化的 scale 视图契约 | ×7.59 |
| [engram_history_two_span](kernels/attention/engram_history_two_span) | attention | engram 固定相位短卷积的双段历史拼接（对照 ATen convolution） | ×7.57 |
| [hbg_kv_append_meta_step](kernels/ops/hbg_kv_append_meta_step) | ops | decode kv_append 段三段链的 PTO 接管 | ×6.54 |
| [hbg_engram_window_parity](kernels/attention/hbg_engram_window_parity) | attention | engram 窗口奇偶双图的转置 FIR 复用 | ×6.15 |
| [engram_causal_window_join](kernels/attention/engram_causal_window_join) | attention | engram 因果窗拼接 | ×5.65 |
| [mla_norm_rope_kvstore_seg](kernels/attention/mla_norm_rope_kvstore_seg) | attention | MLA norm + RoPE + KV 落盘段的 PTO 融合（对照 npu_rms_norm 链） | ×5.29 |
| [fusion_token_egress_slab_pack2](kernels/ops/fusion_token_egress_slab_pack2) | ops | token 出站 slab 打包 | ×4.81 |

## 每件的实测结果在哪里

- **逐件结论**：各组件目录的 `README.md`（`kernels/<推理层>/<名称>/` 或 `components/<子系统>/<名称>/`）
- **结构化数据**：同目录 `BENCH.json`（PTO 与对照耗时、加速比、误差、机器与日期）
- **原始测量输出**：内核组件同目录 `EVIDENCE.json`
- **测量程序本体**：`benchmarks/cap_bench_lib.py`（与内核脚本同目录 import 即可复跑）
- **参考组合配置**：`stacks/reference-128k/MANIFEST.json`
- **测量协议与环境**：`docs/measurement.md`

## 快速开始

```bash
pip install .

# 准备 pin 底座（见 BASELINE.md）
pto-hub bootstrap --workdir /path/to/base

# 浏览组件：PTO 内核与 serving 补丁
pto-hub list --kernels --min-speedup 5
pto-hub list --subsys attention

# 挂载补丁组件（先预检）
pto-hub install block_table_swap_slot_compact_batch --workdir /path/to/base --dry-run
```

## 由 MetaRSI 产出

本库全部组件由 **MetaRSI** 的自治闭环产出：LLM 提案、自动挂接、组件级实测初筛、预检门禁、端到端实测、判决、经验回流，再进入下一轮提案。组件持续增加。

## 协议

Apache 2.0，见 [LICENSE](LICENSE)。
