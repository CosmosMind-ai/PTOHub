<p align="center">
  <img src="assets/cosmosmind_logo.svg" alt="CosmosMind" height="110"/>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/metarsi_logo.png" alt="MetaRSI" height="110"/>
</p>

<h3 align="center">
  <b>PTOHub</b><br/>
  A mountable PTO component ecosystem for LLM inference serving stacks<br/>
</h3>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat&labelColor=555555" alt="License"/></a>
  <img src="https://img.shields.io/badge/Components-292-brightgreen?style=flat&labelColor=555555" alt="Components"/>
  <img src="https://img.shields.io/badge/Python-%E2%89%A53.9-blue?style=flat&labelColor=555555" alt="Python"/>
</p>

<p align="center">
  <a href="docs/mounting.md"><b>Mounting Guide</b></a> |
  <a href="#component-examples"><b>Examples</b></a> |
  <a href="benchmarks/README.md"><b>Benchmarks</b></a> |
  <a href="examples/serve_demo.sh"><b>Example</b></a> |
  <a href="CONTRIBUTING.md"><b>Contributing</b></a>
</p>

<p align="center">
  <a href="README.md"><b>中文</b></a> | <b>English</b>
</p>

---

## PTO and PTOHub

**PTO** (Parallel Tile Operation) is Ascend's parallel programming paradigm built around the tile, the hardware-aware unit of data. It comprises a virtual instruction set (PTO-ISA), a compiler (PyPTO), and a runtime. Kernel functions are written in Python-native form: developers author kernels with `@pypto.frontend.jit`, explicitly controlling tile partitioning, on-chip SRAM allocation, and the instruction pipeline, while the compile chain lowers through multiple IR levels down to the NPU device binary.

The advantages over general-purpose operator paths:

- **Explicit hardware control**: data movement (MTE2/MTE3), the matrix and vector engines (CUBE/VEC), and on-chip memory are all controllable at source level, reclaiming the headroom that general-purpose operators reserve for compatibility
- **Predictable**: a single compilation produces a deterministic result; performance does not drift with autotune policies
- **Observable**: IR traces, chip-level and in-core swimlanes, and replay are all textual, so the effect of every optimization decision can be attributed precisely
- **Composable**: kernels are self-contained Python modules that can be swapped, stacked, and extended per call site

PTOHub turns this into a ready-to-use component library: **213 PTO kernel components**, each correctness-validated and carrying a speedup measured against the production operator sequence at identical input shapes, with the raw measurement output shipped alongside. Every component is produced by **MetaRSI**, our autonomous recursive self-improvement framework, evolving on a real accelerator deployment stack.

## Component map by inference layer

| Layer | PTO kernels | Content |
|---|---:|---|
| `attention/` | 92 | MLA, Lightning Indexer, rotary embedding, engram short-conv paths |
| `ops/` | 60 | glue scratch arenas, KV append, layer-parameter management, general ops and quantization |
| `sample/` | 40 | sampling tail chains: penalty, top-k/top-p gating, logits processing |
| `distributed/` | 18 | EP / multi-card coordination and collective paths |
| `spec_decode/` | 2 | speculative draft/verify pipeline |
| `worker/` | 1 | model-runner input preparation |
| subtotal | **213** | |

A companion set of **serving patch components** (`components/`, 79) collects PTO-unrelated serving-layer improvements (scheduler, worker, KV memory; 37 with measured 128K long-context end-to-end results); their per-layer distribution is in `components/INDEX.json`.

## Component examples

Self-contained kernel component examples; numbers are measured speedups against the production CANN operator sequence at identical input shapes (full protocol in [docs/measurement.md](docs/measurement.md)):

| Component | Layer | Mechanism | Measured |
|---|---|---|---|
| [engram_shortconv_residual](kernels/attention/engram_shortconv_residual) | attention | engram short-conv residual path over a three-tap history layout (vs the real conv2d chain) | x10.73 |
| [hbg_mla_scale_view_contract](kernels/attention/hbg_mla_scale_view_contract) | attention | scale view contract for per-row dynamic MLA quantization | x7.59 |
| [engram_history_two_span](kernels/attention/engram_history_two_span) | attention | two-span history join for the fixed-phase engram short conv (vs ATen convolution) | x7.57 |
| [hbg_kv_append_meta_step](kernels/ops/hbg_kv_append_meta_step) | ops | PTO takeover of the three-call decode kv_append chain | x6.54 |
| [hbg_engram_window_parity](kernels/attention/hbg_engram_window_parity) | attention | transposed FIR reuse across even/odd engram window graphs | x6.15 |
| [engram_causal_window_join](kernels/attention/engram_causal_window_join) | attention | causal window join for engram | x5.65 |
| [mla_norm_rope_kvstore_seg](kernels/attention/mla_norm_rope_kvstore_seg) | attention | PTO fusion of the MLA norm + RoPE + KV store stage (vs the npu_rms_norm chain) | x5.29 |
| [fusion_token_egress_slab_pack2](kernels/ops/fusion_token_egress_slab_pack2) | ops | token egress slab packing | x4.81 |

## Where the measurements live

- **Per-component result**: the `README.md` in each component directory (`kernels/<layer>/<name>/` or `components/<subsystem>/<name>/`)
- **Structured data**: `BENCH.json` in the same directory (PTO vs reference latency, speedup, error bound, machine and date)
- **Raw measurement output**: `EVIDENCE.json` for kernel components
- **The measurement program itself**: `benchmarks/cap_bench_lib.py` (drop it next to a kernel script and rerun)
- **Reference combination**: `stacks/reference-128k/MANIFEST.json`
- **Protocol and environment**: `docs/measurement.md`

## Quick start

```bash
pip install .

# Prepare the pinned base trees (see BASELINE.md)
pto-hub bootstrap --workdir /path/to/base

# Browse components: PTO kernels and serving patches
pto-hub list --kernels --min-speedup 5
pto-hub list --subsys attention

# Mount a patch component (preflight first)
pto-hub install block_table_swap_slot_compact_batch --workdir /path/to/base --dry-run
```

## Produced by MetaRSI

Every component in this library comes out of the **MetaRSI** autonomous loop: LLM proposals, automated attach, component-level bench screening, a pre-flight gate, end-to-end measurement, verdicts, and experience feedback into the next round. Components keep landing.

## License

Apache 2.0, see [LICENSE](LICENSE).
