# dense_gate_router_softmax_topk_chain

- Subsystem: `sample`
- Kernel files: `kernel_cap.py`, `kernel_cap_1.py`
- Kernel bench: 43.8 us vs reference 103.2 us (x2.3562, maxdiff 5.960464477539063e-08)

PTO kernel module with measured bench evidence (`BENCH.json`, raw harness output in `EVIDENCE.json`). Integrates via the capture route: import the module and route the target op at the call site (see docs/mounting.md#kernel-components).
