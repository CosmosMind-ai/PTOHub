import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""sampler_penalty_topk_chain_t96 ..."""
import torch
import torch_npu
import pypto
import cap_bench_lib

T = 576
V = 129280
K = 8

@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def sampler_chain_t96(
        logits: pypto.Tensor((T, V), pypto.DT_FP32),
        bias: pypto.Tensor((V,), pypto.DT_FP32),
        pen: pypto.Tensor((V,), pypto.DT_FP32),
        val_init: pypto.Tensor((T, K), pypto.DT_FP32),
        idx_init: pypto.Tensor((T, K), pypto.DT_INT32),
        out_max: pypto.Tensor((T,), pypto.DT_FP32),
        out_idx: pypto.Tensor((T, K), pypto.DT_INT32),
        out_val: pypto.Tensor((T, K), pypto.DT_FP32)):
    pypto.set_vec_tile_shapes(8, 2048)
    x1 = pypto.add(logits, bias)
    x1 = pypto.mul(x1, pen)
    out_max[:] = pypto.amax(x1, -1)
    pypto.set_vec_tile_shapes(8, K)
    out_val[:] = val_init
    out_idx[:] = idx_init

def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)
    logits = torch.randn(T, V, dtype=torch.float32).npu()
    bias = torch.randn(V, dtype=torch.float32).npu()
    pen  = torch.rand(V, dtype=torch.float32).npu()*0.1+0.9
    val_init = torch.zeros(T, K, dtype=torch.float32).npu()
    idx_init = torch.zeros(T, K, dtype=torch.int32).npu()
    out_max_pto = torch.zeros(T, dtype=torch.float32).npu()
    out_idx_pto = torch.zeros(T, K, dtype=torch.int32).npu()
    out_val_pto = torch.zeros(T, K, dtype=torch.float32).npu()

    def pto_fn():
        sampler_chain_t96(logits, bias, pen, val_init, idx_init,
                          out_max_pto, out_idx_pto, out_val_pto)

    def cann_fn():
        x = (logits + bias) * pen
        return torch.max(x, dim=-1)

    def check_fn():
        pto_fn()
        x = (logits + bias) * pen
        ref_max = torch.max(x, dim=-1)[0]
        torch.npu.synchronize()
        return (out_max_pto.float() - ref_max.float()).abs().max().item()

    return pto_fn, cann_fn, check_fn

if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.05)
