import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py: self-contained T=96 residual buffer coloring benchmark."""

import torch
import torch_npu
import pypto

import cap_bench_lib


TOKENS = 96
HIDDEN = 5120
LAYERS = 40
EPS = 1e-6
SHAPE = (TOKENS, HIDDEN)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def consume_residual(
    residual: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    output: pypto.Tensor((TOKENS, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    output[:] = pypto.rms_norm(residual, weight, epsilon=EPS)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    initial = torch.randn(SHAPE, dtype=torch.bfloat16).npu()
    weight = torch.randn(HIDDEN, dtype=torch.bfloat16).npu()
    updates = tuple(
        torch.randn(SHAPE, dtype=torch.bfloat16).npu()
        for _ in range(LAYERS)
    )

    def buffer():
        return torch.empty(SHAPE, dtype=torch.bfloat16, device=initial.device)

    pto_banks = (buffer(), buffer())
    cann_banks = (buffer(), buffer())
    cann_scratch = buffer()
    pto_output = buffer()
    cann_output = buffer()
    final_bank = (LAYERS - 1) & 1

    def pto_fn():
        """On the capture stream, each add finishes reading before bank reuse."""
        source = initial
        for layer, update in enumerate(updates):
            destination = pto_banks[layer & 1]
            torch.add(source, update, out=destination)
            source = destination
        consume_residual(pto_banks[final_bank], weight, pto_output)

    def cann_fn():
        """Materialize the producer result and copy it at each inter-layer seam."""
        source = initial
        for layer, update in enumerate(updates[:-1]):
            destination = cann_banks[layer & 1]
            torch.add(source, update, out=cann_scratch)
            destination.copy_(cann_scratch)
            source = destination

        torch.add(source, updates[-1], out=cann_banks[final_bank])
        consume_residual(cann_banks[final_bank], weight, cann_output)

    def check_fn():
        """Warm both paths and compare the last two residuals and final output."""
        differences = []
        for case in range(2):
            if case:
                initial.neg_()
            pto_fn()
            cann_fn()
            for actual, expected in zip(
                (*pto_banks, pto_output),
                (*cann_banks, cann_output),
            ):
                differences.append(
                    (actual.float() - expected.float()).abs().max()
                )

        initial.neg_()
        return torch.stack(differences).max().item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-12)
