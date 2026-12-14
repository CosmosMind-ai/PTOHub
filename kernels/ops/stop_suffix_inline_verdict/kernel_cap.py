import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""kernel_cap.py: one-byte stop-state transition for 96 decode requests."""

import torch
import torch_npu
import pypto

import cap_bench_lib


T = 96
LANES = 16
BIT_WIDTH = 128
RECORD_WIDTH = 32
STOP = "é".encode("utf-8")


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def stop_step_p(
    bits: pypto.Tensor((T, BIT_WIDTH), pypto.DT_BF16),
    previous: pypto.Tensor((T, LANES), pypto.DT_BF16),
    record: pypto.Tensor((T, RECORD_WIDTH), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 16)

    bit0 = bits[:, 0:16]
    bit1 = bits[:, 16:32]
    bit2 = bits[:, 32:48]
    bit3 = bits[:, 48:64]
    bit4 = bits[:, 64:80]
    bit5 = bits[:, 80:96]
    bit6 = bits[:, 96:112]
    bit7 = bits[:, 112:128]

    zero1 = bit1 * -1.0 + 1.0
    zero2 = bit2 * -1.0 + 1.0
    zero3 = bit3 * -1.0 + 1.0
    zero4 = bit4 * -1.0 + 1.0
    zero5 = bit5 * -1.0 + 1.0
    zero6 = bit6 * -1.0 + 1.0

    common = (bit7 * bit0) * (zero4 * zero2)
    is_lead = common * (bit6 * zero5) * (zero3 * bit1)
    is_final = common * (zero6 * bit5) * (bit3 * zero1)

    record[:, 0:16] = is_lead
    record[:, 16:32] = previous * is_final


def pack_bits(values):
    raw = torch.tensor(values, dtype=torch.int32)
    shifts = torch.arange(8, dtype=torch.int32)
    planes = (raw[:, None] >> shifts[None, :]) & 1
    return planes.repeat_interleave(LANES, dim=1).to(torch.bfloat16)


def pack_field(values):
    return (
        torch.tensor(values, dtype=torch.bfloat16)
        .reshape(T, 1)
        .repeat(1, LANES)
    )


def expected_record(histories, values):
    updated = [
        history + bytes([value])
        for history, value in zip(histories, values)
    ]
    state = pack_field([text.endswith(STOP[:1]) for text in updated])
    verdict = pack_field([text.endswith(STOP) for text in updated])
    return torch.cat((state, verdict), dim=1)


def stop_step_cann(bits, previous, record):
    bit0, bit1, bit2, bit3, bit4, bit5, bit6, bit7 = bits.split(LANES, dim=1)
    common = (bit7 * bit0) * ((1.0 - bit4) * (1.0 - bit2))
    is_lead = common * (bit6 * (1.0 - bit5)) * ((1.0 - bit3) * bit1)
    is_final = common * ((1.0 - bit6) * bit5) * (bit3 * (1.0 - bit1))
    record[:, :LANES].copy_(is_lead)
    record[:, LANES:].copy_(previous * is_final)


def build():
    torch.npu.set_device(0)

    cases = (
        (b"", 0xC3, 0xA9),
        (b"x" * 31 + b"\xc3", 0xA9, 0x21),
        (b"", 0xC2, 0xA9),
        (b"", 0xC3, 0xA8),
        (b"\xc3", 0xA8, 0xA9),
        (b"x", 0x00, 0x41),
    )
    rows = [cases[index % len(cases)] for index in range(T)]
    histories = [row[0] for row in rows]
    first = [row[1] for row in rows]
    second = [row[2] for row in rows]

    bits = pack_bits(first).npu()
    previous = pack_field([text.endswith(STOP[:1]) for text in histories]).npu()
    record_pto = torch.zeros((T, RECORD_WIDTH), dtype=torch.bfloat16).npu()
    record_cann = torch.zeros_like(record_pto)

    def pto_fn():
        stop_step_p(bits, previous, record_pto)

    def cann_fn():
        stop_step_cann(bits, previous, record_cann)

    def check_fn():
        pto_fn()
        cann_fn()
        expected_first = expected_record(histories, first).npu()
        first_error = torch.maximum(
            (record_pto - expected_first).abs().max(),
            (record_cann - expected_first).abs().max(),
        )

        second_bits = pack_bits(second).npu()
        second_pto = torch.zeros_like(record_pto)
        second_cann = torch.zeros_like(record_cann)
        stop_step_p(
            second_bits, record_pto[:, :LANES].contiguous(), second_pto
        )
        stop_step_cann(
            second_bits, record_cann[:, :LANES].contiguous(), second_cann
        )
        next_histories = [
            (history + bytes([value]))[-32:]
            for history, value in zip(histories, first)
        ]
        expected_second = expected_record(next_histories, second).npu()
        second_error = torch.maximum(
            (second_pto - expected_second).abs().max(),
            (second_cann - expected_second).abs().max(),
        )
        error = torch.maximum(first_error, second_error)
        torch.npu.synchronize()
        return error.item()

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=1e-6)
