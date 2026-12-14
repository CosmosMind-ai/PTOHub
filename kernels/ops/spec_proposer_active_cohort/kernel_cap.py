import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Synthetic fixed-draft replay for spec_proposer_active_cohort.

Run one static case per process, for example:
    SPEC_T=96 SPEC_ACTIVE_PCT=75 SPEC_K=4 python kernel_cap.py
"""

import os

import torch
import torch_npu
import pypto

import cap_bench_lib


TOTAL = int(os.environ.get("SPEC_T", "24"))
ACTIVE_PCT = int(os.environ.get("SPEC_ACTIVE_PCT", "50"))
WIDTH = int(os.environ.get("SPEC_K", "4"))

if TOTAL not in (24, 96) or ACTIVE_PCT not in (25, 50, 75) or WIDTH not in (2, 3, 4):
    raise ValueError("Use SPEC_T=24/96, SPEC_ACTIVE_PCT=25/50/75, SPEC_K=2/3/4")

ACTIVE = TOTAL * ACTIVE_PCT // 100
HIDDEN = 5120
EPS = 1e-6
TOL = 0.02


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def prepare_p(
    hidden: pypto.Tensor((ACTIVE, HIDDEN), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN,), pypto.DT_BF16),
    prepared: pypto.Tensor((ACTIVE, HIDDEN), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(2, 1280)
    prepared[:] = pypto.rms_norm(hidden, weight, epsilon=EPS)


def make_case(phase):
    """Make one CPU fixture and its independent original-row oracle."""
    enabled = [
        (row + phase) % 4 < ACTIVE_PCT // 25
        for row in range(TOTAL)
    ]
    active_rows = [row for row in range(TOTAL) if enabled[row]]
    restore = [ACTIVE] * TOTAL
    for packed_row, original_row in enumerate(active_rows):
        restore[original_row] = packed_row

    original = torch.arange(TOTAL, dtype=torch.int32)
    slot = original + 1000
    position = original * 3 + phase + 1
    token_ids = (
        100 + original[:, None] * WIDTH
        + torch.arange(WIDTH, dtype=torch.int32)[None, :]
        + phase * 4096
    )
    length = 1 + (original + phase) % WIDTH
    token_ids = torch.where(
        torch.arange(WIDTH, dtype=torch.int32)[None, :] < length[:, None],
        token_ids,
        -1,
    )

    records = torch.full((TOTAL + 1, WIDTH + 3), -1, dtype=torch.int32)
    records[:TOTAL, :WIDTH] = token_ids
    records[:TOTAL, WIDTH] = length
    records[:TOTAL, WIDTH + 1] = position
    records[:TOTAL, WIDTH + 2] = slot
    records[TOTAL, WIDTH] = 0

    active_mask = torch.tensor(enabled, dtype=torch.bool)
    expected_ids = torch.where(active_mask[:, None], token_ids, -1)
    expected_lengths = torch.where(active_mask, length, 0)
    expected_packed = records[active_mask.nonzero(as_tuple=True)[0]]

    return (
        torch.tensor(active_rows, dtype=torch.int64),
        torch.tensor(active_rows + [TOTAL], dtype=torch.int64),
        torch.tensor(restore, dtype=torch.int64),
        records,
        expected_ids.npu(),
        expected_lengths.npu(),
        expected_packed.npu(),
    )


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    hidden = torch.randn(TOTAL, HIDDEN, dtype=torch.bfloat16).npu()
    weight = torch.randn(HIDDEN, dtype=torch.bfloat16).npu()
    cases = (make_case(0), make_case(1))

    active_rows = torch.empty(ACTIVE, dtype=torch.int64).npu()
    record_rows = torch.empty(ACTIVE + 1, dtype=torch.int64).npu()
    restore_rows = torch.empty(TOTAL, dtype=torch.int64).npu()

    records = torch.empty(TOTAL + 1, WIDTH + 3, dtype=torch.int32).npu()
    ref_ids_src = torch.empty(TOTAL + 1, WIDTH, dtype=torch.int32).npu()
    ref_len_src = torch.empty(TOTAL + 1, dtype=torch.int32).npu()
    ref_pos_src = torch.empty(TOTAL + 1, dtype=torch.int32).npu()
    ref_slot_src = torch.empty(TOTAL + 1, dtype=torch.int32).npu()

    packed_hidden_pto = torch.empty(ACTIVE, HIDDEN, dtype=torch.bfloat16).npu()
    packed_hidden_ref = torch.empty_like(packed_hidden_pto)
    prepared_pto = torch.empty_like(packed_hidden_pto)
    prepared_ref = torch.empty_like(packed_hidden_ref)

    packed_records = torch.empty(ACTIVE + 1, WIDTH + 3, dtype=torch.int32).npu()
    out_records = torch.empty(TOTAL, WIDTH + 3, dtype=torch.int32).npu()
    out_ids_pto = out_records[:, :WIDTH]
    out_len_pto = out_records[:, WIDTH]

    packed_ids_ref = torch.empty(ACTIVE + 1, WIDTH, dtype=torch.int32).npu()
    packed_len_ref = torch.empty(ACTIVE + 1, dtype=torch.int32).npu()
    packed_pos_ref = torch.empty(ACTIVE + 1, dtype=torch.int32).npu()
    packed_slot_ref = torch.empty(ACTIVE + 1, dtype=torch.int32).npu()
    out_ids_ref = torch.empty(TOTAL, WIDTH, dtype=torch.int32).npu()
    out_len_ref = torch.empty(TOTAL, dtype=torch.int32).npu()

    def install_case(case):
        active_cpu, record_cpu, restore_cpu, source_cpu = case[:4]
        active_rows.copy_(active_cpu)
        record_rows.copy_(record_cpu)
        restore_rows.copy_(restore_cpu)
        records.copy_(source_cpu)
        ref_ids_src.copy_(source_cpu[:, :WIDTH].contiguous())
        ref_len_src.copy_(source_cpu[:, WIDTH].contiguous())
        ref_pos_src.copy_(source_cpu[:, WIDTH + 1].contiguous())
        ref_slot_src.copy_(source_cpu[:, WIDTH + 2].contiguous())

    def select_into(source, indices, destination):
        destination.copy_(torch.index_select(source, 0, indices))

    def fixed_proposer(hidden_batch, prepared, fixed_drafts):
        """Prepare exactly ACTIVE hidden rows; issue prerecorded drafts unchanged."""
        prepare_p(hidden_batch, weight, prepared)
        return fixed_drafts

    def pto_fn():
        select_into(hidden, active_rows, packed_hidden_pto)
        select_into(records, record_rows, packed_records)
        proposed = fixed_proposer(packed_hidden_pto, prepared_pto, packed_records)
        select_into(proposed, restore_rows, out_records)

    def cann_fn():
        select_into(hidden, active_rows, packed_hidden_ref)
        select_into(ref_ids_src, record_rows, packed_ids_ref)
        select_into(ref_len_src, record_rows, packed_len_ref)
        select_into(ref_pos_src, record_rows, packed_pos_ref)
        select_into(ref_slot_src, record_rows, packed_slot_ref)
        proposed_ids, proposed_len = fixed_proposer(
            packed_hidden_ref, prepared_ref, (packed_ids_ref, packed_len_ref)
        )
        select_into(proposed_ids, restore_rows, out_ids_ref)
        select_into(proposed_len, restore_rows, out_len_ref)

    def capture_once(step):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            step()
        return graph

    def measure_error(case):
        _, _, _, _, expected_ids, expected_lengths, expected_packed = case
        ref_packed = torch.cat(
            (
                packed_ids_ref[:ACTIVE],
                packed_len_ref[:ACTIVE, None],
                packed_pos_ref[:ACTIVE, None],
                packed_slot_ref[:ACTIVE, None],
            ),
            dim=1,
        )
        exact_checks = (
            (out_ids_pto, expected_ids),
            (out_ids_ref, expected_ids),
            (out_len_pto, expected_lengths),
            (out_len_ref, expected_lengths),
            (packed_records[:ACTIVE], expected_packed),
            (ref_packed, expected_packed),
        )
        for actual, expected in exact_checks:
            if not torch.equal(actual, expected):
                return float("inf")

        expected_hidden = torch.index_select(hidden, 0, active_rows)
        if not torch.equal(packed_hidden_pto, expected_hidden):
            return float("inf")
        if not torch.equal(packed_hidden_ref, expected_hidden):
            return float("inf")

        expected_prepared = torch_npu.npu_rms_norm(
            expected_hidden, weight, epsilon=EPS
        )[0]
        errors = torch.stack(
            (
                (prepared_pto.float() - prepared_ref.float()).abs().max(),
                (prepared_pto.float() - expected_prepared.float()).abs().max(),
            )
        )
        maxdiff = errors.max().item()
        return maxdiff if maxdiff == maxdiff else float("inf")

    def check_fn():
        install_case(cases[0])
        pto_fn()
        cann_fn()
        torch.npu.synchronize()

        pto_graph = capture_once(pto_fn)
        cann_graph = capture_once(cann_fn)

        maxdiff = 0.0
        for case in cases:
            install_case(case)
            pto_graph.replay()
            cann_graph.replay()
            torch.npu.synchronize()
            maxdiff = max(maxdiff, measure_error(case))

        torch.npu.synchronize()
        del pto_graph, cann_graph
        install_case(cases[0])
        torch.npu.synchronize()
        return maxdiff

    install_case(cases[0])
    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=TOL)
