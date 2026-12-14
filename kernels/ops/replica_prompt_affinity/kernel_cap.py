import torch, torch_npu
import pypto
import cap_bench_lib
#!/usr/bin/env python3
"""Host affinity policy and a capture-safe prefix-reuse microbenchmark."""

from dataclasses import dataclass
from math import isfinite
from typing import Callable

import torch
import torch_npu
import pypto

import cap_bench_lib


MIN_PREFIX_TOKENS = 8_192
MAX_PREFIX_TOKENS = 32_768
MIN_NET_SAVING_US = 100

PREFIX_TOKENS = 8_192
SUFFIX_TOKENS = 192
HIDDEN_SIZE = 5_120
EPS = 1e-6


@dataclass(frozen=True, slots=True)
class ReplicaQuote:
    """Bounds for the same request and current engine epoch.

    waiting_upper includes unacknowledged dispatch reservations.
    resident_prefix_tokens counts matching committed, complete cache blocks.
    Queue/prefill bounds include the prefill work expected on this replica.
    """

    rank: int
    observed_ns: int
    waiting_upper: int
    resident_prefix_tokens: int
    ready_for_override: bool
    queue_prefill_lower_us: int
    queue_prefill_upper_us: int


def choose_replica(
    baseline: ReplicaQuote | None,
    alternatives: tuple[ReplicaQuote, ...],
    *,
    now_ns: int,
    max_quote_age_ns: int,
    short_queue_limit: int,
    route_overhead_upper_us: int,
    try_reserve: Callable[[ReplicaQuote, int], bool],
) -> int | None:
    """Return a reserved override rank, or None to keep native routing.

    The adapter supplies only ranks eligible for this request. try_reserve
    atomically rechecks the quote's epoch, freshness and queue cap against the
    dispatch ledger; failure must leave the ledger unchanged. The caller owns
    the reservation through dispatch acknowledgment or cancellation.
    """
    if (
        baseline is None
        or max_quote_age_ns <= 0
        or short_queue_limit <= 0
        or route_overhead_upper_us < 0
    ):
        return None

    def valid(quote: ReplicaQuote) -> bool:
        return (
            0 <= now_ns - quote.observed_ns <= max_quote_age_ns
            and quote.waiting_upper >= 0
            and quote.resident_prefix_tokens >= 0
            and 0 <= quote.queue_prefill_lower_us <= quote.queue_prefill_upper_us
        )

    if not valid(baseline):
        return None

    best = None
    best_key = None
    for candidate in alternatives:
        if (
            candidate.rank == baseline.rank
            or not candidate.ready_for_override
            or not valid(candidate)
            or candidate.waiting_upper + 1 > short_queue_limit
            or not MIN_PREFIX_TOKENS
            <= candidate.resident_prefix_tokens
            <= MAX_PREFIX_TOKENS
            or candidate.resident_prefix_tokens <= baseline.resident_prefix_tokens
        ):
            continue

        saving_us = (
            baseline.queue_prefill_lower_us
            - candidate.queue_prefill_upper_us
            - route_overhead_upper_us
        )
        if saving_us < MIN_NET_SAVING_US:
            continue

        key = (saving_us, -candidate.waiting_upper, -candidate.rank)
        if best_key is None or key > best_key:
            best, best_key = candidate, key

    if best is None or not try_reserve(best, short_queue_limit):
        return None
    return best.rank


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
def suffix_rms(
    hidden: pypto.Tensor((SUFFIX_TOKENS, HIDDEN_SIZE), pypto.DT_BF16),
    weight: pypto.Tensor((HIDDEN_SIZE,), pypto.DT_BF16),
    output: pypto.Tensor((SUFFIX_TOKENS, HIDDEN_SIZE), pypto.DT_BF16),
):
    pypto.set_vec_tile_shapes(4, 1280)
    output[:] = pypto.rms_norm(hidden, weight, epsilon=EPS)


def build():
    torch.npu.set_device(0)
    torch.manual_seed(0)

    full_input = torch.randn(
        PREFIX_TOKENS + SUFFIX_TOKENS, HIDDEN_SIZE, dtype=torch.bfloat16
    ).npu()
    weight = (0.5 + 0.5 * torch.rand(HIDDEN_SIZE)).to(torch.bfloat16).npu()
    suffix_input = full_input[PREFIX_TOKENS:].clone()
    suffix_output = torch.zeros(
        SUFFIX_TOKENS, HIDDEN_SIZE, dtype=torch.bfloat16
    ).npu()
    cached_prefix = torch_npu.npu_rms_norm(
        full_input[:PREFIX_TOKENS], weight, epsilon=EPS
    )[0]

    def pto_fn():
        suffix_rms(suffix_input, weight, suffix_output)
        return cached_prefix, suffix_output

    def cann_fn():
        return torch_npu.npu_rms_norm(full_input, weight, epsilon=EPS)[0]

    def check_fn():
        prefix, suffix = pto_fn()
        reference = cann_fn()
        prefix_error = (prefix.float() - reference[:PREFIX_TOKENS].float()).abs().max()
        suffix_error = (suffix.float() - reference[PREFIX_TOKENS:].float()).abs().max()
        maxdiff = torch.maximum(prefix_error, suffix_error).item()
        return maxdiff if isfinite(maxdiff) else float("inf")

    return pto_fn, cann_fn, check_fn


if __name__ == "__main__":
    pto_fn, cann_fn, check_fn = build()
    maxdiff = check_fn()
    cap_bench_lib.verdict(pto_fn, cann_fn, maxdiff, tol=0.02)
