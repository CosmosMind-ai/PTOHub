# ptp_sched_batch_pack_ring__polish1

Reuse the configured decode buckets across static-kernel compilations.

- Subsystem: `core`
- Target tree: `vllm-ascend`
- Mount class: `standalone`
- Change: +59/-1 lines across 3 file(s): `vllm_ascend/compilation/compiler_interface.py`, `vllm_ascend/compilation/decode_capture_sizes.py`, `tests/ut/compilation/test_decode_capture_sizes.py`
- Added symbols: `def select_decode_capture_sizes`, `def decode_config`, `def test_decode_capture_selection_tracks_config_and_isolates_results`, `def test_decode_capture_selection_falls_back`, `def unavailable`
- Status: reference stack member (`stacks/reference-128k`)
- Measured: 128K long-context end-to-end: +0.46%

Apply: `git apply components/core/ptp_sched_batch_pack_ring__polish1/ptp_sched_batch_pack_ring__polish1.patch` at the root of the pinned `vllm-ascend` tree (see BASELINE.md).
