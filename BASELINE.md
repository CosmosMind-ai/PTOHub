# Base Pins

All component patches and the reference stack are verified (`git apply` semantics) against the following base trees; `tools/verify_all.sh` reruns the full check:

| Base | Repository | Pin |
|---|---|---|
| serving trunk | vllm-project/vllm | `6e448d0ea9bf3d88d898b65449ca6dc2aec170ac` (exactly tag `v0.27.1`) |
| 910C backend | vllm-project/vllm-ascend | `e43cf1e9f5d9bead076853aa6bcacb671465de94` |

## Fetch

```bash
# serving trunk: the pin is the tag itself, so a shallow clone suffices
git clone --depth 1 --branch v0.27.1 https://github.com/vllm-project/vllm.git

# 910C backend: the pin lives in the public repository network; clone, then checkout
git clone --filter=blob:none https://github.com/vllm-project/vllm-ascend.git
cd vllm-ascend && git checkout e43cf1e9f5d9bead076853aa6bcacb671465de94
```

Or in one step via the CLI: `pto-hub bootstrap --workdir <dir>`.

## Runtime environment

- Hardware: Ascend 910C (measured at TP8/EP8)
- CANN >= 9.1 (`pypto` ships with CANN and is not a public pip package; about 40 components import it on demand)
- torch 2.10.0 + torch-npu 2.10.0.post4 + triton-ascend 3.2.2 (matching the backend repository's requirements)
- Model: DeepSeek V4.1-Flash W4A8 (the measured weights)

## Applying patches

All patches are standard git diffs; run `git apply` at the root of the corresponding repository (`-p1` semantics). Per-component details are in each component's README; mount-class semantics are in `docs/mounting.md`.
