# reference-128k reference stack

A 128K reference configuration measured on 910C: the base pins plus the two stack patches in this directory plus the serving configuration in `MANIFEST.json`. Applying it reproduces the measured configuration; one helper that was present in the measured tree but never invoked by any code path is excluded.

It serves as a known-good starting point for further development. What each member component does, and its measured numbers, live in that component's own directory.

## Apply

```bash
pto-hub bootstrap --workdir /path/to/base
pto-hub stack --workdir /path/to/base          # preflight first with --dry-run
```

## Composition and measurements

A 50-component combination (listed in `MANIFEST.json` under `members`), with the serving configuration under `serving_config_env`. Measured at 128K long context: c16 aggregate throughput 1099 -> 1134 tok/s (+3.2%), ms/step 60.65 -> 58.98 (-2.8%), TTFT 318s -> 240s (-24.5%); at the 2048 workload under the official tp32 protocol, 221.3 -> 233.3 tok/s (+5.4%). The measurement protocol is in `docs/measurement.md`.

Note: several stack members edit adjacent regions of the same files, so apply the stack as a whole; for piecemeal exploration, start from the standalone components under `components/`.
