# reference-128k reference stack

A 128K reference configuration measured on 910C: the base pins plus the two stack patches in this directory plus the serving configuration in `MANIFEST.json`. Applying it reproduces the measured configuration; one helper that was present in the measured tree but never invoked by any code path is excluded.

It serves as a known-good starting point for further development. What each member component does, and its measured numbers, live in that component's own directory.

## Relationship to the component library

The 50 members (`MANIFEST.json` -> `members`) are the serving patch components under `components/`. The stack patches are their combined form as actually tested. Two things to know:

- Several members edit adjacent regions of the same files (most often the scheduler). Applied piecemeal, such overlapping variants contend for context and git will accept only one of them; the stack carries the combination that passed the 128K measurement.
- A member's standalone patch is its individually mountable form. Where it differs in detail from the stacked form, the stack is the tested version.

The kernel components under `kernels/` are a separate collection (source modules, not patches) and are not part of this stack; the PTO modules inside the stack travel as patches.

## Apply

```bash
pto-hub bootstrap --workdir /path/to/base
pto-hub stack --workdir /path/to/base          # preflight first with --dry-run
```

## Composition and measurements

A 50-component combination (listed in `MANIFEST.json` under `members`), with the serving configuration under `serving_config_env`. Measured at 128K long context: c16 aggregate throughput 1099 -> 1134 tok/s (+3.2%), ms/step 60.65 -> 58.98 (-2.8%), TTFT 318s -> 240s (-24.5%); at the 2048 workload under the official tp32 protocol, 221.3 -> 233.3 tok/s (+5.4%). The measurement protocol is in `docs/measurement.md`.

Note: apply the stack as a whole; for piecemeal exploration, start from the standalone components under `components/`.
