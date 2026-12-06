## Summary
- Closes #<issue>
- Target package: `merlin/...`

## Checklist
- [ ] `python3 scripts/check_boundaries.py` passes (zero cross-package imports)
- [ ] Local CPU / NKI simulator tests pass (`pytest -m "not device" ...`)
- [ ] If touching a default device path: opt-in flag added OR real Trainium2 device equality check attached (`run-device-gate`)
- [ ] No private paths, credentials, weights, `.vibesys-state/`, or raw binary dumps committed
- [ ] If an optimization was ruled out, updated `docs/KNOWN_DEAD_ENDS.md`

## Verification Results
```text
Paste local CPU test summary (and device parity / perf diff if applicable).
```
