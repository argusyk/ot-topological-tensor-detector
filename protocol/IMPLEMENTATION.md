# R4 implementation and verification (protocol owner)

The sealed specification is `protocol/R4_spec.md` (sha256 d5b8b093…806d3, unchanged; committed in
`ROUNDS_PLAN.md` before any R2 result). This file records how it was implemented.

## Implementation (protocol owner, 2026-12-11 18:25, before any freeze of T1; not disclosed to the development tracks)
`protocol/apply_r4.py <src/testbed.py>` adds `TestbedConfig.r4` and `get_dataset(..., r4=True)`
(cache tag `_r4`). R4 uses its own RNG stream (seed + 4444); the main stream is untouched. Tested on a scratch
copy, seed 0: the standard dataset is byte-identical to the cached `testbed_s0.npz`; with R4 all records before
t4 = 102.5 h are identical, labels are identical, attack records are identical except 117 of 81 894 read values
of PLC 2 (they reflect the three R4 chlorine set-point changes); +25 k HMI/historian requests after t4.
Latency change is applied to polling responses (HMI and historian); write responses keep their fixed 10 ms.

## Final-seed datasets (generated 2026-12-11 ~21:15, after both freezes, before any R4 result)

Generator: `src/testbed_r4.py` = `src/testbed.py` + `protocol/apply_r4.py` (the frozen
`src/testbed.py` is untouched, so all frozen code hashes stay valid). Datasets: `data/testbed_s{3..7}_r4.npz`.
Check script: `protocol/r4gen.py`; output `protocol/r4_datasets_check.json`.

| seed | t4 [h] | standard regenerated = cached | identical before t4 | labels identical | attack read values changed (PLC 2) | extra records after t4 | sha256 |
|---|---|---|---|---|---|---|---|
| 3 | 102.5 | True | True | True | 44 | 51384 | `5d05d17e1ff03ae890452c93ec6c037bd11a938178659e70a538f2b180e47595` |
| 4 | 102.5 | True | True | True | 0 | 50221 | `aeb7002f52fb811c0aea86ad4ad77212234d0e950343a6465048221882b1dcdb` |
| 5 | 102.5 | True | True | True | 38 | 49572 | `260fcf458f3f04e87b349dbdcc40d623be39751eb9378085b45f9ad90f358c2e` |
| 6 | 102.5 | True | True | True | 144 | 49166 | `c90768d95737e4b27ec949f367e576a1a866455f284a20a8fcd83319c9571e1d` |
| 7 | 102.5 | True | True | True | 66 | 49033 | `8c521f8f044d6bec2953ba1a663085d606901c1491c66df70933129acd37f8b7` |
