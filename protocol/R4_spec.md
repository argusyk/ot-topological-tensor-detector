# Sealed stress test R4 for D2 (coordinator, 2026-12-11, written before any R2 result)

Purpose: an unseen benign change that no developing agent knows about, so that robustness claims of the
frozen configurations do not rest only on R3 (which was seen on development data in R1).

Applied only in the final evaluation, as an ADDITIONAL run on seeds 3-7 (the standard seeds 3-7 run stays
unchanged); generator option enabled only after FROZEN_CONFIG.json exists. All R4 traffic is labelled normal.

R4 starts on test day 4 at 06:30 and lasts until the end of the test period. Three simultaneous benign changes:
1. Network path change: request inter-arrival jitter sigma x4 for all HMI polling; spacing between requests
   inside a polling cycle 40 ms -> 70 ms; response latency range 5-20 ms -> 10-45 ms.
2. New benign historian client polling PLC 1 and PLC 3: FC3 (hr 0, qty 10) and FC4 (ir 0, qty 10) every
   10 s (jitter sigma 0.05 s), random phase; source role 'hmi' (same subnet as the HMI, so the role token
   is not new).
3. Three in-range operator set-point changes (FC6, chlorine SP within the normal day/night range) at random
   times in the R4 period.

Report for every frozen variant and the original baseline: FPR in the R4 period, overall FPR, F1, per-stage
recall, with and without R4 (paired by seed).
