# Deviations from the original specification and interpretation choices (D2)

Format: **what** — why — effect. Everything not listed here follows the original experiment specification (not part of this repository). All synthetic-testbed results are
synthetic; only E8 uses real data (HAI 23.05).

## Testbed / data
1. **Split layout** — The specification suggests "3 train days with R1/R2, 2 test days". Used: 1.5 d normal train, 0.5 d
   normal validation, 1 d labelled attack-train day (5 training campaigns), 2 d test (8 test campaigns, R3).
   — The supervised Tier-2 classifier needs labelled attack windows from campaigns with parameters disjoint
   from the test campaigns; thresholds need a normal validation period. — Normal training data for Tier 1 is
   36 h instead of 72 h.
2. **Records are transactions, not packets**; the `dst` field is implicit in the unit ID (one PLC per unit
   ID) and responses carry the src role of the requesting client. — simpler tokenisation. — none on metrics.
3. **Values** = first register/coil of the request/response only (not the whole register block). — keeps the
   value-bucket token well defined. — multi-register payload anomalies are represented only via FC16/qty.
4. **Operator restores set-points** 1–5 min after the last stage of a campaign with a benign HMI write. —
   realism. — post-campaign benign writes with `val:hi/lo` tokens are a source of false positives.
5. **A1 variant datasets** (`testbed_s{seed}_a1.npz`) use an independent RNG stream for the injected traffic so
   that the campaigns, regimes and benign traffic are identical to the base dataset.
6. **Label of a window/step** = stage of the latest malicious record in the 10-s step (`lab_step` = max over
   the step); window label = label of its end step.

## Tier 1 (O4 adaptation)
7. **Step = 10 s aggregation** (specification: per-second counts, telemetry 1 Hz). — Modbus polling every 2 s gives
   sparse, highly quantised per-second counts; a 10-s step keeps W_max = 200 steps ≈ 33 min, i.e. long
   enough to contain whole stages, and keeps compute within budget. — Windows in steps are ×10 s;
   on HAI (E8) the step is 1 s (native).
8. **Soft window implementation.** O4's eq. 2/3 are ambiguous in the source text. Interpretation:
   history of L_h = 300 steps; kernel K(t, τ, ŵ_t) with κ = 0.5; soft normalisation = kernel-weighted mean/sd
   of the history with variance shrinkage towards the global (train) scale (n0 = 5 pseudo-observations); the
   GRU reads the last L_c = 64 normalised steps, each multiplied by its kernel weight, plus the kernel weight
   as an extra input channel. The **prediction error is computed in the global standardised scale**
   (prediction mapped back with the soft mean/sd); computing it in soft-normalised units made the loss depend
   on the window itself and drove the policy to the shortest window.
9. **Policy input** = standardised log-loss u = (log(L + 1e-4) − μ)/σ and its difference over the last H = 50
   blocks (μ, σ from the pretrained encoder at W = 50 on train). Raw L_t gave a constant policy output.
10. **Block-wise online meta-learning**: the window is constant within a block of B = 8 steps; P = 8 parallel
    chronological "lanes" (contiguous segments of the training period) are processed together. Inner step:
    SGD with α = 0.01 (O4 text: "Adam 1e-3" for the inner learner — not differentiable through Adam state
    in a simple way); outer loss on the next block of each lane with ŵ′ produced by the policy from the
    **history updated with the inner-step losses** (our reading of "ŵ′ from the same state"). Encoder updated
    by Adam with the inner gradients; policy by Adam on the hypergradient (create_graph=True).
11. **Pre-training**: 1200 Adam updates with random windows w ~ logU(2, 200) before online fine-tuning
    (3 chronological passes over the training period; 1 pass on HAI). Parameters are **frozen at test time**
    (no online updates on test data), so that test scores are comparable across variants.
12. **Heuristic baseline** = CUSUM on standardised log-loss (k = 0.5, h = 5) that resets the window to 10
    steps at an alarm and lets it grow by one step per step up to W_max.
13. **Threshold** = 99th percentile of validation scores (robust z of the log mean per-feature error).

## Tier 2 (O5 adaptation)
14. **Edge weights normalised** (cosine-type a_ij = S·c_ij/√(m_i m_j), S = 3) instead of raw kernel-weighted
    counts. — With raw counts high-frequency hub tokens (`dir:req`, `src:hmi`, `uid:1`) connect to everything
    and cone off all cycles: H1 was empty in 100 % of windows. — With normalisation windows have 2–5 H1 points.
15. **Soft edge threshold** max(0, a − ε_edge), ε_edge = 0.05, and a **dense** distance matrix with
    d = 1/(1 + ã) and absent edges d = 1 (specification: hard drop of edges below ε_edge and sparse ripser input).
    — Both the hard threshold and missing = ∞ are discontinuous and invalidate the stability-based
    certificate; the soft/dense version is 1-Lipschitz. The same convention is used in the main pipeline and
    in the certified classifier (so the convention does not differ between them). Ripser is run on the tokens
    present in the window; for H1 this equals the full-vocabulary result (see the accompanying paper); H0 is computed on
    present tokens only.
16. **Persistence noise filter** (drop points below the 5th percentile of training persistence) is applied in
    the main pipeline (`L0`, `L1`, topological statistics) but **not** in the certified classifier (`L1raw`).
17. **Landscapes**: k = 5 layers × 50 grid points on [0, 1] (all deaths ≤ 1 because d ≤ 1).
18. **Tensor third mode = function-code group** (F = 8) instead of "transaction fields": the token mode
    already contains all fields, so a field mode would be degenerate (each token belongs to exactly one field).
    Sub-windows n_sub = 8 over the kernel support [t − 3κŵΔ, t]; entries = token frequencies per sub-window.
19. **CP**: non-negative CP (tensorly `non_negative_parafac_hals`, SVD init, 100 iterations) of the
    calibration tensor = mode-1 concatenation of every 2nd normal training window tensor. π̃ = mean H1
    persistence profile (sorted desc., top 12, normalised by its first element); σ̃ = singular values of the
    mode-1 unfolding normalised by the first. CORCONDIA rank = largest R with core consistency ≥ 80 %.
    **Result: R* = R_max = 12 for λ = 0.1** (the penalty term is saturated by the relative-error term), so the
    topological regulariser does not select a parsimonious rank here; λ ∈ {1, 10} is reported for
    sensitivity. CORCONDIA gives R = 1–3.
20. **Window features**: log rate, CP loadings (mean, last, std over sub-windows) + relative residual, 5
    topological statistics, filtered H0 and H1 landscapes (500 values). HGB: 200 iterations, balanced class
    weights; trained on normal training windows (stride 3 min) + attack-train-day windows (stride 1 min).
21. **Two-tier gate** = Tier-1 window score (max of the step scores over the last 6 steps) above the
    **90th percentile** of validation window scores (low threshold, high recall), as in the specification.

## Evaluation
22. Evaluation unit = 1-min windows (stride 6 steps) on the test period; campaign detection = at least one
    alarm between campaign start and end; "early" = first alarm before stage C start (campaigns with C only).
23. Drift FPR window = ±60 steps (±10 min) around R1/R2/R3 onsets (and R2 ends).

## E3 / E4 / latency
24. **Latency** measured in a separate script (`e3_latency.py`, **exclusive** mode, 2 threads, batch 1,
    seed-0 models) rather than inside E3/E4, so that the accuracy runs can share the CPU.

## E5 (risk tensor)
25. Risk coefficients (resource importance, criticality, scope, vulnerability, baseline protection, stage →
    threat map, forgetting τ = 30 min, δ = 0.6) are **illustrative**, chosen by us; HGB posteriors calibrated
    with Platt scaling (CalibratedClassifierCV, 3-fold, on the training windows). The O2 "original form" is
    evaluated with the same inputs; only the protection factor differs (P vs 1 − P).

## E6 (adversarial)
26. A1 defences: rate limit r = 0.1 per block, floor W_min = 30 steps, dual window = max(adaptive score,
    score at W = 200) with its own 99th-percentile validation threshold. Evaluated with the frozen seed models
    (no retraining on A1 data).
27. A2: bridging records = (uid, fc) of a malicious record of the window + remaining fields of a benign
    record; injected uniformly in the kernel support; Tier-1 gate and window **frozen** (clean values); the
    HGB/LR are not retrained.
28. Certification: see the accompanying paper. Budget → ε is **measured** (‖a − a′‖_∞ per window) rather than bounded in
    closed form, because the cosine normalisation couples all edges of a token.

## E8 (HAI 23.05, real data)
29. Tier 1 only (no network traffic in HAI → Tier 2 not applicable). Step = 1 s (native); W_max = 200 s.
30. Constant / near-constant tags dropped on train1; standardisation with train1 mean/std, clip ±20.
31. Validation = last 10 % of train1 (normal). Pre-training on random positions of the first 90 %;
    **fine-tuning on a contiguous 40 000-s segment** (the last 40 000 s before validation), 1 pass — budget.
32. Baselines PCA reconstruction error (95 % variance) and Isolation Forest (200 trees), both fitted on a
    random 50 000-s subset of the first 90 % of train1 (deterministic, single run).

## Additions made during the runs
33. **E4 gate sweep** (not in the specification): the two-tier gate threshold is varied over the q-th percentile of the
    validation Tier-1 window scores, q ∈ {0, 50, 70, 80, 90, 95, 99} (q = 0 = Tier 2 on every window), to show the
    accuracy / Tier-2-load trade-off. The main two-tier configuration keeps q = 90.
34. **E6 A1 against the heuristic window** (`e6_adversarial.py --a1-only heuristic`, `e6_a1_heuristic.json`):
    added because the meta-learned window turned out to be almost constant (sd within a seed 1–9 steps), so
    A1 (which aims at forcing window contraction) has no mechanism to act on in the meta variant; the CUSUM
    heuristic does contract and is the relevant target.
35. **E8 chance reference for event recall** (`--posthoc`): with point FPR ≈ 0.7 % and 14 attack intervals of
    56–628 s, ≥ 1 alarm per interval can occur by chance; we report the event recall of the same alarm sequence
    after 200 random circular shifts (mean and 95th percentile). Metrics of the main run were recomputed from the
    cached scores; PCA/IF baselines were refitted (deterministic, identical values).
36. **E1 re-run** only to fix figure labels (statistics unchanged; same seeds and cached data).
37. **E3 latency** uses seed-0 models; the dry-run option (`D2_DRY=1`) exists only to check the code.
38. **E6 certified-classifier variants** (`e6_adversarial.py --cert-only`, `e6_cert_variants.json`): besides the
    main certified LR (standardised landscapes, certificate with w/s), three LRs trained on raw (unstandardised)
    landscapes (L2 C = 1, L2 C = 100, L1 C = 100) were added to show the accuracy / radius trade-off required by the
    caveat. The certificate rule is unchanged. Raw-L2 C = 1 is certified at ε = 10⁻³ for ≈ 0.49 of windows, but its
    balanced accuracy is ≈ 0.53, i.e. it mostly certifies the majority class.
39. **E8 PCA baseline** is stronger than the specification anticipated (AUROC 0.867 vs 0.77 for all GRU-based
    Tier-1 variants). It was kept and reported as is; it is a standard reconstruction-error baseline fitted on the
    same 50 000 training samples.
40. **E4 accuracy–latency figure** uses the exclusive-mode seed-0 latency (`e3_latency.json`) together with the
    3-seed mean F1 from E3/E4. The latency job waited ~1 h in the guard queue behind another project's exclusive jobs;
    no measurement ran in parallel with other jobs (CPU 1.3 % before, 1.5 % after).

## Round T1 (improvement rounds, track T1: Tier-1 window and HAI; log in `results/ROUNDS_T1.md`)
T1-1. **Validation for T1 selection (testbed)** = threshold at the 99th percentile of the Tier-1 validation-split
    scores, metrics on the attack-train day (day 2). The test period of seeds 0–2 is reported as "dev-test" and
    is never used to choose anything. Seeds 3–7 were not generated during R1/R2.
T1-2. **New runner `src/tier1_meta.run_policy`** (in a new module; `src/tier1.py` is unchanged). With a constant
    policy it reproduces `tier1.run_online` exactly (fixed window, scoring and training: max abs. difference 0.0 in
    the smoke test). One difference in the meta step: the outer (next-block) loss is averaged over the valid steps
    of each lane only, whereas `tier1` averages over the index-clipped block (the last block of a lane repeats the
    last step). Variant `o4x` = the O4 policy through the new runner, to separate this from the components.
T1-3. **Meta-CUSUM (T1-c)** back-propagates the hypergradient through the CUSUM recursion of the pending block only
    (truncated BPTT of one block, 8 steps); the state before the block is detached. The soft reset uses a sigmoid
    with temperature 0.5 and the soft cap a softplus with β = 0.1.
T1-4. **Episodic meta-training (T1-a)**: the encoder is frozen during the 40 episodes × 16 lanes (only the policy
    is meta-trained), the episode RNG is seeded with 10000 + seed; augmentations clip standardised inputs to ±20.
T1-5. **False-alarm outer term (T1-d)**: z is computed with a differentiable copy of the calibrator fitted on the
    validation split for the *pretrained* encoder at w = 50; c₁, c₂ and τ are computed once per seed with the same
    encoder and window on the training split (constants, not updated during training).
T1-6. **Best-fixed baseline grid extended** to {10, 25, 50, 100, 200} (E2 used {25, 100, 200}). One window is chosen
    for all seeds by the mean validation AUPRC over seeds 0–2: w = 10 (on seed 2 alone w = 200 has a higher AUPRC,
    0.639 vs 0.623, at FPR 0.23).
T1-7. **T1-diag uses the pretrained encoder without fine-tuning** for all schedules (oracles cannot be fine-tuned
    with a hindsight schedule); variant runs fine-tune as in E2 (3 online passes).
T1-8. **Seed-2 R1 variant job ran out of system memory** (several other jobs ran in parallel on the shared machine) after the
    fixed/heuristic baselines; the remaining seed-2 variants were re-run in a second job with the same code and
    seed (cached pretrained encoder reused; the completed baselines were not re-run). Log of the failed part:
    `results/logs_r1/r1_tier1_variants_s2_part1_oom.txt`.
T1-9. **HAI H2**: both the kernel mean and the kernel variance are shrunk towards the validation prior with n₀ = 5
    pseudo-observations (the pre-registration mentioned the variance only); this affects only the first seconds
    of a file.
T1-10. Run logs of the rounds are in `results/logs_r1/` (one text file per job).
T1-11. **R2 best-fixed grid** extended twice ({5, 15}, then {1, 2, 3}) because the optimum was at the lower edge of
    the grid each time; the final best fixed window (w = 2, interior) is chosen by mean validation AUPRC over
    {1, 2, 3, 5, 10, 15, 25, 50, 100, 200}. The R1 oracle bound was re-computed on {2, 3, 5, 10, 25, 50, 100, 200}
    (`r2_tier1_oracle_ext.py`).
T1-12. **T1-e (risk-coupled window) implementation**: the base rule runs in the shadow (its state is not frozen
    while the threat is on); the coupled stream replaces the per-step errors of the threatened steps by those of
    the same encoder at w_hi and is calibrated with the base calibrator (the validation split has no threat
    array, T = 0 there). The per-block window of the policy is not used for the switch: the switch is per step,
    from T at that step (T2 guarantees that it uses Tier-2 outputs strictly before the step). A post-hoc variant
    with per-window calibration is reported as a sensitivity check only.
T1-13. **Interrupted R2 jobs** (restart of the supervising process at ~18:15): phase 2 of seed 2 and the T1-e preparation were
    re-run from scratch with the same code and seeds; completed outputs (phase 2 of seeds 0 and 1, T1-e error
    streams of seed 0 / fixed 2) were kept; the T1-e preparation skips cached error streams.
T1-14. **HAI H3**: policy state signal = per-step ½ z² + ½ at the current window (strictly positive, so that the
    log-loss standardisation of the testbed policy applies); u-statistics from W = 1800 s on the first 90 % of
    train1; episodes of 16 lanes × (5401-s history + 8 warm-up + 16 meta blocks of 8 s); the validation scores are
    produced in one chronological lane starting 4096 s before the validation period (policy state warm-up).
T1-15. **HAI H4** uses mean aggregation (H1's top-k scorer was rejected in R1); same pretraining as E8/H1 (seeded),
    episodes on the first 90 % of train1, online fine-tuning on the 40 000-s segment, 1 pass.
T1-16. **IF baseline on HAI test2 in a separate script.** `r3_hai_final.py` (frozen) has the PCA baseline but
    not the Isolation Forest of E8. The IF baseline is computed by `experiments/r3_hai_iforest.py` with the E8
    settings, without any tuning. The script was written and its hash logged in ROUNDS_T1.md (section 4.0) before
    any test2 metric was seen. It reads test2 once, after the frozen run.
T1-17. **Analysis added after the final numbers were seen** (`experiments/r3_tier1_report.py`, no training and no
    choice): the R2-maintenance FPR from the saved final streams; the comparison a + c − fixed 10, which was not in
    the frozen comparison list and is marked "post hoc" in ROUNDS_T1.md 4.1; and a copy of the HAI summary in
    `results/r3_t1.json`. Fixed 10 has no saved final stream, so its maintenance FPR is not reported.
T1-18. **R4 wrapper: one rerun after a failed check, before any metric.** The first run of `experiments/r4_tier1.py`
    stopped at its own pre-t4 identity check (seed 3, E2 meta) before computing any metric. The check compared
    scores up to t4, but score index t4 − 1 already sees the first R4 step (see T1-19). The check range and the R4
    window were changed to [0, t4 − 1) and [t4 − 1, end of test). The new hash was logged in ROUNDS_T1.md 5.0
    and the script was rerun once. Log of the failed run: `results/logs_r3/r4_tier1_run1_failed_check.txt`.
T1-19. **One-step score/label offset in the frozen Tier-1 evaluation (post hoc finding).** Score k predicts X[k + 1]
    but is evaluated against label k and timestamped at the end of step k. On the final seeds the causal alignment
    changes every metric by ≤ 0.003 and no comparison changes (ROUNDS_T1.md 4.4, `results/r3_t1_alignment.json`).
    The frozen code is not changed.

## Rounds T2 (improvement rounds, track T2: Tier 2, cascade, certification; log in `results/ROUNDS_T2.md`)
T2-1. **The selection rule was amended after R1 results were seen.** R1 rule: FPR on all normal windows. R2 rule: FPR
    outside campaign spans plus the validation day. Reason: a gap-window labelling artefact. Windows are labelled by
    their end step, and normal windows inside spans often contain malicious records: 64 % on the attack-train day
    and 44 % on the dev test. All methods are reported under both definitions.
T2-2. **Polling conformance v2** was motivated by a v1 failure seen on the development-test period (after R3). Its
    constants were fixed a priori and not tuned on R3.
T2-3. **Coupling of the refined Tier 1 to Tier 2** (`refined_all`). T1 froze a fixed 2-step window. Three couplings
    were pre-registered and chosen on dev seeds 0–2 with the frozen R2 rule; all_fix2 was selected. The addendum
    `T2.refined_all_coupling` is in `FROZEN_CONFIG.json`. The non-selected couplings are reported as secondary rows.
T2-4. **Technical-failure policy for the frozen CP calibration.** Non-finite NN-HALS fits on tensors with all-zero
    slices are refitted once with random init; otherwise the run stops. It was approved by the protocol owner and
    pre-registered as `T2.technical_failure_policy` before any final-seed result. Code: `experiments/t2_cp_guard.py`,
    installed at run time; no frozen file was changed. In the dev check it fired only for all_o4r on seed 2
    (ranks 8–12). Final-run counts are in ROUNDS_T2.md.
T2-5. **Final run restarted after a process kill** (restart of the supervising process about 19:48). Partial caches of seeds 3 and 4
    were deleted, and the run was restarted unchanged before any aggregate existed.
T2-6. **Supplementary final metrics** (`experiments/r3_t2_coupling.py --final`). These are the post-R3 and pre-R3
    FPR, which `r3_t2_final.py` does not compute, and the secondary couplings. Every shared row is recomputed from the
    same cached features and deterministic fits, and checked against `r3_t2_final.py`.
T2-7. **Post hoc causal-alignment sensitivity** (`experiments/r3_t2_alignment.py`, after T1-19). The final cascades are
    re-run with every Tier-1 score delayed by one step. POST HOC. Deltas are small: |ΔF1| ≤ 0.002, |ΔFPR| ≤ 0.0006, |Δload| ≤ 0.003,
    Δdelay ≤ 0.03 min. The frozen numbers stay primary and the shifted ones are reported next to them
    (`results/r3_t2_alignment.json`, ROUNDS_T2.md).
T2-8. **T2 technical: undefined metric serialised as null.**
    (1) Cause: seed 5 has no campaign without stage A, so `recall_campaigns_without_A` is undefined and is stored
    as JSON null. The frozen aggregate then fails at `np.isfinite(None)`.
    (2) The frozen code's own intent is that a missing value is NaN (`.get(k, np.nan)`). The fix is
    `experiments/r3_t2_aggregate_runner.py`, a run-time wrapper of the JSON loading that maps null to NaN for
    top-level metric values of the per-seed files. It calls the frozen `aggregate()` unchanged, and its sha256 was
    logged in ROUNDS_T2.md before it ran.
    (3) Only `recall_campaigns_without_A` is affected. The wrapper also maps `detection_campaigns_without_A`, but the
    aggregate does not use that key.
    (4) That metric is a mean over 4 seeds (n = 4 for every variant). In `r3_t2.json` the paired CIs carry n = 4.
    Neutrality: deleting the key instead of setting NaN makes the frozen paired block fail with a KeyError, because it
    indexes metrics directly, so that comparison is impossible. Replacing the null by an arbitrary finite sentinel
    changes 50 output numbers, and all 50 belong to `recall_campaigns_without_A`. No other number changes
    (`results/r3_t2_aggregate_check.json`).
T2-9. **Sealed stress test R4 and post hoc additions after the final report.**
    (1) R4 was disclosed by the protocol owner after the T2 final report. It was evaluated with
    `experiments/r4_t2.py`, which runs the frozen guarded final run with the dataset, Tier-1 streams and outputs
    redirected at run time, and analysed with `experiments/r4_t2_analyse.py`. Both sha256 were logged before running.
    Nothing frozen was changed or retrained.
    (2) POST HOC, descriptive: `experiments/r4_t2_polling_diag.py` gives the polling templates per PLC after t4.
    (3) POST HOC: refined_all latency (`experiments/r3_t2_latency_refined_all.py`). The frozen latency script
    measures only the O4-meta window.
    (4) POST HOC, requested after the independent review: feature ablation of refined_all and refined_t2 without
    topology and without polling (`experiments/r3_t2_ablation_posthoc.py`). Only the HGB is retrained; the cascade
    is not re-tuned.
    (5) The A2 insertion attack against refined_all was NOT run. It would need new attack code (polling features and
    KC-b gate under insertion), which the condition excluded.
    None of (2)–(4) is used for any selection.
    (6) POST HOC, follow-up to (4): the same ablation of the single-tier variants refined_all_single and
    refined_t2_single (no gate; `experiments/r3_t2_ablation_single_posthoc.py`, sha256 logged in ROUNDS_T2.md before
    the run; a first run stopped in its own consistency check and was re-run after a logged fix). Only the HGB is
    retrained. Used for no selection.
